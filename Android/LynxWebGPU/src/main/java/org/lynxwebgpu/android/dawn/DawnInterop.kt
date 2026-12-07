package org.lynxwebgpu.android.dawn

import androidx.webgpu.BackendType
import androidx.webgpu.DeviceLostCallback
import androidx.webgpu.GPU
import androidx.webgpu.GPUAdapter
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUDeviceDescriptor
import androidx.webgpu.GPUInstance
import androidx.webgpu.GPULimits
import androidx.webgpu.GPURequestAdapterOptions
import androidx.webgpu.GPURequestCallback
import androidx.webgpu.UncapturedErrorCallback
import androidx.webgpu.WebGpuException
import androidx.webgpu.helper.initLibrary
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executor
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPULog

// androidx.webgpu (webgpu.h behind JNI) ↔ Kotlin bridging tools.
//
// The Kotlin counterpart of iOS's `DawnInterop.swift`. What that file carries for the C API's sake —
// retained callback boxes, `WGPUStringView` conversion, the descriptor arena — has no counterpart
// here: the bindings take Kotlin strings, arrays and callback objects and convert them inside the JNI
// call. What is left is the part that is ours on both platforms: safe integer conversion, the
// bootstrap, and (new here) how callbacks and bytes cross JNI.

/** A result box filled by a single callback. `done` is the polling loop's exit condition. */
internal class DawnBox<Value> {
    @Volatile var value: Value? = null
    @Volatile var message = ""
    @Volatile var done = false
}

// --- Safe integer conversion -----------------------------------------------------------------
//
// A `Long` sent by JS may be negative or enormous. The bindings take a u32 as a Kotlin `Int` (its bit
// pattern) and a u64 as a `Long`, so a bare `toInt()` would **silently wrap** an out-of-range value
// into a plausible one — `draw(2^32 + 3)` would draw three vertices. (On iOS the same mistake is a
// Swift runtime trap; here it is worse, because nothing stops.) Every place that moves a value into a
// GPU argument width goes through the helpers below and **rejects with a validation error**.

/** A u32 as the `Int` bit pattern the bindings take — 2^31 and above come out negative, as they must. */
internal fun dawnU32(value: Long, field: String): Int {
    if (value < 0 || value > 0xFFFF_FFFFL) {
        throw WGPUError.validation("$field value $value is out of u32 range")
    }
    return value.toInt()
}

internal fun dawnU64(value: Long, field: String): Long {
    if (value < 0) {
        throw WGPUError.validation("$field value $value is negative")
    }
    return value
}

internal fun dawnI32(value: Long, field: String): Int {
    if (value < Int.MIN_VALUE || value > Int.MAX_VALUE) {
        throw WGPUError.validation("$field value $value is out of i32 range")
    }
    return value.toInt()
}

/** A u16 as the `Short` bit pattern the bindings take. */
internal fun dawnU16(value: Long, field: String): Short {
    if (value < 0 || value > 0xFFFF) {
        throw WGPUError.validation("$field value $value is out of u16 range")
    }
    return value.toShort()
}

/**
 * A flag bitmask (`GPUBufferUsage`, `GPUTextureUsage`, …) as the `Int` the bindings take. The C API
 * carries these as 64 bits and iOS passes all of them through; the bindings narrow them to 32, so a
 * bit above that has to be refused here rather than dropped on the way.
 */
internal fun dawnFlags(value: Long, field: String): Int {
    if (value < 0 || value > 0xFFFF_FFFFL) {
        throw WGPUError.validation("$field value $value is not a valid flag set")
    }
    return value.toInt()
}

/**
 * The low 32 bits of a mask — iOS's `UInt32(truncatingIfNeeded:)`. **Only** for the fields iOS
 * truncates on purpose (stencil and sample masks, the stencil clear value): a mask has no magnitude
 * to lose, so there is nothing to range-check. Anything that counts or indexes goes through `dawnU32`.
 */
internal fun dawnU32Truncating(value: Long): Int = value.toInt()

/** Reads a u32 the bindings handed back as an `Int` bit pattern (limits, usages). */
internal fun dawnUnsigned(value: Int): Long = value.toLong() and 0xFFFF_FFFFL

/** A texture size in the width the bindings take. */
internal class DawnDimensions(val width: Int, val height: Int)

/**
 * Moves a canvas size (layout- or JS-derived) into a texture size — it filters out negative, zero and
 * over-cap values, which would otherwise reach Dawn as a wrapped `Int`.
 */
internal fun dawnTextureDimensions(width: Long, height: Long, what: String): DawnDimensions {
    if (width < 1 || height < 1 || width > 16384 || height > 16384) {
        throw WGPUError.validation("$what size is not valid: $width×$height")
    }
    return DawnDimensions(width.toInt(), height.toInt())
}

/**
 * Whether a binding call that returns an object actually produced one. The JNI layer wraps whatever
 * pointer the C API returned, so a failed creation arrives as a wrapper around a null handle — handing
 * that to any later call (including `close()`) dereferences null inside Dawn.
 */
internal fun dawnIsNull(handle: Long): Boolean = handle == 0L

/** The text of a failed request, as the bindings report it through `GPURequestCallback.onError`. */
internal fun dawnFailureMessage(exception: Exception): String = when (exception) {
    // The bindings' own message prefixes the status through the wrong enum's `toString`; rebuild it.
    is WebGpuException ->
        if (exception.reason.isEmpty()) {
            "status ${exception.status}"
        } else {
            "${exception.reason} (status ${exception.status})"
        }
    else -> exception.message ?: exception.javaClass.simpleName
}

// --- Callbacks -------------------------------------------------------------------------------

/**
 * Runs a callback **inside the Dawn call that raised it** — for the device's uncaptured-error and
 * device-lost callbacks only. The engine attributes each error to the command that caused it by
 * draining the sink right after that command (`drainImmediateDiagnostics`), which works because Dawn
 * calls the uncaptured callback synchronously in the failing call and this executor does not move it.
 *
 * Whatever runs here runs **in a JNI callback frame**: an exception leaving it is left pending in the
 * JNI environment while Dawn keeps going (the bindings then drop every later callback, or abort).
 * Callbacks on this executor only fill a sink.
 */
internal val dawnDirectExecutor = Executor { it.run() }

/**
 * The executor every **one-shot** Dawn callback (`mapAsync`, `onSubmittedWorkDone`,
 * `getCompilationInfo`, the adapter and device requests) is handed: it only queues the callback, and
 * [drain] — called where iOS calls `wgpuInstanceProcessEvents` — runs it.
 *
 * ## Why callbacks are not run where Dawn raises them
 *
 * iOS registers these callbacks as `WGPUCallbackMode_AllowProcessEvents`, so they arrive **only
 * inside the pump**. The bindings hard-code `WGPUCallbackMode_AllowSpontaneous`
 * (`generator/templates/art/kotlin_record_conversion.cpp`): Dawn may call them inside any API call —
 * `buffer.unmap()` aborting a pending map calls that map's callback before `unmap()` returns, and so
 * does dropping a buffer's last reference. Run in place, the engine's completion closure would be
 * re-entered in the middle of the verb that caused it (`unmapBuffer`, a release), and from a JNI
 * callback frame at that. Queueing restores the iOS timing exactly: completions are delivered by the
 * pump, on the pumping thread, under the engine's lock, in plain Kotlin frames.
 *
 * A callback that throws is logged and the rest are still run. Callbacks are never dropped: what
 * `reset()` and `close()` owe the engine's closures is settled through [DawnOutstanding], and the
 * callbacks themselves stay queued until a pump (or `close()`) runs them.
 *
 * Safe from any thread — Dawn is free to raise a callback on a thread of its own.
 */
internal class DawnCompletionQueue : Executor {
    private val pending = ConcurrentLinkedQueue<Runnable>()

    override fun execute(command: Runnable) {
        pending.add(command)
    }

    /** Runs every queued callback. Called under the engine's lock, wherever events are pumped. */
    fun drain() {
        while (true) {
            val callback = pending.poll() ?: return
            try {
                callback.run()
            } catch (failure: Exception) {
                // One completion closure failing must not strand the ones queued behind it.
                WGPULog.runtime.error("a Dawn completion callback threw — $failure")
            }
        }
    }
}

/**
 * The engine closures still waiting on a Dawn callback — `readBuffer` / `mapBufferForWrite` deliveries
 * and `submit` completions — kept so that each is called **exactly once, whatever becomes of the device**.
 *
 * A closure normally runs when its Dawn callback is drained by the pump. But `reset()` or `close()` may
 * be the last thing that ever happens to a backend: nothing pumps afterwards, the callback is never
 * drained, and the closure would be left hanging — a JS `mapAsync()` promise that never settles, an
 * engine self-pump that never stops counting its outstanding reads. So `reset()` and `close()` call
 * [abandonAll], which completes every outstanding closure on the spot (a delivery as a failure). The
 * Dawn callback that turns up later finds its entry already claimed and only cleans up after itself.
 *
 * [Entry.claim] is what makes it "exactly once": whoever claims first — the callback or [abandonAll] —
 * owns the call.
 */
internal class DawnOutstanding {
    private val entries = LinkedHashSet<Entry>()

    inner class Entry internal constructor(private val abandon: () -> Unit) {
        /** True for exactly one caller, who then owns calling the engine's closure. */
        fun claim(): Boolean = synchronized(entries) { entries.remove(this) }

        internal fun runAbandon() = abandon()
    }

    /** @param abandon how to complete the closure when its Dawn callback will not be waited for. */
    fun track(abandon: () -> Unit): Entry {
        val entry = Entry(abandon)
        synchronized(entries) { entries.add(entry) }
        return entry
    }

    fun abandonAll() {
        val abandoned = synchronized(entries) { entries.toList().also { entries.clear() } }
        for (entry in abandoned) {
            try {
                entry.runAbandon()
            } catch (failure: Exception) {
                // As in `DawnCompletionQueue.drain` — one closure failing must not strand the rest.
                WGPULog.runtime.error("an abandoned Dawn completion threw — $failure")
            }
        }
    }
}

// --- Bytes -----------------------------------------------------------------------------------

/**
 * Carries a `ByteArray` into a Dawn call that takes bytes (`queue.writeBuffer`, `queue.writeTexture`).
 *
 * The bindings accept only a **direct** `ByteBuffer`, and read it as `GetDirectBufferAddress` +
 * `GetDirectBufferCapacity` — **position and limit are ignored**. So the buffer handed over must be
 * exactly as long as the data: a larger scratch buffer passed as is would upload its whole capacity.
 * [wrap] copies into a reused scratch allocation and returns a slice of exactly the right capacity.
 *
 * Reuse is safe because Dawn copies the bytes before the call returns (the `webgpu.h` contract — the
 * same one iOS relies on with `withUnsafeBytes`). The scratch grows to the largest upload seen, up to
 * [retainedLimit]; anything larger gets a one-off allocation so a single huge upload does not pin
 * that much native memory for the rest of the session.
 *
 * Not thread-safe — every caller is a verb, and verbs run under the engine's lock.
 */
internal class DawnUploadBuffer {
    private var scratch: ByteBuffer = ByteBuffer.allocateDirect(initialCapacity)

    /** A direct view holding exactly `data[offset until offset + length]`. Valid until the next call. */
    fun wrap(data: ByteArray, offset: Int, length: Int): ByteBuffer {
        val target = when {
            length <= scratch.capacity() -> scratch
            length > retainedLimit -> ByteBuffer.allocateDirect(length)
            else -> ByteBuffer.allocateDirect(grownCapacity(length)).also { scratch = it }
        }
        target.clear()
        target.put(data, offset, length)
        target.flip()
        return target.slice()
    }

    /** Drops the grown scratch allocation (page exit) — the next upload starts small again. */
    fun trim() {
        if (scratch.capacity() > initialCapacity) scratch = ByteBuffer.allocateDirect(initialCapacity)
    }

    private fun grownCapacity(length: Int): Int {
        var capacity = scratch.capacity()
        while (capacity < length) capacity *= 2
        return minOf(capacity, retainedLimit)
    }

    private companion object {
        const val initialCapacity = 64 * 1024

        /** 64 MiB — one 4K RGBA8 frame fits, so a video-sized upload per frame still reuses the scratch. */
        const val retainedLimit = 64 * 1024 * 1024
    }
}

// --- Bootstrap -------------------------------------------------------------------------------

/**
 * A bootstrap failure — not a GPU error but "Dawn cannot be brought up" (no Vulkan adapter, the
 * native library missing for this ABI, …). An app catches it to say "WebGPU is not available on this
 * device".
 */
class DawnBootstrapError(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * Instance → adapter → device, brought up synchronously.
 *
 * The request APIs are all asynchronous, and their callbacks are queued (see [DawnCompletionQueue]),
 * so each request is followed by a pump loop that processes events and drains the queue until the
 * callback has run — the same pump the runtime's `processEvents()` uses.
 */
internal object DawnBootstrap {

    /**
     * `ImplicitDeviceSynchronization` — a Dawn-only feature the bindings do not name (it is tagged
     * `native` in `dawn.json`, so the Kotlin generator leaves it out). The value is `dawn.json`'s
     * `{"value": 4, "name": "implicit device synchronization"}` under the Dawn enum prefix
     * `0x0005_0000` — the same scheme that gives the bindings' own `SharedFenceSyncFD` (39) the value
     * `0x0005_0027`.
     */
    private const val implicitDeviceSynchronization = 0x0005_0004

    fun createInstance(): GPUInstance {
        try {
            initLibrary()
        } catch (failure: UnsatisfiedLinkError) {
            throw DawnBootstrapError("the Dawn native library could not be loaded — ${failure.message}", failure)
        }
        val instance = GPU.createInstance()
        if (dawnIsNull(instance.handle)) {
            throw DawnBootstrapError("wgpuCreateInstance failed")
        }
        return instance
    }

    fun requestAdapter(instance: GPUInstance, completions: DawnCompletionQueue): GPUAdapter {
        val box = DawnBox<GPUAdapter>()
        instance.requestAdapter(
            completions,
            // Vulkan is the backend Dawn ships for Android; asking for it by name keeps a device
            // without it from quietly coming up on something else.
            GPURequestAdapterOptions(backendType = BackendType.Vulkan),
            object : GPURequestCallback<GPUAdapter> {
                override fun onResult(result: GPUAdapter) {
                    box.value = result
                    box.done = true
                }

                override fun onError(exception: Exception) {
                    box.message = dawnFailureMessage(exception)
                    box.done = true
                }
            },
        )
        pump(instance, completions, "requestAdapter") { box.done }
        return box.value ?: throw DawnBootstrapError("adapter request failed — ${box.message}")
    }

    /**
     * Of the features the adapter supports, **those translatable to the spec spelling**.
     *
     * Advertisement (adapterInfo) and request (requestDevice) must use **the same list** — advertising
     * without requesting makes the features JS sees disagree with the actual device (the same trap as
     * limits). (iOS also drops `indirect-first-instance` on the simulator, whose Metal cannot do
     * indirect draws. Vulkan has no such gap, so nothing is dropped here.)
     */
    fun supportedFeatures(adapter: GPUAdapter): List<Int> =
        adapter.getFeatures().features.filter { DawnEnum.featureLabel(it) != null }

    /** The adapter's limits, or null when the query fails — then the device gets the spec defaults. */
    fun adapterLimits(adapter: GPUAdapter): GPULimits? = try {
        adapter.getLimits()
    } catch (_: WebGpuException) {
        null
    }

    /**
     * @param limits the adapter's limits ([adapterLimits]).
     * @param onUncapturedError device errors not caught by a scope (to be sent to the deferred report
     *   queue) — `(ErrorType, message)`. Called **inside the failing Dawn call**, in a JNI callback
     *   frame: it must only record.
     * @param onDeviceLost `(DeviceLostReason, message)`. Same rule.
     */
    fun requestDevice(
        instance: GPUInstance,
        adapter: GPUAdapter,
        completions: DawnCompletionQueue,
        limits: GPULimits?,
        onUncapturedError: (Int, String) -> Unit,
        onDeviceLost: (Int, String) -> Unit,
    ): GPUDevice {
        // **Request the adapter's limits as they are** — without passing them the device is bound to
        // the spec defaults (e.g. maxUniformBufferBindingSize 64KB), while adapterInfo advertises the
        // adapter's limits, so the limits JS sees disagree with the device's actual ones (on iOS
        // threelab really hit this: 256MB advertised, 64KB device → a 256KB uniform binding was
        // rejected). Features are requested along for the same reason.
        val requestedFeatures = supportedFeatures(adapter).toMutableList()
        // A Dawn-only thread safety feature — not a spec feature, so **it is not in the advertised
        // list** (request only). The runtime's lock is the first line of defence, but this makes
        // Dawn's internal paths (callbacks, queue events) serialize at the device level too. Without
        // it, the lock alone carries it.
        if (adapter.hasFeature(implicitDeviceSynchronization)) {
            requestedFeatures.add(implicitDeviceSynchronization)
        }

        val descriptor = GPUDeviceDescriptor(
            deviceLostCallbackExecutor = dawnDirectExecutor,
            uncapturedErrorCallbackExecutor = dawnDirectExecutor,
            requiredFeatures = requestedFeatures.toIntArray(),
            requiredLimits = limits,
            // The `device` argument of both callbacks is not ours to keep or close: the JNI layer
            // wraps a borrowed pointer without taking a reference.
            deviceLostCallback = DeviceLostCallback { _, reason, message ->
                try {
                    onDeviceLost(reason, message)
                } catch (_: Throwable) {
                    // Nothing may leave a JNI callback frame (see `dawnDirectExecutor`).
                }
            },
            uncapturedErrorCallback = UncapturedErrorCallback { _, type, message ->
                try {
                    onUncapturedError(type, message)
                } catch (_: Throwable) {
                    // Same rule.
                }
            },
        )

        val box = DawnBox<GPUDevice>()
        adapter.requestDevice(
            completions,
            descriptor,
            object : GPURequestCallback<GPUDevice> {
                override fun onResult(result: GPUDevice) {
                    box.value = result
                    box.done = true
                }

                override fun onError(exception: Exception) {
                    box.message = dawnFailureMessage(exception)
                    box.done = true
                }
            },
        )
        pump(instance, completions, "requestDevice") { box.done }
        return box.value ?: throw DawnBootstrapError("device request failed — ${box.message}")
    }

    /** Pumps events until completion. The cap is for diagnosis, not deadlock. */
    fun pump(
        instance: GPUInstance,
        completions: DawnCompletionQueue,
        what: String,
        timeoutMillis: Long = 10_000,
        done: () -> Boolean,
    ) {
        val deadline = System.nanoTime() + timeoutMillis * 1_000_000
        while (!done()) {
            instance.processEvents()
            completions.drain()
            if (done()) return
            if (System.nanoTime() >= deadline) {
                throw DawnBootstrapError("$what did not complete within ${timeoutMillis / 1000}s")
            }
            try {
                Thread.sleep(0, 500_000)
            } catch (interrupted: InterruptedException) {
                Thread.currentThread().interrupt()
                throw DawnBootstrapError("$what was interrupted", interrupted)
            }
        }
    }
}
