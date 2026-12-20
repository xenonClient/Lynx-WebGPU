package org.lynxwebgpu.android

import android.content.Context
import android.os.Handler
import android.os.Looper
import com.lynx.react.bridge.JavaOnlyArray
import com.lynx.react.bridge.JavaOnlyMap
import com.lynx.tasm.LynxView
import com.lynx.tasm.LynxViewBuilder
import com.lynx.tasm.behavior.Behavior
import com.lynx.tasm.behavior.LynxContext
import com.lynx.tasm.behavior.ui.LynxUI
import java.lang.ref.WeakReference
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import org.lynxwebgpu.android.bridge.LynxValues
import org.lynxwebgpu.android.bridge.WebGPUCanvasCompositing
import org.lynxwebgpu.android.bridge.WebGPUCanvasUI
import org.lynxwebgpu.android.bridge.WebGPUCanvasView
import org.lynxwebgpu.android.bridge.WebGPUFrameTicker
import org.lynxwebgpu.android.bridge.WebGPUNativeModule
import org.lynxwebgpu.core.WGPUAssetLoading
import org.lynxwebgpu.core.WGPUAssetProvider
import org.lynxwebgpu.core.WGPUCanvasResizeGate
import org.lynxwebgpu.core.WGPUFrameQueueGate
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUFrameTickGate
import org.lynxwebgpu.core.WGPULog
import org.lynxwebgpu.core.WebGPURuntime

/**
 * The WebGPU runtime attached to one LynxView.
 *
 * It is the shared seam between the native module (`NativeModules.WebGPU`) and the `<webgpu-canvas>`
 * element — both are built by Lynx, and both are handed this object when they are registered
 * ([LynxWebGPU.register]).
 *
 * **The app supplies the runtime.** The bridge knows only the `WebGPURuntime` interface, so swapping
 * the GPU backend leaves **both the bridge and the JS bundle untouched** — the same split as iOS.
 *
 * ```kotlin
 * val host = LynxWebGPUHost(context, LynxWebGPUContext())   // the app picks the runtime
 * ```
 */
class LynxWebGPUHost(context: Context, val runtime: WebGPURuntime) {
    private var lynxView: WeakReference<LynxView>? = null
    private val ticker = WebGPUFrameTicker()

    /**
     * JS-side tick backpressure — the next `webgpu:frame` goes out only after the shim's ack
     * (`frameHandled`). The GPU gate below cannot see the JS thread falling behind; without this one,
     * frame events pile up in the JS queue and touch handlers wait behind them for seconds.
     */
    private val tickGate = WGPUFrameTickGate()

    /**
     * When a canvas resize is applied — at once, or at the next frame boundary while a frame loop is
     * running, so a frame JS is in the middle of building never has the canvas resized under it
     * (see `WGPUCanvasResizeGate`).
     */
    private val resizeGate = WGPUCanvasResizeGate()
    private val main = Handler(Looper.getMainLooper())

    /**
     * How far JS may record ahead of [gpuThread] — one frame (see `WGPUFrameQueueGate`). It decides
     * when the shim's ack reaches [tickGate], now that "JS finished the frame" and "the frame has run"
     * are two different moments.
     */
    private val queueGate = WGPUFrameQueueGate()

    /**
     * The thread that executes batches — **the JS thread only hands them over** (`executeAsync`).
     *
     * Decoding, validation, Dawn encoding and the GPU submission all happen in `runtime.execute`.
     * Run on the JS thread they held it for about a third of every frame of a multi-pass scene
     * (measured: 18 of 53 ms), which is time the page's own JS could not use. Here they run beside it.
     *
     * **One thread, in arrival order** — that is what keeps the command stream's ordering contract
     * (a batch = its queue writes + one submit, batches in sequence: `docs/COMMAND-STREAM.md` §3-5)
     * without the stream knowing anything changed. Everything else that must land after the batches
     * recorded before it goes through the same queue ([enqueue], [afterQueued]).
     *
     * The thread exits when the queue has been idle for a while and comes back with the next task,
     * so a host whose page is gone holds no thread.
     */
    private val gpuThread = ThreadPoolExecutor(
        0, 1, GPU_THREAD_IDLE_SECONDS, TimeUnit.SECONDS, LinkedBlockingQueue(),
    ) { task -> Thread(task, "LynxWebGPU").apply { isDaemon = true } }

    /** The size of each canvas as last reported to JS in a batch result. Touched on [gpuThread] only. */
    private val reportedCanvasSizes = HashMap<String, Any?>()

    /**
     * Keeps each canvas view compositing as JS configured it (`alphaMode` → `TextureView.isOpaque`).
     * The runtime cannot do this itself — it holds only the `Surface` — so it reports `configure()` and
     * this applies it (see `WebGPUCanvasCompositing`). It takes the runtime's one configuration
     * listener: **one host per runtime**, as [detach] resetting the runtime already assumes.
     */
    private val compositing = WebGPUCanvasCompositing(runtime)

    /**
     * Where the name from JS's `loadAsset(name)` is resolved into bytes. Swap it and the app decides
     * the resolution rules and the access scope (see `WGPUAssetProvider`).
     *
     * The default allows any path — **narrow it whenever the bundle (JS) cannot be trusted**:
     * ```kotlin
     * host.assetProvider = WGPUAndroidAssetProvider(context, allowedRoots = listOf(context.cacheDir))
     * ```
     */
    @Volatile
    var assetProvider: WGPUAssetProvider = WGPUAndroidAssetProvider(context.applicationContext)

    /** Call once after the LynxView is built. Needed for frame events. */
    fun attach(lynxView: LynxView) {
        this.lynxView = WeakReference(lynxView)
        // `deltaSeconds` counts from the last tick that went out to JS — the ticker moves its origin
        // only when this returns true, so the ticks skipped below are inside the next delta.
        ticker.onFrame = frame@{ timestamp, deltaSeconds ->
            // No view: the host is detached (or its view was collected), and there is nobody to send
            // a frame to. A loop ticking here was started by a page that is going away — its JS thread
            // outlives [detach] and can still call `startFrameLoop` — and nothing else would ever stop
            // it: the Choreographer callback would hold this host, and its runtime, for good.
            val view = this.lynxView?.get()
            if (view == null) {
                ticker.stop()
                return@frame false
            }
            // The pump goes **before** the readiness gate — on a runtime whose completion notices
            // come from the pump (Dawn's processEvents), putting it after the gate means saturation
            // never clears.
            runtime.processEvents()
            // Nothing is on screen (the app is in the background, the view left its window) — there
            // is no surface to draw into, so a frame built now could only fail at getCurrentTexture.
            // iOS gets this for free: its display link stops with the app. Choreographer does not.
            if (!view.isShown) return@frame false
            // When the GPU is behind by the in-flight limit, skip this tick. Sending the event here
            // would have JS build a frame and stall **the entire JS thread** acquiring a surface
            // texture — dropping the frame is better. Once a completion returns it resumes from the
            // next tick.
            if (!runtime.isReadyForNextFrame) return@frame false
            // A resize is waiting for this frame boundary, but JS may be a frame ahead of the GPU
            // thread (see `queueGate`): the frame it last recorded can still be executing. Resizing now
            // would change the canvas under that frame — the failure the resize gate exists to prevent
            // — so the boundary waits until everything recorded has run. JS holds no frame event while
            // it waits, so nothing new is recorded; this costs a resize a tick or two and no more.
            if (resizeGate.deferredCount > 0 && queueGate.queuedFrameCount > 0) return@frame false
            // When the JS thread is the slow side, skip the tick until the previous frame event is
            // acknowledged (rAF semantics) — at most one frame event waits in the JS queue, and input
            // events interleave between frames instead of queuing behind stale ticks.
            if (!tickGate.shouldSend(at = timestamp)) return@frame false
            // The frame boundary: JS has acknowledged the previous frame and has not started this
            // one (and, when a resize is waiting, the GPU thread has finished it — see above). The resizes layout reported since go in here, and JS hears of them **before** the
            // frame event, so this frame is built for the size the surface now has.
            applyResizes(resizeGate.takeDeferred())
            val params = JavaOnlyMap()
            params.putDouble("timestamp", timestamp * 1000)
            params.putDouble("delta", deltaSeconds * 1000)
            view.sendGlobalEvent("webgpu:frame", JavaOnlyArray.of(params))
            true
        }
    }

    /**
     * Call when leaving the page — stops the frame loop and discards GPU objects.
     *
     * **The page can still call after this.** Lynx stops a view's JS thread some time after
     * `LynxView.destroy()`, so batches, queries and even a `startFrameLoop` may arrive later. None of
     * them needs guarding against here: a batch runs against the emptied runtime and fails on its
     * missing handles — or, once the app has closed the runtime, is turned away by it
     * (`LynxWebGPUContext.close`) — and a frame loop started now stops itself at its first tick (see
     * [attach]).
     */
    fun detach() {
        stopFrameLoop()
        // The batches still queued run first, so the reset does not land in the middle of the page's
        // last frame. Bounded: a GPU thread that is stuck must not hold the main thread. Past the bound
        // the reset goes ahead (the runtime serializes it against the running batch) and what is left in
        // the queue fails on its missing handles, reported to a page that is gone.
        try {
            gpuThread.submit { reportedCanvasSizes.clear() }.get(DETACH_DRAIN_MILLISECONDS, TimeUnit.MILLISECONDS)
        } catch (_: Exception) {
        }
        runtime.reset()
        resizeGate.reset()
        lynxView = null
    }

    // --- Canvases ----------------------------------------------------------------------------
    //
    // `<webgpu-canvas>` reaches the runtime through here rather than directly, for two things the
    // runtime cannot do: tell JS (the runtime has no channel to it outside a batch response), and
    // choose the moment a resize is applied (only the frame ticker knows where a frame boundary is).
    // All of it runs on the main thread — these are view callbacks.

    /**
     * The element exists, drawn by [view]. The view takes the canvas's configuration now — JS may have
     * configured before the element existed (the runtime keeps that `configure()` for it), and it
     * does not configure again.
     */
    internal fun attachCanvas(identifier: String, view: WebGPUCanvasView) {
        runtime.attachCanvas(identifier)
        compositing.attach(identifier, view)
        WGPULog.canvas.info("<webgpu-canvas> registered — $identifier")
    }

    /** A platform surface is under the canvas — the first one, or the next after the app came back. */
    internal fun setCanvasSurface(identifier: String, surface: Any, width: Long, height: Long) {
        resizeGate.surfaceAttached(identifier, width, height)
        runtime.setCanvasSurface(identifier, surface, width, height)
        WGPULog.canvas.info("<webgpu-canvas> surface attached — $identifier ${width}x$height")
        notifyCanvasChanged(identifier)
    }

    /** The platform is taking the surface back. The runtime has let go of it when this returns. */
    internal fun releaseCanvasSurface(identifier: String) {
        resizeGate.forget(identifier)
        runtime.releaseCanvasSurface(identifier)
        WGPULog.canvas.info("<webgpu-canvas> surface released — $identifier")
        // JS's cached size is of a surface that is gone: without this it keeps drawing into a canvas
        // that has nothing under it. Told, it reads 0×0 and skips its frames, as before layout.
        notifyCanvasChanged(identifier)
    }

    /** Layout changed the drawable size of a canvas that has a surface. */
    internal fun resizeCanvas(identifier: String, width: Long, height: Long) {
        when (resizeGate.resize(identifier, width, height)) {
            WGPUCanvasResizeGate.Decision.ApplyNow ->
                applyResizes(listOf(WGPUCanvasResizeGate.Resize(identifier, width, height)))
            WGPUCanvasResizeGate.Decision.Deferred ->
                WGPULog.canvas.info("<webgpu-canvas> resize held for the next frame — $identifier ${width}x$height")
            WGPUCanvasResizeGate.Decision.Unchanged -> Unit
        }
    }

    /** The element is gone (or took another `canvas-id`). */
    internal fun detachCanvas(identifier: String, view: WebGPUCanvasView?) {
        resizeGate.forget(identifier)
        view?.let { compositing.detach(identifier, it) }
        runtime.detachCanvas(identifier)
        WGPULog.canvas.info("<webgpu-canvas> detached — $identifier")
    }

    private fun applyResizes(resizes: List<WGPUCanvasResizeGate.Resize>) {
        for (resize in resizes) {
            runtime.resizeCanvas(resize.identifier, resize.width, resize.height)
            WGPULog.canvas.info("<webgpu-canvas> resized — ${resize.identifier} ${resize.width}x${resize.height}")
            notifyCanvasChanged(resize.identifier)
        }
    }

    // --- The batch queue -----------------------------------------------------------------------

    /** Runs [task] on [gpuThread], after everything queued before it. Returns at once. */
    internal fun enqueue(task: () -> Unit) {
        gpuThread.execute {
            try {
                task()
            } catch (error: Throwable) {
                // Nothing may escape: an exception here would take the thread (and the queue's order) with it.
                WGPULog.bridge.error("a queued WebGPU task failed — $error")
            }
        }
    }

    /**
     * Runs [task] on [gpuThread] after everything queued before it **and waits for its result** — for a
     * synchronous query whose answer depends on what JS has already recorded (a shader module's
     * diagnostics). The caller is held for as long as the queue takes to
     * drain, so this is not for anything a frame does routinely.
     *
     * What [task] throws is thrown here.
     */
    internal fun <T> afterQueued(task: () -> T): T =
        try {
            gpuThread.submit(Callable { task() }).get()
        } catch (error: ExecutionException) {
            throw error.cause ?: error
        }

    /**
     * Queues the batches of one bridge call (`NativeModules.WebGPU.executeAsync`) — as **one task**, run
     * in array order. The shim sends a whole frame tick's batches in one call, so the GPU thread is
     * woken once a frame rather than once a batch; each batch is still executed and reported on its
     * own, exactly as if it had crossed alone.
     *
     * The request is read on [gpuThread] after the module method has returned — Lynx builds fresh Java
     * containers for every call and does not reuse them (see `LynxValues.toMap`).
     */
    internal fun executeQueued(request: Map<String, Any?>) {
        val batches = request["batches"] as? List<*>
        if (batches == null) {
            // No batch means no batch number to answer under — the log is the only channel.
            WGPULog.bridge.error("NativeModules.WebGPU.executeAsync: `batches` (an array of batches) is required")
            return
        }
        enqueue {
            for (entry in batches) {
                @Suppress("UNCHECKED_CAST")
                val batch = entry as? Map<String, Any?> ?: continue
                val result = try {
                    runtime.execute(batch)
                } catch (error: Throwable) {
                    WGPULog.bridge.error("NativeModules.WebGPU: $error")
                    WGPUAssetLoading.failure(WGPUError.backend("the WebGPU bridge failed: $error"))
                }
                reportBatch(batch, result)
            }
        }
    }

    /**
     * Sends what a batch has to say back to JS — the `webgpu:batchresult` global event
     * (`docs/COMMAND-STREAM.md` §2). **A batch with nothing to say sends nothing**: no error, no popped
     * error scope, no canvas whose size differs from the last one reported, and no `reply` asked for.
     * That is the steady state of a frame loop, and it is what keeps the result channel off the bridge.
     *
     * Runs on [gpuThread].
     */
    private fun reportBatch(payload: Map<String, Any?>, result: Map<String, Any?>) {
        val errors = result["errors"]
        val scopes = result["errorScopes"]
        var changedCanvases: HashMap<String, Any?>? = null
        (result["canvases"] as? Map<*, *>)?.forEach { (canvas, size) ->
            if (canvas is String && reportedCanvasSizes.put(canvas, size) != size) {
                val changed = changedCanvases ?: HashMap<String, Any?>().also { changedCanvases = it }
                changed[canvas] = size
            }
        }
        if (payload["reply"] != true && errors == null && scopes == null && changedCanvases == null) return

        val report = HashMap<String, Any?>(6)
        report["batch"] = payload["batch"]
        report["recorder"] = payload["recorder"]
        if (errors != null) report["errors"] = errors
        if (scopes != null) report["errorScopes"] = scopes
        changedCanvases?.let { report["canvases"] = it }
        // The live object count rides along whenever a result is sent — never a reason to send one.
        result["objects"]?.let { report["objects"] = it }
        val params = LynxValues.toLynxMap(report)
        onMain { lynxView?.get()?.sendGlobalEvent(BATCH_RESULT_EVENT, JavaOnlyArray.of(params)) }
    }

    /**
     * Tells the shim that what it cached about a canvas (its size, its current texture) is stale —
     * the `webgpu:canvaschange` global event. The shim asks for the size again on its next use.
     *
     * Always sent **after** the runtime has the change, so the answer the shim reads back is the new
     * one; and global events reach JS in the order they were sent, so one sent ahead of a frame event
     * is handled ahead of that frame.
     */
    private fun notifyCanvasChanged(identifier: String) {
        val view = lynxView?.get() ?: return
        val params = JavaOnlyMap()
        params.putString("canvas", identifier)
        view.sendGlobalEvent(CANVAS_CHANGE_EVENT, JavaOnlyArray.of(params))
    }

    // --- Frame loop --------------------------------------------------------------------------

    /**
     * Sends the `webgpu:frame` global event in step with the display refresh.
     *
     * **The normal path is JS** — when a bundle calls `startFrameLoop(handler)`, the shim routes
     * through `NativeModules.WebGPU.startFrameLoop` to here. [attach] only wires the tick callback
     * and **does not start the loop** (so nothing ticks on a page that never draws frames).
     *
     * It is left open for the host to call directly to support driving frames from outside JS. Using
     * both paths does not double the ticks — there is one ticker, and `start` only changes its rate.
     */
    fun startFrameLoop(preferredFramesPerSecond: Int = 60) {
        // The debtor of a previous loop's tick may be gone (its listener was removed) — carrying the
        // old debt over would stall the new loop's first tick by a full timeout.
        tickGate.reset()
        queueGate.reset()
        // Also resets the delta's origin (the last tick sent to JS) — the new loop's first delta is 0.
        ticker.start(preferredFramesPerSecond)
        // On the main thread, like the ticker's own start — in order with the layout callbacks there.
        onMain { resizeGate.frameLoopStarted() }
    }

    /** Stops the frame loop. [detach] already calls it, so leaving a page needs no separate call. */
    fun stopFrameLoop() {
        ticker.stop()
        tickGate.reset()
        queueGate.reset()
        // No frame boundary is coming any more — a resize held for one is applied now.
        onMain { applyResizes(resizeGate.frameLoopStopped()) }
    }

    /**
     * The shim's ack at the end of one frame callback (`NativeModules.WebGPU.frameHandled`) —
     * presents included, idle ticks included.
     *
     * JS has finished **recording** the frame; its batches may still be waiting on [gpuThread]. The
     * tick gate is cleared now if JS is within its allowance ([queueGate] — one frame ahead), and
     * otherwise when the GPU thread has caught up: the task queued here runs after the frame's last
     * batch, which is what "this frame has executed" means.
     */
    fun frameTickHandled() {
        if (queueGate.frameRecorded()) tickGate.acknowledge()
        enqueue {
            if (queueGate.frameExecuted()) tickGate.acknowledge()
        }
    }

    private fun onMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) block() else main.post(block)
    }

    private companion object {
        const val CANVAS_CHANGE_EVENT = "webgpu:canvaschange"
        const val BATCH_RESULT_EVENT = "webgpu:batchresult"

        /** How long the GPU thread outlives an empty queue. */
        const val GPU_THREAD_IDLE_SECONDS = 5L

        /** How long [detach] waits for the batches still queued before resetting anyway. */
        const val DETACH_DRAIN_MILLISECONDS = 500L
    }
}

/** What this library registers with Lynx. */
object LynxWebGPU {
    /** The tag name used from JS. */
    const val elementName = "webgpu-canvas"

    /** The module name used from JS (`NativeModules.WebGPU`). */
    const val moduleName = "WebGPU"

    /**
     * Registers the native module and the custom element with a LynxView under construction.
     *
     * ```kotlin
     * val host = LynxWebGPUHost(context, LynxWebGPUContext())   // the app picks the runtime
     * val builder = LynxViewBuilder()
     * LynxWebGPU.register(builder, host)
     * val lynxView = builder.build(context)
     * host.attach(lynxView)   // needed for frame events
     * ```
     */
    fun register(builder: LynxViewBuilder, host: LynxWebGPUHost) {
        builder.registerModule(moduleName, WebGPUNativeModule::class.java, host)
        // Lynx builds the element through this factory, so the host goes in by constructor — iOS has
        // to look it up through the root view instead, because there Lynx instantiates the element
        // class itself.
        builder.addBehavior(object : Behavior(elementName) {
            override fun createUI(context: LynxContext): LynxUI<*> = WebGPUCanvasUI(context, host)
        })
    }
}
