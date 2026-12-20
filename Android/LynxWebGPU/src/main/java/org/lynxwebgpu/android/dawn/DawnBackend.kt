package org.lynxwebgpu.android.dawn

import android.view.Surface
import androidx.webgpu.AdapterType
import androidx.webgpu.BufferUsage
import androidx.webgpu.CompareFunction
import androidx.webgpu.CompilationMessageType
import androidx.webgpu.Constants
import androidx.webgpu.DeviceLostReason
import androidx.webgpu.GPUAdapter
import androidx.webgpu.GPUAdapterInfo
import androidx.webgpu.GPUBindGroupDescriptor
import androidx.webgpu.GPUBindGroupEntry
import androidx.webgpu.GPUBindGroupLayoutDescriptor
import androidx.webgpu.GPUBindGroupLayoutEntry
import androidx.webgpu.GPUBlendComponent
import androidx.webgpu.GPUBlendState
import androidx.webgpu.GPUBuffer
import androidx.webgpu.GPUBufferBindingLayout
import androidx.webgpu.GPUBufferDescriptor
import androidx.webgpu.GPUColorTargetState
import androidx.webgpu.GPUCommandEncoder
import androidx.webgpu.GPUCompilationInfo
import androidx.webgpu.GPUComputePassDescriptor
import androidx.webgpu.GPUComputePassEncoder
import androidx.webgpu.GPUComputePipelineDescriptor
import androidx.webgpu.GPUComputeState
import androidx.webgpu.GPUConstantEntry
import androidx.webgpu.GPUDepthStencilState
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUExtent3D
import androidx.webgpu.GPUFragmentState
import androidx.webgpu.GPUInstance
import androidx.webgpu.GPULimits
import androidx.webgpu.GPUMultisampleState
import androidx.webgpu.GPUOrigin3D
import androidx.webgpu.GPUPassTimestampWrites
import androidx.webgpu.GPUPipelineLayout
import androidx.webgpu.GPUPipelineLayoutDescriptor
import androidx.webgpu.GPUPrimitiveState
import androidx.webgpu.GPUQuerySetDescriptor
import androidx.webgpu.GPUQueue
import androidx.webgpu.GPURenderBundleEncoderDescriptor
import androidx.webgpu.GPURenderPassColorAttachment
import androidx.webgpu.GPURenderPassDepthStencilAttachment
import androidx.webgpu.GPURenderPassDescriptor
import androidx.webgpu.GPURenderPassEncoder
import androidx.webgpu.GPURenderPipelineDescriptor
import androidx.webgpu.GPURequestCallback
import androidx.webgpu.GPUSamplerBindingLayout
import androidx.webgpu.GPUSamplerDescriptor
import androidx.webgpu.GPUShaderModuleDescriptor
import androidx.webgpu.GPUShaderSourceWGSL
import androidx.webgpu.GPUStencilFaceState
import androidx.webgpu.GPUStorageTextureBindingLayout
import androidx.webgpu.GPUTexelCopyBufferInfo
import androidx.webgpu.GPUTexelCopyBufferLayout
import androidx.webgpu.GPUTexelCopyTextureInfo
import androidx.webgpu.GPUTextureBindingLayout
import androidx.webgpu.GPUTextureDescriptor
import androidx.webgpu.GPUTextureViewDescriptor
import androidx.webgpu.GPUVertexAttribute
import androidx.webgpu.GPUVertexBufferLayout
import androidx.webgpu.GPUVertexState
import androidx.webgpu.IndexFormat
import androidx.webgpu.MapMode
import androidx.webgpu.OptionalBool
import androidx.webgpu.TextureAspect
import androidx.webgpu.TextureFormat
import androidx.webgpu.WebGpuException
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import org.lynxwebgpu.core.WGPUAcquiredSurfaceTexture
import org.lynxwebgpu.core.WGPUBackend
import org.lynxwebgpu.core.WGPUBackendCapabilities
import org.lynxwebgpu.core.WGPUBindGroupLayoutCreation
import org.lynxwebgpu.core.WGPUBindGroupLayoutEntry
import org.lynxwebgpu.core.WGPUBindingLayout
import org.lynxwebgpu.core.WGPUBlendComponent
import org.lynxwebgpu.core.WGPUBufferDescriptor
import org.lynxwebgpu.core.WGPUBufferUsage
import org.lynxwebgpu.core.WGPUBundleResolver
import org.lynxwebgpu.core.WGPUCanvasConfiguration
import org.lynxwebgpu.core.WGPUCanvasToneMappingMode
import org.lynxwebgpu.core.WGPUColor
import org.lynxwebgpu.core.WGPUCommand
import org.lynxwebgpu.core.WGPUCompilationMessage
import org.lynxwebgpu.core.WGPUComputePipelineCreation
import org.lynxwebgpu.core.WGPUComputePipelineDescriptor
import org.lynxwebgpu.core.WGPUComputePipelineInfo
import org.lynxwebgpu.core.WGPUDebugScope
import org.lynxwebgpu.core.WGPUDeferredErrorQueue
import org.lynxwebgpu.core.WGPUDispatchWorkgroupsCommand
import org.lynxwebgpu.core.WGPUDrawCommand
import org.lynxwebgpu.core.WGPUDrawIndexedCommand
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUExtent3D
import org.lynxwebgpu.core.WGPULog
import org.lynxwebgpu.core.WGPUOrigin3D
import org.lynxwebgpu.core.WGPUPixelReadback
import org.lynxwebgpu.core.WGPUPredefinedColorSpace
import org.lynxwebgpu.core.WGPUQuerySetDescriptor
import org.lynxwebgpu.core.WGPURenderBundleDescriptor
import org.lynxwebgpu.core.WGPURenderPipelineCreation
import org.lynxwebgpu.core.WGPURenderPipelineDescriptor
import org.lynxwebgpu.core.WGPURenderPipelineInfo
import org.lynxwebgpu.core.WGPUResolvedBindGroupEntry
import org.lynxwebgpu.core.WGPUResolvedComputePass
import org.lynxwebgpu.core.WGPUResolvedIndexBinding
import org.lynxwebgpu.core.WGPUResolvedPipeline
import org.lynxwebgpu.core.WGPUResolvedPipelineLayout
import org.lynxwebgpu.core.WGPUResolvedRenderPass
import org.lynxwebgpu.core.WGPUResolvedTimestampWrites
import org.lynxwebgpu.core.WGPUResult
import org.lynxwebgpu.core.WGPUSamplerDescriptor
import org.lynxwebgpu.core.WGPUSetScissorRectCommand
import org.lynxwebgpu.core.WGPUSetViewportCommand
import org.lynxwebgpu.core.WGPUShaderLanguage
import org.lynxwebgpu.core.WGPUShaderModuleCreation
import org.lynxwebgpu.core.WGPUShaderModuleDescriptor
import org.lynxwebgpu.core.WGPUStencilFaceState
import org.lynxwebgpu.core.WGPUSurfaceCreation
import org.lynxwebgpu.core.WGPUSurfaceReport
import org.lynxwebgpu.core.WGPUTextureDescriptor
import org.lynxwebgpu.core.WGPUTextureFormat
import org.lynxwebgpu.core.WGPUTextureUsage
import org.lynxwebgpu.core.WGPUTextureViewDescriptor

/**
 * The **Dawn implementation** of `WGPUBackend` on `androidx.webgpu` — the Kotlin counterpart of iOS's
 * `DawnBackend` (`iOS/Projects/DawnCheck/Sources/DawnBackend.swift`), verb for verb and in the same
 * order, so the two can be read side by side when an op is added.
 *
 * Orchestration (decoding, error scopes, frame lifetime, the mapping gate, serialization) is all done
 * by `WGPUBackendEngine` (Core). What this file does is really only encoding: interpreted Core values →
 * binding calls (`DawnEnum`), plus safe conversion of JS-derived integers (the `dawnU32` family —
 * validation instead of a silently wrapped value).
 *
 * ## How Dawn errors are moved onto the wire model
 *
 * - Handle, state and range errors are turned into path-tagged validation by **the engine**.
 * - Dawn's own validation errors all arrive through the device's **uncaptured callback** (no device scope is
 *   pushed). Dawn calls it synchronously inside the offending API call, so the engine drains the sink
 *   **after every command** (`drainImmediateDiagnostics()`) and files each error with the error scopes open
 *   when that command ran. What surfaces only at Finish/submit or on a pump is reclaimed in
 *   `collectBatchDiagnostics()`; anything later still rides the next batch (`docs/COMMAND-STREAM.md` §2).
 *
 * ## What the bindings change (the reasons live where they apply)
 *
 * - **Completions come from the pump only.** One-shot callbacks are queued and run in [pumpEvents]
 *   (`DawnCompletionQueue`) — the bindings would otherwise let Dawn call them inside arbitrary verbs.
 * - **Everything made here is closed here.** A binding object has no finalizer: encoders, command
 *   buffers and staging buffers are closed as soon as they are done with, the backend's own objects in
 *   [close], and what the engine holds in each wrapper's `release()` (`DawnObjects.kt`).
 * - **A failed creation is a wrapper around a null handle**, not a null — checked with `dawnIsNull`.
 *
 * ## Lifetime
 *
 * Construction brings Dawn up synchronously and throws [DawnBootstrapError] when it cannot. [close]
 * drops the queue, device, adapter and instance; no verb may be called after it — **nothing here
 * checks**: a binding object keeps its handle after `close()`, so a verb called later hands Dawn a
 * dead pointer. The engine is what keeps that promise (`WGPUBackendEngine.close` calls this as its
 * last verb, under the execution lock, and turns away whatever arrives afterwards). Objects the
 * engine still holds may be released after it (each owns its own reference).
 */
class DawnBackend : WGPUBackend, AutoCloseable {
    private val instance: GPUInstance
    private val adapter: GPUAdapter
    private val device: GPUDevice
    private val queue: GPUQueue

    /**
     * The adapter's limits — what the device was created with, and what `adapterInfo` advertises.
     * Null if the query failed.
     */
    private val adapterLimits: GPULimits?

    /**
     * The spec spellings of the advertisable features — the compression support query and adapterInfo
     * use the same list.
     */
    private val featureLabels: Set<String>

    /**
     * Device errors outside a scope (uncaptured) — `drainImmediateDiagnostics` (per command) and
     * `collectBatchDiagnostics` (batch end) drain them.
     */
    private val uncaptured = WGPUDeferredErrorQueue()

    /** One-shot callbacks waiting for the pump (see `DawnCompletionQueue`). */
    private val completions = DawnCompletionQueue()

    /**
     * The engine closures those callbacks will call — completed by `reset()`/`close()` when no pump is
     * going to (see `DawnOutstanding`).
     */
    private val outstanding = DawnOutstanding()

    /** Staging for bytes on their way into `queue.writeBuffer` / `queue.writeTexture`. */
    private val upload = DawnUploadBuffer()

    // Batch lifetime state (beginBatch ~ submit)
    private var commandEncoder: GPUCommandEncoder? = null
    private var renderPass: GPURenderPassEncoder? = null
    private var computePass: GPUComputePassEncoder? = null

    /** The canvases handed a texture this frame — `submit(present = true)` sends them to the screen. */
    private val presentTargets = LinkedHashMap<String, DawnCanvas>()

    /**
     * What `getPreferredCanvasFormat()` answers. `adapterInfo()` is asked before any canvas exists, so
     * it starts as the format Android's Vulkan surfaces list first in practice and is replaced by the
     * measured answer when the first window surface arrives. (iOS can simply say `bgra8unorm` — every
     * `CAMetalLayer` takes it. An Android surface often does not take BGRA at all.)
     */
    private var preferredCanvasFormat = WGPUTextureFormat.Rgba8unorm
    private var preferredCanvasFormatMeasured = false

    /** Set by [close] — the device-lost callback that our own teardown raises is not an error. */
    @Volatile
    private var closed = false

    init {
        val session = bringUp()
        instance = session.instance
        adapter = session.adapter
        device = session.device
        queue = session.queue
        adapterLimits = session.limits
        featureLabels = DawnBootstrap.supportedFeatures(adapter).mapNotNull { DawnEnum.featureLabel(it) }.toSet()
    }

    private class Session(
        val instance: GPUInstance,
        val adapter: GPUAdapter,
        val device: GPUDevice,
        val queue: GPUQueue,
        val limits: GPULimits?,
    )

    /** Instance → adapter → device → queue. A step that fails closes the ones before it — nothing else will. */
    private fun bringUp(): Session {
        val instance = DawnBootstrap.createInstance()
        var adapter: GPUAdapter? = null
        var device: GPUDevice? = null
        try {
            val newAdapter = DawnBootstrap.requestAdapter(instance, completions)
            adapter = newAdapter
            val limits = DawnBootstrap.adapterLimits(newAdapter)
            val sink = uncaptured
            val newDevice = DawnBootstrap.requestDevice(
                instance, newAdapter, completions, limits,
                onUncapturedError = { type, message ->
                    sink.report(DawnEnum.errorType(type, message))
                },
                onDeviceLost = { reason, message ->
                    // Dropping the device's last reference in `close()` reports `Destroyed` — ours, not a loss.
                    if (!(closed && reason == DeviceLostReason.Destroyed)) {
                        sink.report(WGPUError.backend("Dawn: the device was lost (reason $reason) — $message"))
                        WGPULog.device.error("Dawn device lost (reason $reason) — $message")
                    }
                },
            )
            device = newDevice
            // `GPUDevice.queue` returns a new reference on every read — taken once and closed in `close()`.
            val queue = newDevice.queue
            if (dawnIsNull(queue.handle)) {
                throw DawnBootstrapError("wgpuDeviceGetQueue failed")
            }
            return Session(instance, newAdapter, newDevice, queue, limits)
        } catch (failure: Exception) {
            closed = true
            device?.close()
            adapter?.close()
            instance.close()
            throw failure as? DawnBootstrapError
                ?: DawnBootstrapError("Dawn could not be brought up — ${failure.message ?: failure}", failure)
        }
    }

    /**
     * Drops Dawn — the counterpart of iOS's `deinit`. Idempotent. Completions still queued are run
     * first, so every `readBuffer`/`submit` closure the engine handed over gets its call.
     */
    override fun close() {
        if (closed) return
        repeat(2) { pumpEvents() }
        // Whatever is still waiting on the GPU will not be waited for: fail it now, while the engine
        // can still hear it.
        outstanding.abandonAll()
        closed = true
        endOpenPasses()
        commandEncoder?.close()
        commandEncoder = null
        presentTargets.clear()
        queue.close()
        device.close()
        adapter.close()
        instance.close()
        // Dropping the instance cancels whatever was still pending. Those callbacks find their closures
        // already completed above and only close the staging buffers they own.
        completions.drain()
    }

    // --- Capabilities ------------------------------------------------------------------------

    override val capabilities: WGPUBackendCapabilities
        get() = WGPUBackendCapabilities(
            supportsNativeRenderBundles = true,
            // The device is created with the adapter's limits, so this is the limit Dawn enforces — and
            // the one `adapterInfo` advertises. (iOS hard-codes the spec default 8, which is what every
            // Apple adapter reports; Android adapters vary.)
            maxVertexBufferSlots = adapterLimits?.let { dawnUnsigned(it.maxVertexBuffers) } ?: 8,
            // mapAsync completion only comes out of the pump — for scenes with no frame ticker the engine
            // runs a self pump (`WGPUBackendCapabilities` documentation).
            needsEventPump = true,
            // Dawn carries the browser's validator wholesale — Dawn does the spec validation, and only
            // bridging plus minimal exception handling is left above the engine. That is why the verbs in this
            // file take JS-derived integers **strictly through the dawn* safe conversions** (refusing a value
            // the bindings would otherwise wrap is this side's job).
            validatesNatively = true,
        )

    override fun supportsTextureCompression(format: WGPUTextureFormat): Boolean {
        val feature = DawnEnum.compressionFeature(format) ?: return true
        return featureLabels.contains(feature)
    }

    /**
     * Nothing to refuse here. (iOS blocks indirect draws on the simulator, whose Metal dies on an
     * assertion; every Vulkan device Dawn runs on has them, the emulator's software one included.)
     */
    override fun ensureIndirectSupported() {}

    override fun pumpEvents() {
        instance.processEvents()
        completions.drain()
    }

    override fun reset() {
        endOpenPasses()
        commandEncoder?.close()
        commandEncoder = null
        presentTargets.clear()
        uncaptured.drain()
        upload.trim()
        // The engine is discarding everything and may never pump again: every read and submit still
        // waiting on the GPU is completed here rather than left hanging.
        outstanding.abandonAll()
    }

    // --- Batch lifetime ----------------------------------------------------------------------

    override fun beginBatch() {
        // If the previous batch ended without a submit, clean up the leftover encoder (it should be unreachable).
        endOpenPasses()
        commandEncoder?.close()
        commandEncoder = null
        // Batch errors are collected through the **uncaptured callback** — a device error scope returns only
        // the first error, so multiple rejections in one batch (several out-of-range values, say) get flattened.
        // uncaptured delivers each error individually, matching the browser's error density.
    }

    override fun collectBatchDiagnostics(): List<WGPUError> {
        // Encoder errors are raised at Finish (in submit), and some callbacks only come out of the
        // pump. Pump a few times to reclaim this batch's share — whatever still arrives late rides on
        // the next batch as the deferred error contract says (`WGPUDeferredErrorQueue`).
        repeat(3) { pumpEvents() }
        return uncaptured.drain()
    }

    override fun drainImmediateDiagnostics(): List<WGPUError> =
        // No pump — the uncaptured callback fires synchronously inside the failing call, so this
        // command's errors are already in the sink. Draining here is what lets a `push → create → pop` in
        // one batch catch the creation error in its scope.
        uncaptured.drain()

    override fun isCascadingEcho(diagnostic: WGPUError): Boolean =
        // The cascading echo of an invalid object is a downstream repeat of the root error. The engine
        // drops it from the batch result when the root is there too — a scene overlay only shows the
        // last error, so unfiltered the echo always hides the root (it really did in the stencil scene).
        diagnostic.message.contains("is invalid due to a previous error")

    override val hasPendingWork: Boolean get() = commandEncoder != null

    override fun ensureSubmittableWork() {
        try {
            ensureEncoder()
        } catch (_: WGPUError) {
            // Failure passes silently — the next batch tries again.
        }
    }

    override fun submit(present: Boolean, onCompleted: (WGPUError?) -> Unit) {
        endOpenPasses()
        val encoder = commandEncoder ?: return
        val commandBuffer = encoder.finish()
        if (!dawnIsNull(commandBuffer.handle)) {
            queue.submit(arrayOf(commandBuffer))
            commandBuffer.close()
        }
        encoder.close()
        commandEncoder = null

        // present comes **after** submit (the opposite of Metal, which presents before commit — a backend rule).
        if (present) {
            for (canvas in presentTargets.values) canvas.present()
            presentTargets.clear()
        }
        // GPU failures arrive through the uncaptured / device-lost channel — the completion notification
        // is sent as success.
        // The callback comes back on the pump (the host tick).
        val pending = outstanding.track { onCompleted(null) }
        queue.onSubmittedWorkDone(
            completions,
            object : GPURequestCallback<Unit> {
                override fun onResult(result: Unit) {
                    if (pending.claim()) onCompleted(null)
                }

                override fun onError(exception: Exception) {
                    if (pending.claim()) onCompleted(null)
                }
            },
        )
    }

    /**
     * Releases one canvas's acquisition we could not draw — called by the engine when that canvas's frame
     * ended without a present (a reclaim on re-acquisition, or a detach). The surface texture itself is
     * released by the engine as it expires the frame-scoped handles, so all that happens here is dropping
     * the present target — left behind, the next present would put out that canvas's undrawn frame.
     */
    override fun discardAcquiredFrame(canvas: String) {
        presentTargets.remove(canvas)
    }

    // --- Encoder lifetime --------------------------------------------------------------------

    private fun ensureEncoder(): GPUCommandEncoder {
        commandEncoder?.let { return it }
        // A null handle can come back on a device loss and the like — using it is an immediate crash.
        val encoder = device.createCommandEncoder()
        if (dawnIsNull(encoder.handle)) {
            throw WGPUError.backend("failed to create the command encoder (device lost?)")
        }
        commandEncoder = encoder
        return encoder
    }

    private fun endOpenPasses() {
        renderPass?.let { pass ->
            pass.end()
            pass.close()
            renderPass = null
        }
        computePass?.let { pass ->
            pass.end()
            pass.close()
            computePass = null
        }
    }

    override fun endPass() {
        endOpenPasses()
    }

    // --- Buffers -----------------------------------------------------------------------------

    override fun makeBuffer(descriptor: WGPUBufferDescriptor): WGPUBackend.Buffer {
        val needsInitialData = descriptor.initialData != null
        val buffer = device.createBuffer(
            GPUBufferDescriptor(
                usage = dawnFlags(descriptor.usage.rawValue, "usage"),
                size = dawnU64(descriptor.size, "size"),
                label = descriptor.label,
                mappedAtCreation = descriptor.mappedAtCreation || needsInitialData,
            )
        )
        if (dawnIsNull(buffer.handle)) {
            throw WGPUError.outOfMemory("failed to create the GPUBuffer")
        }
        val data = descriptor.initialData
        if (data != null && data.isNotEmpty()) {
            // Dawn hands out a mapped range only when its size is a multiple of 4, and the initial data
            // need not be one (a 6-byte index list in an 8-byte buffer). Asking for exactly the data's
            // length there gets no range at all and the data would be dropped without a word, so the
            // range is rounded up — never past the buffer, whose own size Dawn has already required to
            // be a multiple of 4. An invalid buffer has no range either way; Dawn reported that itself.
            val rangeLength = minOf(descriptor.size, (data.size.toLong() + 3) / 4 * 4)
            val mapped = mappedRange(buffer, 0, rangeLength)
            if (mapped != null && data.size <= mapped.remaining()) mapped.put(data)
        }
        val created = DawnBufferObject(buffer, descriptor.size, descriptor.usage)
        if (descriptor.mappedAtCreation) {
            created.dawnMapped = true
        } else if (needsInitialData) {
            buffer.unmap()
        }
        return created
    }

    override fun writeBuffer(buffer: WGPUBackend.Buffer, offset: Long, data: ByteArray) {
        val dawnOffset = dawnU64(offset, "bufferOffset")
        queue.writeBuffer(dawnBuffer(buffer).buffer, dawnOffset, upload.wrap(data, 0, data.size))
    }

    override fun unmapBuffer(buffer: WGPUBackend.Buffer) {
        val target = dawnBuffer(buffer)
        target.mapGeneration += 1   // a write mapping still pending is aborted — its callback is stale
        if (target.dawnMapped) {
            target.buffer.unmap()
            target.dawnMapped = false
        }
    }

    override fun readBuffer(
        buffer: WGPUBackend.Buffer, offset: Long, length: Long,
        deliver: (WGPUResult<ByteArray>) -> Unit,
    ) {
        val source = dawnBuffer(buffer)
        if (offset < 0 || length < 0) {
            deliver(
                WGPUResult.Failure(
                    WGPUError.validation("readBuffer range (offset $offset, length $length) is negative")
                )
            )
            return
        }
        // With MAP_READ, map directly; without it, copy through staging (which needs COPY_SRC).
        val mappable = source.usage.contains(WGPUBufferUsage.MapRead)
        if (!mappable && !source.usage.contains(WGPUBufferUsage.CopySrc)) {
            deliver(WGPUResult.Failure(WGPUError.validation("readBuffer needs either MAP_READ or COPY_SRC usage")))
            return
        }
        // The engine has already checked the range; the arithmetic below relies on it, so it is not
        // taken on trust.
        if (offset > source.size || length > source.size - offset) {
            deliver(
                WGPUResult.Failure(
                    WGPUError.validation(
                        "readBuffer range (offset $offset, length $length) lies outside the buffer (${source.size}B)"
                    )
                )
            )
            return
        }
        // An empty range has no bytes to wait for — and nothing to align.
        if (length == 0L) {
            deliver(WGPUResult.Success(ByteArray(0)))
            return
        }
        // **A limit of WebGPU over Dawn, not a design choice.** Dawn copies between buffers and hands
        // out mapped ranges in 4-byte units, so the last `size % 4` bytes of a buffer whose size is not
        // a multiple of 4 can be reached by neither path below (a browser cannot map them either; iOS's
        // Metal runtime can). The range is refused by name: widening it would run past the buffer, Dawn
        // would reject the copy, and the read would come back as zeros reported as success — which is
        // what this did before the check (seen on the emulator: `[9, 8, 7, 6, 0, 0]` read as six zeros).
        // Reading those bytes would take a buffer that Dawn sees as padded to a multiple of 4; that
        // loosens Dawn's own range validation for the buffer by up to 3 bytes, and has not been done.
        val reachable = source.size - source.size % 4
        if (offset + length > reachable) {
            deliver(
                WGPUResult.Failure(
                    WGPUError.validation(
                        "readBuffer cannot reach the last ${source.size - reachable} byte(s) of a buffer whose " +
                            "size (${source.size}B) is not a multiple of 4 — Dawn copies and maps in 4-byte " +
                            "units (asked for offset $offset, length $length). Size the buffer to a multiple of 4"
                    )
                )
            )
            return
        }
        if (mappable) {
            mapAndDeliver(
                buffer = source.buffer, owner = source, mapSize = reachable,
                readOffset = offset, readLength = length,
                releaseAfter = null, deliver = deliver,
            )
        } else {
            // A buffer-to-buffer copy takes offsets and a size that are multiples of 4, and the range
            // asked for need be neither. The copy covers the range widened to those bounds; the caller's
            // bytes are cut back out of it once it is mapped.
            val copyStart = offset - offset % 4
            val copyLength = (offset + length + 3) / 4 * 4 - copyStart
            val staging = device.createBuffer(
                GPUBufferDescriptor(usage = BufferUsage.CopyDst or BufferUsage.MapRead, size = copyLength)
            )
            val encoder = device.createCommandEncoder()
            if (dawnIsNull(staging.handle) || dawnIsNull(encoder.handle)) {
                if (!dawnIsNull(staging.handle)) staging.close()
                if (!dawnIsNull(encoder.handle)) encoder.close()
                deliver(WGPUResult.Failure(WGPUError.outOfMemory("failed to create the readback staging buffer")))
                return
            }
            encoder.copyBufferToBuffer(source.buffer, copyStart, staging, 0, copyLength)
            val commandBuffer = encoder.finish()
            if (!dawnIsNull(commandBuffer.handle)) {
                queue.submit(arrayOf(commandBuffer))
                commandBuffer.close()
            }
            encoder.close()
            mapAndDeliver(
                buffer = staging, owner = null, mapSize = copyLength,
                readOffset = offset - copyStart, readLength = length,
                releaseAfter = staging, deliver = deliver,
            )
        }
    }

    /**
     * Starts a mapAsync and, in the callback (which arrives on the pump), lifts the bytes out and calls deliver.
     *
     * @param owner the engine-held wrapper `buffer` belongs to, or null for a staging buffer of our own.
     *   A completion is queued before it runs, and the engine may release the wrapper in between — the
     *   callback must not touch a buffer whose reference is already gone.
     */
    private fun mapAndDeliver(
        buffer: GPUBuffer,
        owner: DawnBufferObject?,
        mapSize: Long,
        readOffset: Long,
        readLength: Long,
        releaseAfter: GPUBuffer?,
        deliver: (WGPUResult<ByteArray>) -> Unit,
    ) {
        val pending = outstanding.track {
            deliver(WGPUResult.Failure(WGPUError.backend("mapAsync failed — the device was reset first")))
        }
        buffer.mapAsync(
            MapMode.Read, 0, mapSize, completions,
            object : GPURequestCallback<Unit> {
                override fun onResult(result: Unit) {
                    try {
                        // Not live: `reset()`/`close()` already completed the read as a failure, and all
                        // that is left to do here is tidy up.
                        val live = pending.claim()
                        if (closed || (owner != null && owner.isReleased)) {
                            if (live) {
                                deliver(
                                    WGPUResult.Failure(
                                        WGPUError.backend("mapAsync failed — the buffer was destroyed first")
                                    )
                                )
                            }
                            return
                        }
                        val data = if (live) copyMappedBytes(buffer, mapSize, readOffset, readLength) else null
                        buffer.unmap()
                        if (!live) return
                        if (data == null) {
                            deliver(
                                WGPUResult.Failure(
                                    WGPUError.backend(
                                        "could not obtain the mapped range (offset $readOffset, length $readLength)"
                                    )
                                )
                            )
                        } else {
                            deliver(WGPUResult.Success(data))
                        }
                    } finally {
                        releaseAfter?.close()
                    }
                }

                override fun onError(exception: Exception) {
                    try {
                        if (pending.claim()) {
                            deliver(
                                WGPUResult.Failure(
                                    WGPUError.backend("mapAsync failed — ${dawnFailureMessage(exception)}")
                                )
                            )
                        }
                    } finally {
                        releaseAfter?.close()
                    }
                }
            },
        )
    }

    /**
     * Copies `[offset, offset + length)` out of a buffer whose read mapping covers `[0, mappedSize)`.
     * Null when the range does not lie inside the mapping.
     *
     * The range is checked in `Long` arithmetic first — a `ByteBuffer` and a `ByteArray` are indexed by
     * `Int`. Dawn hands out a range only at an offset that is a multiple of 8 with a size that is a
     * multiple of 4, so the window asked for is widened to those bounds and the caller's bytes are cut
     * out of it (asking for the caller's range as it is would fail for any other one).
     */
    private fun copyMappedBytes(buffer: GPUBuffer, mappedSize: Long, offset: Long, length: Long): ByteArray? {
        if (offset < 0 || length < 0 || offset > mappedSize || length > mappedSize - offset) return null
        if (length == 0L) return ByteArray(0)
        val windowStart = offset - offset % 8
        val windowEnd = minOf(mappedSize, (offset + length + 3) / 4 * 4)
        val window = mappedRange(buffer, windowStart, windowEnd - windowStart, writable = false) ?: return null
        val skip = (offset - windowStart).toInt()
        if (length > window.remaining() - skip) return null
        val bytes = ByteArray(length.toInt())
        window.position(skip)
        window.get(bytes)
        return bytes
    }

    /**
     * A view of a mapped range, or null when Dawn has none to give (the buffer is not mapped there, or
     * is invalid). The bindings report that case by throwing.
     *
     * The size is always explicit and at most `Int.MAX_VALUE`: the bindings wrap the range with
     * `NewDirectByteBuffer`, whose capacity is a `jint` — a longer range (which `WHOLE_MAP_SIZE` on a
     * large buffer would produce) is not an exception there but a JNI abort.
     */
    private fun mappedRange(buffer: GPUBuffer, offset: Long, size: Long, writable: Boolean = true): ByteBuffer? {
        if (offset < 0 || size < 0 || size > Int.MAX_VALUE) return null
        return try {
            if (writable) buffer.getMappedRange(offset, size) else buffer.getConstMappedRange(offset, size)
        } catch (_: Exception) {
            null
        }
    }

    /**
     * `mapAsync(GPUMapMode.WRITE)` — a real Dawn write mapping of the MAP_WRITE buffer itself. The
     * mapped range starts as the buffer's current contents (spec), which go to JS; the buffer **stays
     * mapped** until `unmapBuffer`, and `writeMappedBuffer` copies JS's bytes into it right before.
     * (`queue.writeBuffer` cannot serve the write-back: a MAP_WRITE buffer has no COPY_DST usage.)
     */
    override fun mapBufferForWrite(
        buffer: WGPUBackend.Buffer, offset: Long, length: Long,
        deliver: (WGPUResult<ByteArray>) -> Unit,
    ) {
        val target = dawnBuffer(buffer)
        val native = target.buffer
        // Marked up front so an unmap while still pending also releases it (Dawn aborts the map).
        target.dawnMapped = true
        target.mapGeneration += 1
        val generation = target.mapGeneration
        val pending = outstanding.track {
            deliver(WGPUResult.Failure(WGPUError.backend("mapAsync(WRITE) failed — the device was reset first")))
        }
        native.mapAsync(
            MapMode.Write, offset, length, completions,
            object : GPURequestCallback<Unit> {
                override fun onResult(result: Unit) {
                    val live = pending.claim()
                    // A mapping `unmapBuffer` aborted may report after a newer one began — it must not touch
                    // the newer mapping's state (clearing `dawnMapped` would make its unmap skip the Dawn unmap).
                    if (target.mapGeneration != generation) {
                        // Defensive: Dawn reports an unmapped pending map as Aborted, so this is not expected —
                        // but a stale success must not read the newer mapping's range either way.
                        if (live) {
                            deliver(
                                WGPUResult.Failure(WGPUError.backend("mapAsync(WRITE) was superseded by unmap()"))
                            )
                        }
                        return
                    }
                    if (closed || target.isReleased) {
                        if (live) {
                            deliver(
                                WGPUResult.Failure(
                                    WGPUError.backend("mapAsync(WRITE) failed — the buffer was destroyed first")
                                )
                            )
                        }
                        return
                    }
                    if (!live) {
                        // `reset()` already failed this mapping: nobody is going to write it back or unmap it.
                        native.unmap()
                        target.dawnMapped = false
                        return
                    }
                    if (length <= 0) {
                        deliver(WGPUResult.Success(ByteArray(0)))
                        return
                    }
                    val mapped = mappedRange(native, offset, length)
                    if (mapped == null || mapped.remaining() < length) {
                        native.unmap()
                        target.dawnMapped = false
                        deliver(
                            WGPUResult.Failure(
                                WGPUError.backend("could not obtain the mapped range (offset $offset, length $length)")
                            )
                        )
                        return
                    }
                    val bytes = ByteArray(length.toInt())
                    mapped.get(bytes)
                    deliver(WGPUResult.Success(bytes))
                }

                override fun onError(exception: Exception) {
                    if (target.mapGeneration == generation) target.dawnMapped = false
                    if (pending.claim()) {
                        deliver(
                            WGPUResult.Failure(
                                WGPUError.backend("mapAsync(WRITE) failed — ${dawnFailureMessage(exception)}")
                            )
                        )
                    }
                }
            },
        )
    }

    override fun writeMappedBuffer(buffer: WGPUBackend.Buffer, offset: Long, data: ByteArray) {
        val target = dawnBuffer(buffer)
        val mapped = if (target.dawnMapped) mappedRange(target.buffer, offset, data.size.toLong()) else null
        if (mapped == null || mapped.remaining() < data.size) {
            throw WGPUError.backend(
                "the buffer is not mapped for writing at the Dawn level (offset $offset, ${data.size}B)"
            )
        }
        mapped.put(data)
    }

    // --- Textures ----------------------------------------------------------------------------

    override fun makeTexture(descriptor: WGPUTextureDescriptor): WGPUBackend.Texture {
        val texture = device.createTexture(
            GPUTextureDescriptor(
                label = descriptor.label,
                usage = dawnFlags(descriptor.usage.rawValue, "usage"),
                dimension = DawnEnum.textureDimension(descriptor.dimension),
                size = DawnEnum.extent(descriptor.size, "size"),
                format = DawnEnum.textureFormat(descriptor.format),
                mipLevelCount = dawnU32(descriptor.mipLevelCount, "mipLevelCount"),
                sampleCount = dawnU32(descriptor.sampleCount, "sampleCount"),
            )
        )
        if (dawnIsNull(texture.handle)) {
            throw WGPUError.outOfMemory("failed to create the GPUTexture")
        }
        return DawnTextureObject(
            texture = texture, format = descriptor.format,
            width = descriptor.size.width, height = descriptor.size.height,
        )
    }

    override fun writeTexture(
        texture: WGPUBackend.Texture, data: ByteArray, dataOffset: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
        mipLevel: Long, bytesPerRow: Long, rowsPerImage: Long,
    ) {
        val destination = GPUTexelCopyTextureInfo(
            texture = dawnTexture(texture).texture,
            mipLevel = dawnU32(mipLevel, "mipLevel"),
            origin = DawnEnum.origin(origin, "origin"),
            aspect = TextureAspect.All,
        )
        // The upload starts at `dataOffset`, so only the bytes from there on are staged and the layout
        // offset is 0 — the sub-range of a large array is copied once, not the whole array.
        val layout = GPUTexelCopyBufferLayout(
            offset = 0,
            bytesPerRow = dawnU32(bytesPerRow, "bytesPerRow"),
            rowsPerImage = dawnU32(rowsPerImage, "rowsPerImage"),
        )
        val dawnSize = DawnEnum.extent(size, "size")
        if (dataOffset < 0 || dataOffset > data.size) {
            throw WGPUError.validation("offset value $dataOffset is outside the data (${data.size}B)")
        }
        val start = dataOffset.toInt()
        queue.writeTexture(destination, upload.wrap(data, start, data.size - start), dawnSize, layout)
    }

    override fun makeTextureView(
        texture: WGPUBackend.Texture, descriptor: WGPUTextureViewDescriptor, format: WGPUTextureFormat,
    ): WGPUBackend.TextureView {
        val view = dawnTexture(texture).texture.createView(
            GPUTextureViewDescriptor(
                label = descriptor.label,
                format = descriptor.format?.let { DawnEnum.textureFormat(it) } ?: TextureFormat.Undefined,
                dimension = DawnEnum.viewDimension(descriptor.dimension),
                baseMipLevel = dawnU32(descriptor.baseMipLevel, "baseMipLevel"),
                mipLevelCount = descriptor.mipLevelCount?.let { dawnU32(it, "mipLevelCount") }
                    ?: Constants.MIP_LEVEL_COUNT_UNDEFINED,
                baseArrayLayer = dawnU32(descriptor.baseArrayLayer, "baseArrayLayer"),
                arrayLayerCount = descriptor.arrayLayerCount?.let { dawnU32(it, "arrayLayerCount") }
                    ?: Constants.ARRAY_LAYER_COUNT_UNDEFINED,
                aspect = DawnEnum.aspect(descriptor.aspect),
            )
        )
        if (dawnIsNull(view.handle)) {
            throw WGPUError.backend("failed to create the GPUTextureView")
        }
        return DawnTextureViewObject(view)
    }

    override fun makeSampler(descriptor: WGPUSamplerDescriptor): WGPUBackend.Sampler {
        val sampler = device.createSampler(
            GPUSamplerDescriptor(
                label = descriptor.label,
                addressModeU = DawnEnum.addressMode(descriptor.addressModeU),
                addressModeV = DawnEnum.addressMode(descriptor.addressModeV),
                addressModeW = DawnEnum.addressMode(descriptor.addressModeW),
                magFilter = DawnEnum.filter(descriptor.magFilter),
                minFilter = DawnEnum.filter(descriptor.minFilter),
                mipmapFilter = DawnEnum.mipmapFilter(descriptor.mipmapFilter),
                lodMinClamp = descriptor.lodMinClamp.toFloat(),
                lodMaxClamp = descriptor.lodMaxClamp.toFloat(),
                compare = descriptor.compare?.let { DawnEnum.compare(it) } ?: CompareFunction.Undefined,
                maxAnisotropy = dawnU16(descriptor.maxAnisotropy, "maxAnisotropy"),
            )
        )
        if (dawnIsNull(sampler.handle)) {
            throw WGPUError.backend("failed to create the GPUSampler")
        }
        return DawnSamplerObject(sampler)
    }

    // --- Shaders and layouts -----------------------------------------------------------------

    override fun makeShaderModule(
        descriptor: WGPUShaderModuleDescriptor, fieldPath: (String) -> String?,
    ): WGPUShaderModuleCreation {
        if (descriptor.language != WGPUShaderLanguage.Wgsl) {
            // msl is the Metal runtime's escape hatch — it is an optional feature, so it is cleanly rejected
            // (`docs/COMMAND-STREAM.md` §4-1, conformance `msl-optional`).
            throw WGPUError.unsupported(
                "the Dawn runtime does not support language \"${descriptor.language.rawValue}\" (wgsl only)",
                fieldPath("language"),
            )
        }
        val module = device.createShaderModule(
            GPUShaderModuleDescriptor(
                label = descriptor.label,
                shaderSourceWGSL = GPUShaderSourceWGSL(descriptor.code),
            )
        )
        if (dawnIsNull(module.handle)) {
            throw WGPUError.backend("failed to create the GPUShaderModule")
        }
        // Compilation diagnostics come out through the uncaptured sink (drainImmediateDiagnostics) and
        // getCompilationInfo.
        return WGPUShaderModuleCreation(module = DawnShaderModuleObject(module), failure = null)
    }

    override fun compilationMessages(module: WGPUBackend.ShaderModule): List<WGPUCompilationMessage> {
        val box = DawnBox<List<WGPUCompilationMessage>>()
        dawnShaderModule(module).module.getCompilationInfo(
            completions,
            object : GPURequestCallback<GPUCompilationInfo> {
                override fun onResult(result: GPUCompilationInfo) {
                    box.value = result.messages.map { message ->
                        WGPUCompilationMessage(
                            message = message.message,
                            type = when (message.type) {
                                CompilationMessageType.Warning -> "warning"
                                CompilationMessageType.Info -> "info"
                                else -> "error"
                            },
                            // u64 on the Dawn side — a value past `Long` reads as negative; clamp it.
                            lineNum = clampedU64(message.lineNum),
                            linePos = clampedU64(message.linePos),
                            offset = clampedU64(message.offset),
                            length = clampedU64(message.length),
                        )
                    }
                    box.done = true
                }

                override fun onError(exception: Exception) {
                    box.done = true
                }
            },
        )
        try {
            DawnBootstrap.pump(instance, completions, "getCompilationInfo") { box.done }
        } catch (_: DawnBootstrapError) {
            // No answer in time reads as "no messages" — the creation error itself already went out.
        }
        return box.value ?: emptyList()
    }

    override fun makeBindGroupLayout(entries: List<WGPUBindGroupLayoutEntry>): WGPUBackend.BindGroupLayout {
        val dawnEntries = Array(entries.size) { index ->
            val entry = entries[index]
            val binding = dawnU32(entry.binding, "entries.binding")
            val visibility = dawnFlags(entry.visibility.rawValue, "entries.visibility")
            // The three kinds left out keep the bindings' default, `BindingNotUsed` — the zero value
            // the C struct starts from on iOS.
            when (val kind = entry.layout) {
                is WGPUBindingLayout.Buffer -> GPUBindGroupLayoutEntry(
                    binding = binding, visibility = visibility,
                    buffer = GPUBufferBindingLayout(
                        type = DawnEnum.bufferBindingType(kind.layout.type),
                        hasDynamicOffset = kind.layout.hasDynamicOffset,
                        minBindingSize = dawnU64(kind.layout.minBindingSize, "entries.buffer.minBindingSize"),
                    ),
                )
                is WGPUBindingLayout.Sampler -> GPUBindGroupLayoutEntry(
                    binding = binding, visibility = visibility,
                    sampler = GPUSamplerBindingLayout(type = DawnEnum.samplerBindingType(kind.layout.type)),
                )
                is WGPUBindingLayout.Texture -> GPUBindGroupLayoutEntry(
                    binding = binding, visibility = visibility,
                    texture = GPUTextureBindingLayout(
                        sampleType = DawnEnum.sampleType(kind.layout.sampleType),
                        viewDimension = DawnEnum.viewDimension(kind.layout.viewDimension),
                        multisampled = kind.layout.multisampled,
                    ),
                )
                is WGPUBindingLayout.StorageTexture -> GPUBindGroupLayoutEntry(
                    binding = binding, visibility = visibility,
                    storageTexture = GPUStorageTextureBindingLayout(
                        access = DawnEnum.storageAccess(kind.layout.access),
                        format = DawnEnum.textureFormat(kind.layout.format),
                        viewDimension = DawnEnum.viewDimension(kind.layout.viewDimension),
                    ),
                )
            }
        }
        val layout = device.createBindGroupLayout(GPUBindGroupLayoutDescriptor(entries = dawnEntries))
        if (dawnIsNull(layout.handle)) {
            throw WGPUError.backend("failed to create the GPUBindGroupLayout")
        }
        return DawnBindGroupLayoutObject(layout)
    }

    override fun makePipelineLayout(groups: List<WGPUBackend.BindGroupLayout>): WGPUBackend.PipelineLayout {
        val layouts = Array(groups.size) { dawnBindGroupLayout(groups[it]).layout }
        val layout = device.createPipelineLayout(GPUPipelineLayoutDescriptor(bindGroupLayouts = layouts))
        if (dawnIsNull(layout.handle)) {
            throw WGPUError.backend("failed to create the GPUPipelineLayout")
        }
        return DawnPipelineLayoutObject(layout)
    }

    override fun makeBindGroup(
        layout: WGPUBackend.BindGroupLayout, entries: List<WGPUResolvedBindGroupEntry>,
    ): WGPUBackend.BindGroup {
        val dawnEntries = Array(entries.size) { index ->
            val entry = entries[index]
            val binding = dawnU32(entry.binding, "entries.binding")
            when (val resource = entry.resource) {
                is WGPUResolvedBindGroupEntry.Resource.Buffer -> GPUBindGroupEntry(
                    binding = binding,
                    buffer = dawnBuffer(resource.buffer).buffer,
                    offset = dawnU64(resource.offset, "entries.offset"),
                    size = dawnU64(resource.boundSize, "entries.size"),
                )
                is WGPUResolvedBindGroupEntry.Resource.Sampler -> GPUBindGroupEntry(
                    binding = binding, sampler = dawnSampler(resource.sampler).sampler,
                )
                is WGPUResolvedBindGroupEntry.Resource.TextureView -> GPUBindGroupEntry(
                    binding = binding, textureView = dawnTextureView(resource.view).view,
                )
            }
        }
        val group = device.createBindGroup(
            GPUBindGroupDescriptor(layout = dawnBindGroupLayout(layout).layout, entries = dawnEntries)
        )
        if (dawnIsNull(group.handle)) {
            throw WGPUError.backend("failed to create the GPUBindGroup")
        }
        return DawnBindGroupObject(group)
    }

    override fun makeQuerySet(descriptor: WGPUQuerySetDescriptor): WGPUBackend.QuerySet {
        val querySet = device.createQuerySet(
            GPUQuerySetDescriptor(
                label = descriptor.label,
                type = DawnEnum.queryType(descriptor.type),
                count = dawnU32(descriptor.count, "count"),
            )
        )
        if (dawnIsNull(querySet.handle)) {
            throw WGPUError.backend("failed to create the GPUQuerySet")
        }
        return DawnQuerySetObject(querySet, descriptor.type, descriptor.count)
    }

    // --- Pipelines ---------------------------------------------------------------------------

    private fun resolveLayout(layout: WGPUResolvedPipelineLayout): GPUPipelineLayout? =
        when (layout) {
            WGPUResolvedPipelineLayout.Auto -> null   // Dawn's auto layout — the same meaning as the spec's
            is WGPUResolvedPipelineLayout.Explicit -> dawnPipelineLayout(layout.layout).layout
        }

    private fun constantEntries(constants: Map<String, Double>): Array<GPUConstantEntry> =
        constants.map { (key, value) -> GPUConstantEntry(key = key, value = value) }.toTypedArray()

    override fun makeRenderPipeline(
        descriptor: WGPURenderPipelineDescriptor,
        vertexModule: WGPUBackend.ShaderModule, fragmentModule: WGPUBackend.ShaderModule?,
        layout: WGPUResolvedPipelineLayout, fieldPath: (String) -> String?,
    ): WGPURenderPipelineCreation {
        val dawnLayout = resolveLayout(layout)

        // vertex — an omitted entry point is left to Dawn's native default rule (the sole entry point).
        val vertexBuffers = Array(descriptor.vertex.buffers.size) { index ->
            val bufferLayout = descriptor.vertex.buffers[index]
            val stepMode = DawnEnum.stepMode(bufferLayout.stepMode)
            val arrayStride = dawnU64(
                bufferLayout.arrayStride, fieldPath("vertex.buffers.arrayStride") ?: "arrayStride"
            )
            val attributes = Array(bufferLayout.attributes.size) { attributeIndex ->
                val attribute = bufferLayout.attributes[attributeIndex]
                GPUVertexAttribute(
                    format = DawnEnum.vertexFormat(attribute.format),
                    offset = dawnU64(
                        attribute.offset, fieldPath("vertex.buffers.attributes.offset") ?: "offset"
                    ),
                    shaderLocation = dawnU32(
                        attribute.shaderLocation,
                        fieldPath("vertex.buffers.attributes.shaderLocation") ?: "shaderLocation",
                    ),
                )
            }
            GPUVertexBufferLayout(arrayStride = arrayStride, stepMode = stepMode, attributes = attributes)
        }
        val vertex = GPUVertexState(
            module = dawnShaderModule(vertexModule).module,
            entryPoint = descriptor.vertex.entryPoint,
            constants = constantEntries(descriptor.vertex.constants),
            buffers = vertexBuffers,
        )

        // primitive
        val primitive = GPUPrimitiveState(
            topology = DawnEnum.topology(descriptor.primitive.topology),
            stripIndexFormat = descriptor.primitive.stripIndexFormat?.let { DawnEnum.indexFormat(it) }
                ?: IndexFormat.Undefined,
            frontFace = DawnEnum.frontFace(descriptor.primitive.frontFace),
            cullMode = DawnEnum.cullMode(descriptor.primitive.cullMode),
        )

        // depthStencil
        val depthStencil = descriptor.depthStencil?.let { state ->
            GPUDepthStencilState(
                format = DawnEnum.textureFormat(state.format),
                depthWriteEnabled = if (state.depthWriteEnabled) OptionalBool.True else OptionalBool.False,
                depthCompare = DawnEnum.compare(state.depthCompare),
                stencilFront = stencilFace(state.stencilFront),
                stencilBack = stencilFace(state.stencilBack),
                stencilReadMask = dawnU32Truncating(state.stencilReadMask),
                stencilWriteMask = dawnU32Truncating(state.stencilWriteMask),
                depthBias = dawnI32(state.depthBias, fieldPath("depthStencil.depthBias") ?: "depthBias"),
                depthBiasSlopeScale = state.depthBiasSlopeScale.toFloat(),
                depthBiasClamp = state.depthBiasClamp.toFloat(),
            )
        }

        // multisample
        val multisample = GPUMultisampleState(
            count = dawnU32(descriptor.multisample.count, fieldPath("multisample.count") ?: "count"),
            mask = dawnU32Truncating(descriptor.multisample.mask),
            alphaToCoverageEnabled = descriptor.multisample.alphaToCoverageEnabled,
        )

        // fragment
        val fragmentState = descriptor.fragment
        val fragment = if (fragmentState != null && fragmentModule != null) {
            val targets = Array(fragmentState.targets.size) { index ->
                val target = fragmentState.targets[index]
                GPUColorTargetState(
                    format = DawnEnum.textureFormat(target.format),
                    writeMask = dawnFlags(target.writeMask.rawValue, "fragment.targets.writeMask"),
                    blend = target.blend?.let { blend ->
                        GPUBlendState(color = blendComponent(blend.color), alpha = blendComponent(blend.alpha))
                    },
                )
            }
            GPUFragmentState(
                module = dawnShaderModule(fragmentModule).module,
                entryPoint = fragmentState.entryPoint,
                constants = constantEntries(fragmentState.constants),
                targets = targets,
            )
        } else {
            null
        }

        val pipeline = device.createRenderPipeline(
            GPURenderPipelineDescriptor(
                label = descriptor.label,
                layout = dawnLayout,
                vertex = vertex,
                primitive = primitive,
                depthStencil = depthStencil,
                multisample = multisample,
                fragment = fragment,
            )
        )
        if (dawnIsNull(pipeline.handle)) {
            throw WGPUError.backend("failed to create the GPURenderPipeline")
        }
        // No pre-draw check metadata is given — Dawn validates natively, and the errors ride on this
        // batch's result through the uncaptured sink.
        return WGPURenderPipelineCreation(
            pipeline = DawnRenderPipelineObject(pipeline),
            info = WGPURenderPipelineInfo(),
        )
    }

    private fun stencilFace(face: WGPUStencilFaceState): GPUStencilFaceState =
        GPUStencilFaceState(
            compare = DawnEnum.compare(face.compare),
            failOp = DawnEnum.stencilOperation(face.failOp),
            depthFailOp = DawnEnum.stencilOperation(face.depthFailOp),
            passOp = DawnEnum.stencilOperation(face.passOp),
        )

    private fun blendComponent(component: WGPUBlendComponent): GPUBlendComponent =
        GPUBlendComponent(
            operation = DawnEnum.blendOperation(component.operation),
            srcFactor = DawnEnum.blendFactor(component.srcFactor),
            dstFactor = DawnEnum.blendFactor(component.dstFactor),
        )

    override fun makeComputePipeline(
        descriptor: WGPUComputePipelineDescriptor,
        module: WGPUBackend.ShaderModule,
        layout: WGPUResolvedPipelineLayout, fieldPath: (String) -> String?,
    ): WGPUComputePipelineCreation {
        val pipeline = device.createComputePipeline(
            GPUComputePipelineDescriptor(
                label = descriptor.label,
                layout = resolveLayout(layout),
                compute = GPUComputeState(
                    module = dawnShaderModule(module).module,
                    entryPoint = descriptor.entryPoint,
                    constants = constantEntries(descriptor.constants),
                ),
            )
        )
        if (dawnIsNull(pipeline.handle)) {
            throw WGPUError.backend("failed to create the GPUComputePipeline")
        }
        return WGPUComputePipelineCreation(
            pipeline = DawnComputePipelineObject(pipeline),
            info = WGPUComputePipelineInfo(),
        )
    }

    override fun bindGroupLayout(pipeline: WGPUResolvedPipeline, index: Long): WGPUBindGroupLayoutCreation? {
        val dawnIndex = dawnU32(index, "index")
        val layout = when (pipeline) {
            is WGPUResolvedPipeline.Render ->
                dawnRenderPipeline(pipeline.pipeline).pipeline.getBindGroupLayout(dawnIndex)
            is WGPUResolvedPipeline.Compute ->
                dawnComputePipeline(pipeline.pipeline).pipeline.getBindGroupLayout(dawnIndex)
        }
        if (dawnIsNull(layout.handle)) return null
        // The entries are unknown (Dawn has no API to ask a derived layout for its composition) —
        // matching bind group entries is left to Dawn's native validation.
        return WGPUBindGroupLayoutCreation(layout = DawnBindGroupLayoutObject(layout), entries = null)
    }

    // --- Render bundles (native) -------------------------------------------------------------

    override fun makeRenderBundle(
        descriptor: WGPURenderBundleDescriptor, commands: List<WGPUCommand>, resolver: WGPUBundleResolver,
    ): WGPUBackend.RenderBundle {
        val formats = IntArray(descriptor.colorFormats.size) { index ->
            // null is an empty slot
            descriptor.colorFormats[index]?.let { DawnEnum.textureFormat(it) } ?: TextureFormat.Undefined
        }
        val encoder = device.createRenderBundleEncoder(
            GPURenderBundleEncoderDescriptor(
                label = descriptor.label,
                colorFormats = formats,
                depthStencilFormat = descriptor.depthStencilFormat?.let { DawnEnum.textureFormat(it) }
                    ?: TextureFormat.Undefined,
                sampleCount = dawnU32(descriptor.sampleCount, "sampleCount"),
                depthReadOnly = descriptor.depthReadOnly,
                stencilReadOnly = descriptor.stencilReadOnly,
            )
        )
        if (dawnIsNull(encoder.handle)) {
            throw WGPUError.backend("failed to create the GPURenderBundleEncoder")
        }
        try {
            // Bakes commands the engine has finished decoding and op-validating into a **real Dawn bundle** —
            // unlike the Metal backend's record/replay, this is the spec's render bundle itself.
            for (bundleCommand in commands) {
                when (bundleCommand) {
                    is WGPUCommand.SetPipeline -> {
                        val c = bundleCommand.command
                        val pipeline = resolver.renderPipeline(c.pipeline, c.fieldPath("pipeline"))
                        encoder.setPipeline(dawnRenderPipeline(pipeline).pipeline)
                    }
                    is WGPUCommand.SetBindGroup -> {
                        val c = bundleCommand.command
                        val group = resolver.bindGroup(c.bindGroup, c.fieldPath("bindGroup"))
                        val offsets = IntArray(c.dynamicOffsets.size) {
                            dawnU32(c.dynamicOffsets[it], c.fieldPath("dynamicOffsets"))
                        }
                        val groupIndex = dawnU32(c.index, c.fieldPath("index"))
                        encoder.setBindGroup(groupIndex, dawnBindGroup(group).group, offsets)
                    }
                    is WGPUCommand.SetVertexBuffer -> {
                        val c = bundleCommand.command
                        val buffer = resolver.buffer(c.buffer, c.fieldPath("buffer"))
                        encoder.setVertexBuffer(
                            dawnU32(c.slot, c.fieldPath("slot")), dawnBuffer(buffer).buffer,
                            dawnU64(c.offset, c.fieldPath("offset")), Constants.WHOLE_SIZE,
                        )
                    }
                    is WGPUCommand.SetIndexBuffer -> {
                        val c = bundleCommand.command
                        val buffer = resolver.buffer(c.buffer, c.fieldPath("buffer"))
                        encoder.setIndexBuffer(
                            dawnBuffer(buffer).buffer, DawnEnum.indexFormat(c.format),
                            dawnU64(c.offset, c.fieldPath("offset")), Constants.WHOLE_SIZE,
                        )
                    }
                    is WGPUCommand.Draw -> {
                        val c = bundleCommand.command
                        encoder.draw(
                            dawnU32(c.vertexCount, c.fieldPath("vertexCount")),
                            dawnU32(c.instanceCount, c.fieldPath("instanceCount")),
                            dawnU32(c.firstVertex, c.fieldPath("firstVertex")),
                            dawnU32(c.firstInstance, c.fieldPath("firstInstance")),
                        )
                    }
                    is WGPUCommand.DrawIndexed -> {
                        val c = bundleCommand.command
                        encoder.drawIndexed(
                            dawnU32(c.indexCount, c.fieldPath("indexCount")),
                            dawnU32(c.instanceCount, c.fieldPath("instanceCount")),
                            dawnU32(c.firstIndex, c.fieldPath("firstIndex")),
                            dawnI32(c.baseVertex, c.fieldPath("baseVertex")),
                            dawnU32(c.firstInstance, c.fieldPath("firstInstance")),
                        )
                    }
                    is WGPUCommand.DrawIndirect -> {
                        val c = bundleCommand.command
                        ensureIndirectSupported()
                        val buffer = resolver.buffer(c.indirectBuffer, c.fieldPath("indirectBuffer"))
                        encoder.drawIndirect(
                            dawnBuffer(buffer).buffer, dawnU64(c.indirectOffset, c.fieldPath("indirectOffset")),
                        )
                    }
                    is WGPUCommand.DrawIndexedIndirect -> {
                        val c = bundleCommand.command
                        ensureIndirectSupported()
                        val buffer = resolver.buffer(c.indirectBuffer, c.fieldPath("indirectBuffer"))
                        encoder.drawIndexedIndirect(
                            dawnBuffer(buffer).buffer, dawnU64(c.indirectOffset, c.fieldPath("indirectOffset")),
                        )
                    }
                    is WGPUCommand.PushDebugGroup -> encoder.pushDebugGroup(bundleCommand.command.groupLabel)
                    WGPUCommand.PopDebugGroup -> encoder.popDebugGroup()
                    is WGPUCommand.InsertDebugMarker -> encoder.insertDebugMarker(bundleCommand.command.markerLabel)
                    else ->
                        // The engine's allowedOps validation filters this first, so it is unreachable.
                        throw WGPUError.validation(
                            "command '${bundleCommand.opName}' cannot be used in a render bundle"
                        )
                }
            }

            val bundle = encoder.finish()
            if (dawnIsNull(bundle.handle)) {
                throw WGPUError.backend("failed to create the GPURenderBundle")
            }
            return DawnRenderBundleObject(bundle)
        } finally {
            encoder.close()
        }
    }

    override fun executeBundles(bundles: List<WGPUBackend.RenderBundle>) {
        val renderPass = renderPass ?: return
        renderPass.executeBundles(Array(bundles.size) { dawnRenderBundle(bundles[it]).bundle })
    }

    // --- Surfaces ----------------------------------------------------------------------------

    override fun makeSurface(identifier: String, platformSurface: Any, width: Long, height: Long): WGPUSurfaceCreation {
        val androidSurface = platformSurface as? Surface ?: throw WGPUError.backend(
            "canvas '$identifier': the platform surface must be an android.view.Surface " +
                "(got ${platformSurface.javaClass.name})"
        )
        val canvas = DawnWindowCanvas(
            identifier = identifier, platformSurface = androidSurface, width = width, height = height,
            instance = instance, adapter = adapter, fallbackFormat = preferredCanvasFormat,
            onReleased = ::settleReleasedSurface,
        )
        if (!preferredCanvasFormatMeasured) {
            canvas.preferredFormat?.let { measured ->
                preferredCanvasFormat = measured
                preferredCanvasFormatMeasured = true
            }
        }
        return WGPUSurfaceCreation(surface = canvas, pacesFrames = true)
    }

    /**
     * Makes Dawn **actually let go of a window** before `Surface.release()` returns.
     *
     * Closing a `GPUSurface` does not destroy its `VkSwapchainKHR` and `VkSurfaceKHR`: Dawn queues them
     * for deletion at the serial of the *next* submission (`FencedDeleter::DeleteWhenUnused`) and skips
     * ticking altogether while nothing is scheduled (`DeviceBase::Tick`). Left alone they live until
     * some later frame happens to complete — and an app on its way to the background has no later
     * frame. Until then the window still counts as connected: a new surface on the **same** window is
     * refused with `VK_ERROR_NATIVE_WINDOW_IN_USE_KHR`, which Dawn escalates to **device loss**
     * (reproduced on the emulator while porting: one release, an immediate re-attach, and every call
     * after it failed — `DawnBackendSmokeTest` now holds that re-attach in place).
     *
     * So the deletion is given a submission to ride on and waited for. An empty command buffer takes
     * the pending serial; `onSubmittedWorkDone` fires once that serial has completed, and Dawn runs its
     * deleters before its callbacks (`ExecutionQueueBase::UpdateCompletedSerialToInternal`), so when the
     * flag is up the window is free. The wait is for GPU work already in flight — normally well under a
     * frame — and is capped so a stuck GPU cannot hold the main thread; past the cap the deletion is
     * simply left to a later tick, as it would have been.
     *
     * The callback here only raises a flag (it runs in a JNI callback frame). Whatever other
     * completions the pumping turns up are queued, not delivered — nothing re-enters the engine from
     * inside a release.
     */
    private fun settleReleasedSurface() {
        if (closed) return
        val encoder = device.createCommandEncoder()
        if (dawnIsNull(encoder.handle)) return
        val commandBuffer = encoder.finish()
        if (!dawnIsNull(commandBuffer.handle)) {
            queue.submit(arrayOf(commandBuffer))
            commandBuffer.close()
        }
        encoder.close()

        val settled = AtomicBoolean(false)
        queue.onSubmittedWorkDone(
            dawnDirectExecutor,
            object : GPURequestCallback<Unit> {
                override fun onResult(result: Unit) = settled.set(true)

                override fun onError(exception: Exception) = settled.set(true)
            },
        )
        val deadline = System.nanoTime() + surfaceSettleTimeoutNanos
        while (!settled.get()) {
            instance.processEvents()
            if (settled.get()) break
            if (System.nanoTime() >= deadline) {
                WGPULog.canvas.warning(
                    "Dawn did not finish the frames in flight within ${surfaceSettleTimeoutNanos / 1_000_000}ms of a " +
                        "surface release — its native window stays connected until a later tick"
                )
                break
            }
            try {
                Thread.sleep(0, 500_000)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                break
            }
        }
    }

    override fun makeOffscreenSurface(identifier: String, width: Long, height: Long): WGPUSurfaceCreation =
        WGPUSurfaceCreation(
            surface = DawnOffscreenCanvas(identifier, width, height),
            pacesFrames = false,
        )

    override fun configureSurface(surface: WGPUBackend.Surface, configuration: WGPUCanvasConfiguration) {
        val canvas = dawnCanvas(surface)
        // A usage the surface does not support (e.g. STORAGE_BINDING on a window surface) would
        // fail the native configure and with it every later acquire — it is dropped so the canvas keeps
        // rendering, and reported as validation.
        var usage = configuration.usage
        var unsupported = WGPUTextureUsage(0)
        val windowCanvas = canvas as? DawnWindowCanvas
        if (windowCanvas != null) {
            val supported = windowCanvas.supportedUsage()
            unsupported = usage.subtracting(supported)
            usage = usage.intersection(supported)
        }
        canvas.configure(device, configuration.format, usage, configuration.alphaMode)
        if (!unsupported.isEmpty) {
            throw WGPUError.validation(
                "canvas '${configuration.canvasId}': usage 0x${unsupported.rawValue.toString(16)} " +
                    "is not supported by this surface and was dropped"
            )
        }
        // **Not implemented — a limit of the bindings, not a design choice.** A surface's colour space
        // and tone mapping are fixed when the `GPUSurface` is created
        // (`GPUSurfaceDescriptor.surfaceColorManagement`), not when it is configured, and `makeSurface`
        // builds the surface before any canvas configuration is known. The way to honour them is to
        // rebuild the `GPUSurface` on the same window right here, with the colour management of this
        // configuration (release the old one first — see `settleReleasedSurface` for what that takes).
        // Until that exists the canvas stays sRGB / standard and says so, in the same way as a dropped
        // usage: configured first, then reported — once per `configureSurface`, never per frame.
        // (An offscreen canvas has no display to manage colour for, so nothing is reported there.)
        if (windowCanvas != null &&
            (configuration.colorSpace != WGPUPredefinedColorSpace.Srgb ||
                configuration.toneMappingMode != WGPUCanvasToneMappingMode.Standard)
        ) {
            throw WGPUError.unsupported(
                "canvas '${configuration.canvasId}': colorSpace \"${configuration.colorSpace.rawValue}\" / " +
                    "toneMapping \"${configuration.toneMappingMode.rawValue}\" is not supported by the Dawn " +
                    "runtime on Android — the canvas stays srgb / standard"
            )
        }
    }

    override fun resizeSurface(surface: WGPUBackend.Surface, width: Long, height: Long) {
        // A negative size is the seed of a wrapped value in every later conversion — filtered at the door.
        if (width < 0 || height < 0) return
        dawnCanvas(surface).updateSize(width, height, device)
    }

    override fun surfaceReport(surface: WGPUBackend.Surface): WGPUSurfaceReport {
        val canvas = dawnCanvas(surface)
        return WGPUSurfaceReport(width = canvas.width, height = canvas.height, format = canvas.format)
    }

    override fun acquireFrameTexture(surface: WGPUBackend.Surface): WGPUAcquiredSurfaceTexture? {
        val canvas = dawnCanvas(surface)
        val texture = canvas.acquireTexture(device) ?: return null
        presentTargets[canvas.identifier] = canvas
        return WGPUAcquiredSurfaceTexture(
            texture = texture,
            format = texture.format,
            width = texture.width,
            height = texture.height,
        )
    }

    override fun readPixels(surface: WGPUBackend.Surface, identifier: String): WGPUPixelReadback {
        // Reading pixels is the offscreen channel — a screen surface texture disappears with the present.
        val canvas = surface as? DawnOffscreenCanvas
        val texture = canvas?.texture?.texture
        if (canvas == null || texture == null) {
            throw WGPUError.validation("canvas '$identifier' is not an offscreen surface, or is not configured yet")
        }
        val dimensions = dawnTextureDimensions(canvas.width, canvas.height, "canvas '$identifier'")
        val width = dimensions.width.toLong()
        val height = dimensions.height.toLong()
        val bytesPerPixel = canvas.format.bytesPerPixel
        val bytesPerRow = maxOf(256L, (width * bytesPerPixel + 255) / 256 * 256)
        val total = bytesPerRow * height
        if (total > Int.MAX_VALUE) {
            throw WGPUError.validation("canvas '$identifier' is too large to read back (${total}B)")
        }

        val staging = device.createBuffer(
            GPUBufferDescriptor(usage = BufferUsage.CopyDst or BufferUsage.MapRead, size = total)
        )
        val encoder = device.createCommandEncoder()
        if (dawnIsNull(staging.handle) || dawnIsNull(encoder.handle)) {
            if (!dawnIsNull(staging.handle)) staging.close()
            if (!dawnIsNull(encoder.handle)) encoder.close()
            throw WGPUError.outOfMemory("failed to create the pixel readback staging buffer")
        }
        try {
            encoder.copyTextureToBuffer(
                GPUTexelCopyTextureInfo(
                    texture = texture, mipLevel = 0, origin = GPUOrigin3D(x = 0, y = 0, z = 0),
                    aspect = TextureAspect.All,
                ),
                GPUTexelCopyBufferInfo(
                    buffer = staging,
                    layout = GPUTexelCopyBufferLayout(
                        offset = 0, bytesPerRow = bytesPerRow.toInt(), rowsPerImage = dimensions.height,
                    ),
                ),
                GPUExtent3D(width = dimensions.width, height = dimensions.height, depthOrArrayLayers = 1),
            )
            val commandBuffer = encoder.finish()
            if (!dawnIsNull(commandBuffer.handle)) {
                queue.submit(arrayOf(commandBuffer))
                commandBuffer.close()
            }
        } finally {
            encoder.close()
        }

        // A synchronous map — the contract is "read after GPU completion" (mapAsync waits for completion).
        val box = DawnBox<Unit>()
        var abandoned = false
        staging.mapAsync(
            MapMode.Read, 0, total, completions,
            object : GPURequestCallback<Unit> {
                override fun onResult(result: Unit) {
                    box.value = Unit
                    box.done = true
                    if (abandoned) staging.close()
                }

                override fun onError(exception: Exception) {
                    box.message = dawnFailureMessage(exception)
                    box.done = true
                    if (abandoned) staging.close()
                }
            },
        )
        try {
            DawnBootstrap.pump(instance, completions, "readCanvasPixels mapping") { box.done }
        } catch (timeout: DawnBootstrapError) {
            // The map is still pending: the staging buffer is handed to its callback to close.
            abandoned = true
            throw WGPUError.backend("pixel mapping failed — ${timeout.message}")
        }
        try {
            val mapped = (if (box.value != null) mappedRange(staging, 0, total, writable = false) else null)
                ?: throw WGPUError.backend("pixel mapping failed — ${box.message}")
            val data = ByteArray(total.toInt())
            mapped.get(data)
            staging.unmap()
            return WGPUPixelReadback(
                data = data, format = canvas.format, width = width, height = height, bytesPerRow = bytesPerRow,
            )
        } finally {
            staging.close()
        }
    }

    // --- Passes ------------------------------------------------------------------------------

    private fun timestampWrites(writes: WGPUResolvedTimestampWrites): GPUPassTimestampWrites =
        GPUPassTimestampWrites(
            querySet = dawnQuerySet(writes.querySet).querySet,
            // An omitted slot is QUERY_SET_INDEX_UNDEFINED.
            beginningOfPassWriteIndex = writes.beginningOfPassWriteIndex
                ?.let { dawnU32(it, "beginningOfPassWriteIndex") } ?: Constants.QUERY_SET_INDEX_UNDEFINED,
            endOfPassWriteIndex = writes.endOfPassWriteIndex
                ?.let { dawnU32(it, "endOfPassWriteIndex") } ?: Constants.QUERY_SET_INDEX_UNDEFINED,
        )

    override fun beginRenderPass(pass: WGPUResolvedRenderPass) {
        val colorAttachments = Array(pass.colorAttachments.size) { index ->
            val attachment = pass.colorAttachments[index]
            GPURenderPassColorAttachment(
                view = dawnTextureView(attachment.view).view,
                depthSlice = Constants.DEPTH_SLICE_UNDEFINED,
                resolveTarget = attachment.resolveTarget?.let { dawnTextureView(it).view },
                loadOp = DawnEnum.loadOp(attachment.loadOp),
                storeOp = DawnEnum.storeOp(attachment.storeOp),
                clearValue = DawnEnum.color(attachment.clearValue),
            )
        }

        val depthStencilAttachment = pass.depthStencil?.let { depthStencil ->
            GPURenderPassDepthStencilAttachment(
                view = dawnTextureView(depthStencil.view).view,
                // A read-only aspect arrives with null ops, which go down as Undefined (see `DawnEnum.loadOp`).
                depthLoadOp = DawnEnum.loadOp(depthStencil.depthLoadOp),
                depthStoreOp = DawnEnum.storeOp(depthStencil.depthStoreOp),
                depthClearValue = depthStencil.depthClearValue.toFloat(),
                depthReadOnly = depthStencil.depthReadOnly,
                stencilLoadOp = DawnEnum.loadOp(depthStencil.stencilLoadOp),
                stencilStoreOp = DawnEnum.storeOp(depthStencil.stencilStoreOp),
                stencilClearValue = dawnU32Truncating(depthStencil.stencilClearValue),
                stencilReadOnly = depthStencil.stencilReadOnly,
            )
        }

        val dawnDescriptor = GPURenderPassDescriptor(
            label = pass.label,
            colorAttachments = colorAttachments,
            depthStencilAttachment = depthStencilAttachment,
            occlusionQuerySet = pass.occlusionQuerySet?.let { dawnQuerySet(it).querySet },
            timestampWrites = pass.timestampWrites?.let { timestampWrites(it) },
        )

        val encoder = ensureEncoder().beginRenderPass(dawnDescriptor)
        if (dawnIsNull(encoder.handle)) {
            throw WGPUError.backend("failed to begin the render pass")
        }
        renderPass = encoder
    }

    override fun beginComputePass(pass: WGPUResolvedComputePass) {
        val dawnDescriptor = GPUComputePassDescriptor(
            label = pass.label,
            timestampWrites = pass.timestampWrites?.let { timestampWrites(it) },
        )
        val encoder = ensureEncoder().beginComputePass(dawnDescriptor)
        if (dawnIsNull(encoder.handle)) {
            throw WGPUError.backend("failed to begin the compute pass")
        }
        computePass = encoder
    }

    override fun setRenderPipeline(pipeline: WGPUBackend.RenderPipeline) {
        val renderPass = renderPass ?: return
        renderPass.setPipeline(dawnRenderPipeline(pipeline).pipeline)
    }

    override fun setComputePipeline(pipeline: WGPUBackend.ComputePipeline) {
        val computePass = computePass ?: return
        computePass.setPipeline(dawnComputePipeline(pipeline).pipeline)
    }

    override fun applyBindGroup(group: WGPUBackend.BindGroup, index: Long, dynamicOffsets: List<Long>) {
        val offsets = IntArray(dynamicOffsets.size) { dawnU32(dynamicOffsets[it], "dynamicOffsets") }
        val groupIndex = dawnU32(index, "index")
        val renderPass = renderPass
        val computePass = computePass
        if (renderPass != null) {
            renderPass.setBindGroup(groupIndex, dawnBindGroup(group).group, offsets)
        } else if (computePass != null) {
            computePass.setBindGroup(groupIndex, dawnBindGroup(group).group, offsets)
        }
    }

    override fun applyVertexBuffer(buffer: WGPUBackend.Buffer, offset: Long, slot: Long) {
        val renderPass = renderPass ?: return
        renderPass.setVertexBuffer(
            dawnU32(slot, "slot"), dawnBuffer(buffer).buffer,
            dawnU64(offset, "offset"), Constants.WHOLE_SIZE,
        )
    }

    override fun setViewport(command: WGPUSetViewportCommand) {
        val renderPass = renderPass ?: return
        renderPass.setViewport(
            command.x.toFloat(), command.y.toFloat(),
            command.width.toFloat(), command.height.toFloat(),
            command.minDepth.toFloat(), command.maxDepth.toFloat(),
        )
    }

    override fun setScissorRect(command: WGPUSetScissorRectCommand) {
        val renderPass = renderPass ?: return
        renderPass.setScissorRect(
            dawnU32(command.x, command.fieldPath("x")),
            dawnU32(command.y, command.fieldPath("y")),
            dawnU32(command.width, command.fieldPath("width")),
            dawnU32(command.height, command.fieldPath("height")),
        )
    }

    override fun setBlendConstant(color: WGPUColor) {
        val renderPass = renderPass ?: return
        renderPass.setBlendConstant(DawnEnum.color(color))
    }

    override fun setStencilReference(reference: Long) {
        val renderPass = renderPass ?: return
        // Already reduced to 0 … 2^32 − 1 by Core; values from 2^31 up cross JNI as a negative `Int`.
        renderPass.setStencilReference(dawnU32(reference, "reference"))
    }

    override fun beginOcclusionQuery(index: Long) {
        val renderPass = renderPass ?: return
        renderPass.beginOcclusionQuery(dawnU32(index, "queryIndex"))
    }

    override fun endOcclusionQuery(index: Long) {
        val renderPass = renderPass ?: return
        renderPass.endOcclusionQuery()
    }

    override fun pushDebugGroup(label: String, scope: WGPUDebugScope) {
        when (scope) {
            WGPUDebugScope.Pass -> {
                val renderPass = renderPass
                val computePass = computePass
                if (renderPass != null) {
                    renderPass.pushDebugGroup(label)
                } else if (computePass != null) {
                    computePass.pushDebugGroup(label)
                }
            }
            WGPUDebugScope.Frame -> ensureEncoder().pushDebugGroup(label)
        }
    }

    override fun popDebugGroup(scope: WGPUDebugScope) {
        when (scope) {
            WGPUDebugScope.Pass -> {
                val renderPass = renderPass
                val computePass = computePass
                if (renderPass != null) {
                    renderPass.popDebugGroup()
                } else if (computePass != null) {
                    computePass.popDebugGroup()
                }
            }
            WGPUDebugScope.Frame -> commandEncoder?.popDebugGroup()
        }
    }

    override fun popFrameDebugGroups(count: Int) {
        val commandEncoder = commandEncoder ?: return
        repeat(count) { commandEncoder.popDebugGroup() }
    }

    override fun insertDebugMarker(label: String, scope: WGPUDebugScope) {
        when (scope) {
            WGPUDebugScope.Pass -> {
                val renderPass = renderPass
                val computePass = computePass
                if (renderPass != null) {
                    renderPass.insertDebugMarker(label)
                } else if (computePass != null) {
                    computePass.insertDebugMarker(label)
                }
            }
            WGPUDebugScope.Frame -> ensureEncoder().insertDebugMarker(label)
        }
    }

    // --- Draw / dispatch ---------------------------------------------------------------------

    override fun draw(command: WGPUDrawCommand) {
        val renderPass = renderPass ?: return
        renderPass.draw(
            dawnU32(command.vertexCount, command.fieldPath("vertexCount")),
            dawnU32(command.instanceCount, command.fieldPath("instanceCount")),
            dawnU32(command.firstVertex, command.fieldPath("firstVertex")),
            dawnU32(command.firstInstance, command.fieldPath("firstInstance")),
        )
    }

    override fun drawIndexed(command: WGPUDrawIndexedCommand, index: WGPUResolvedIndexBinding) {
        val renderPass = renderPass ?: return
        // The index binding comes from the engine's shadow state — setting it again on every draw costs
        // nothing, since Dawn only treats it as a state change.
        renderPass.setIndexBuffer(
            dawnBuffer(index.buffer).buffer, DawnEnum.indexFormat(index.format),
            dawnU64(index.offset, "offset"), Constants.WHOLE_SIZE,
        )
        renderPass.drawIndexed(
            dawnU32(command.indexCount, command.fieldPath("indexCount")),
            dawnU32(command.instanceCount, command.fieldPath("instanceCount")),
            dawnU32(command.firstIndex, command.fieldPath("firstIndex")),
            dawnI32(command.baseVertex, command.fieldPath("baseVertex")),
            dawnU32(command.firstInstance, command.fieldPath("firstInstance")),
        )
    }

    override fun drawIndirect(buffer: WGPUBackend.Buffer, offset: Long) {
        val renderPass = renderPass ?: return
        renderPass.drawIndirect(dawnBuffer(buffer).buffer, dawnU64(offset, "indirectOffset"))
    }

    override fun drawIndexedIndirect(buffer: WGPUBackend.Buffer, offset: Long, index: WGPUResolvedIndexBinding) {
        val renderPass = renderPass ?: return
        renderPass.setIndexBuffer(
            dawnBuffer(index.buffer).buffer, DawnEnum.indexFormat(index.format),
            dawnU64(index.offset, "offset"), Constants.WHOLE_SIZE,
        )
        renderPass.drawIndexedIndirect(dawnBuffer(buffer).buffer, dawnU64(offset, "indirectOffset"))
    }

    override fun dispatchWorkgroups(command: WGPUDispatchWorkgroupsCommand) {
        val computePass = computePass ?: return
        computePass.dispatchWorkgroups(
            dawnU32(command.x, command.fieldPath("x")),
            dawnU32(command.y, command.fieldPath("y")),
            dawnU32(command.z, command.fieldPath("z")),
        )
    }

    override fun dispatchWorkgroupsIndirect(buffer: WGPUBackend.Buffer, offset: Long) {
        val computePass = computePass ?: return
        computePass.dispatchWorkgroupsIndirect(dawnBuffer(buffer).buffer, dawnU64(offset, "indirectOffset"))
    }

    // --- Copies ------------------------------------------------------------------------------

    override fun copyBufferToBuffer(
        source: WGPUBackend.Buffer, sourceOffset: Long, destination: WGPUBackend.Buffer, destinationOffset: Long,
        size: Long,
    ) {
        ensureEncoder().copyBufferToBuffer(
            dawnBuffer(source).buffer, dawnU64(sourceOffset, "sourceOffset"),
            dawnBuffer(destination).buffer, dawnU64(destinationOffset, "destinationOffset"),
            dawnU64(size, "size"),
        )
    }

    override fun clearBuffer(buffer: WGPUBackend.Buffer, offset: Long, size: Long) {
        ensureEncoder().clearBuffer(dawnBuffer(buffer).buffer, dawnU64(offset, "offset"), dawnU64(size, "size"))
    }

    override fun copyTextureToBuffer(
        texture: WGPUBackend.Texture, slice: Long, mipLevel: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
        buffer: WGPUBackend.Buffer, offset: Long, bytesPerRow: Long, bytesPerImage: Long,
    ) {
        val source = GPUTexelCopyTextureInfo(
            texture = dawnTexture(texture).texture,
            mipLevel = dawnU32(mipLevel, "mipLevel"),
            origin = DawnEnum.origin(origin, "origin"),
            aspect = TextureAspect.All,
        )
        val destination = GPUTexelCopyBufferInfo(
            buffer = dawnBuffer(buffer).buffer,
            layout = GPUTexelCopyBufferLayout(
                offset = dawnU64(offset, "offset"),
                bytesPerRow = dawnU32(bytesPerRow, "bytesPerRow"),
                rowsPerImage = dawnU32(if (bytesPerRow > 0) bytesPerImage / bytesPerRow else 0, "rowsPerImage"),
            ),
        )
        val dawnSize = DawnEnum.extent(size, "copySize")
        ensureEncoder().copyTextureToBuffer(source, destination, dawnSize)
    }

    override fun copyBufferToTexture(
        buffer: WGPUBackend.Buffer, offset: Long, bytesPerRow: Long, bytesPerImage: Long,
        texture: WGPUBackend.Texture, slice: Long, mipLevel: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
    ) {
        val source = GPUTexelCopyBufferInfo(
            buffer = dawnBuffer(buffer).buffer,
            layout = GPUTexelCopyBufferLayout(
                offset = dawnU64(offset, "offset"),
                bytesPerRow = dawnU32(bytesPerRow, "bytesPerRow"),
                rowsPerImage = dawnU32(if (bytesPerRow > 0) bytesPerImage / bytesPerRow else 0, "rowsPerImage"),
            ),
        )
        val destination = GPUTexelCopyTextureInfo(
            texture = dawnTexture(texture).texture,
            mipLevel = dawnU32(mipLevel, "mipLevel"),
            origin = DawnEnum.origin(origin, "origin"),
            aspect = TextureAspect.All,
        )
        val dawnSize = DawnEnum.extent(size, "copySize")
        ensureEncoder().copyBufferToTexture(source, destination, dawnSize)
    }

    override fun copyTextureToTexture(
        source: WGPUBackend.Texture, sourceSlice: Long, sourceMipLevel: Long, sourceOrigin: WGPUOrigin3D,
        destination: WGPUBackend.Texture, destinationSlice: Long, destinationMipLevel: Long,
        destinationOrigin: WGPUOrigin3D, size: WGPUExtent3D,
    ) {
        val dawnSource = GPUTexelCopyTextureInfo(
            texture = dawnTexture(source).texture,
            mipLevel = dawnU32(sourceMipLevel, "source.mipLevel"),
            origin = DawnEnum.origin(sourceOrigin, "source.origin"),
            aspect = TextureAspect.All,
        )
        val dawnDestination = GPUTexelCopyTextureInfo(
            texture = dawnTexture(destination).texture,
            mipLevel = dawnU32(destinationMipLevel, "destination.mipLevel"),
            origin = DawnEnum.origin(destinationOrigin, "destination.origin"),
            aspect = TextureAspect.All,
        )
        val dawnSize = DawnEnum.extent(size, "copySize")
        ensureEncoder().copyTextureToTexture(dawnSource, dawnDestination, dawnSize)
    }

    override fun resolveQuerySet(
        querySet: WGPUBackend.QuerySet, first: Long, count: Long, destination: WGPUBackend.Buffer,
        destinationOffset: Long,
    ) {
        ensureEncoder().resolveQuerySet(
            dawnQuerySet(querySet).querySet,
            dawnU32(first, "firstQuery"), dawnU32(count, "queryCount"),
            dawnBuffer(destination).buffer, dawnU64(destinationOffset, "destinationOffset"),
        )
    }

    // --- Adapter info ------------------------------------------------------------------------

    override fun adapterInfo(): Map<String, Any?> {
        val limits = adapterLimits
        val info: GPUAdapterInfo? = try {
            adapter.getInfo()
        } catch (_: WebGpuException) {
            null
        }

        val limitsPayload: Map<String, Any?> = if (limits == null) {
            emptyMap()
        } else {
            mapOf(
                "maxTextureDimension1D" to dawnUnsigned(limits.maxTextureDimension1D),
                "maxTextureDimension2D" to dawnUnsigned(limits.maxTextureDimension2D),
                "maxTextureDimension3D" to dawnUnsigned(limits.maxTextureDimension3D),
                "maxTextureArrayLayers" to dawnUnsigned(limits.maxTextureArrayLayers),
                "maxBindGroups" to dawnUnsigned(limits.maxBindGroups),
                "maxBindGroupsPlusVertexBuffers" to dawnUnsigned(limits.maxBindGroupsPlusVertexBuffers),
                "maxBindingsPerBindGroup" to dawnUnsigned(limits.maxBindingsPerBindGroup),
                "maxSampledTexturesPerShaderStage" to dawnUnsigned(limits.maxSampledTexturesPerShaderStage),
                "maxSamplersPerShaderStage" to dawnUnsigned(limits.maxSamplersPerShaderStage),
                "maxStorageBuffersPerShaderStage" to dawnUnsigned(limits.maxStorageBuffersPerShaderStage),
                "maxStorageTexturesPerShaderStage" to dawnUnsigned(limits.maxStorageTexturesPerShaderStage),
                "maxUniformBuffersPerShaderStage" to dawnUnsigned(limits.maxUniformBuffersPerShaderStage),
                "maxDynamicUniformBuffersPerPipelineLayout" to
                    dawnUnsigned(limits.maxDynamicUniformBuffersPerPipelineLayout),
                "maxDynamicStorageBuffersPerPipelineLayout" to
                    dawnUnsigned(limits.maxDynamicStorageBuffersPerPipelineLayout),
                "maxBufferSize" to clampedU64(limits.maxBufferSize),
                "maxUniformBufferBindingSize" to clampedU64(limits.maxUniformBufferBindingSize),
                "maxStorageBufferBindingSize" to clampedU64(limits.maxStorageBufferBindingSize),
                "minUniformBufferOffsetAlignment" to dawnUnsigned(limits.minUniformBufferOffsetAlignment),
                "minStorageBufferOffsetAlignment" to dawnUnsigned(limits.minStorageBufferOffsetAlignment),
                "maxVertexBuffers" to dawnUnsigned(limits.maxVertexBuffers),
                "maxVertexAttributes" to dawnUnsigned(limits.maxVertexAttributes),
                "maxVertexBufferArrayStride" to dawnUnsigned(limits.maxVertexBufferArrayStride),
                "maxInterStageShaderVariables" to dawnUnsigned(limits.maxInterStageShaderVariables),
                "maxColorAttachments" to dawnUnsigned(limits.maxColorAttachments),
                "maxColorAttachmentBytesPerSample" to dawnUnsigned(limits.maxColorAttachmentBytesPerSample),
                "maxComputeWorkgroupStorageSize" to dawnUnsigned(limits.maxComputeWorkgroupStorageSize),
                "maxComputeInvocationsPerWorkgroup" to dawnUnsigned(limits.maxComputeInvocationsPerWorkgroup),
                "maxComputeWorkgroupSizeX" to dawnUnsigned(limits.maxComputeWorkgroupSizeX),
                "maxComputeWorkgroupSizeY" to dawnUnsigned(limits.maxComputeWorkgroupSizeY),
                "maxComputeWorkgroupSizeZ" to dawnUnsigned(limits.maxComputeWorkgroupSizeZ),
                "maxComputeWorkgroupsPerDimension" to dawnUnsigned(limits.maxComputeWorkgroupsPerDimension),
            )
        }

        val adapterPayload: Map<String, Any?> = mapOf(
            "vendor" to (info?.vendor ?: ""),
            "architecture" to (info?.architecture ?: ""),
            "device" to (info?.device ?: ""),
            "description" to (info?.description ?: ""),
            "isFallbackAdapter" to (info?.adapterType == AdapterType.CPU),
            "subgroupMinSize" to dawnUnsigned(info?.subgroupMinSize ?: 0),
            "subgroupMaxSize" to dawnUnsigned(info?.subgroupMaxSize ?: 0),
        )

        return mapOf(
            "ok" to true,
            "info" to adapterPayload,
            "name" to (info?.description ?: ""),
            "backend" to "dawn-vulkan",
            "preferredCanvasFormat" to preferredCanvasFormat.rawValue,
            "limits" to limitsPayload,
            // Only what was requested is advertised — the list has to come from the same place as
            // requestDevice for the advertisement and reality to agree.
            "features" to featureLabels.sorted(),
        )
    }

    /**
     * A u64 the bindings carry in a `Long` — past `Long.MAX_VALUE` it reads as negative, so clamp
     * (iOS: `Int(clamping:)`).
     */
    private fun clampedU64(value: Long): Long = if (value < 0) Long.MAX_VALUE else value

    // --- Downcasts ---------------------------------------------------------------------------
    //
    // The engine hands every verb the objects this backend made. On iOS the associated types make that
    // a compile-time fact; here the interface types are markers, so each verb casts back to its own
    // class — and an object from somewhere else is an error with a name, not a ClassCastException.

    private fun foreign(what: String, value: Any): WGPUError =
        WGPUError.backend("the Dawn backend was handed a $what it did not make (${value.javaClass.simpleName})")

    private fun dawnBuffer(buffer: WGPUBackend.Buffer): DawnBufferObject =
        buffer as? DawnBufferObject ?: throw foreign("buffer", buffer)

    private fun dawnTexture(texture: WGPUBackend.Texture): DawnTextureObject =
        texture as? DawnTextureObject ?: throw foreign("texture", texture)

    private fun dawnTextureView(view: WGPUBackend.TextureView): DawnTextureViewObject =
        view as? DawnTextureViewObject ?: throw foreign("texture view", view)

    private fun dawnSampler(sampler: WGPUBackend.Sampler): DawnSamplerObject =
        sampler as? DawnSamplerObject ?: throw foreign("sampler", sampler)

    private fun dawnShaderModule(module: WGPUBackend.ShaderModule): DawnShaderModuleObject =
        module as? DawnShaderModuleObject ?: throw foreign("shader module", module)

    private fun dawnBindGroupLayout(layout: WGPUBackend.BindGroupLayout): DawnBindGroupLayoutObject =
        layout as? DawnBindGroupLayoutObject ?: throw foreign("bind group layout", layout)

    private fun dawnPipelineLayout(layout: WGPUBackend.PipelineLayout): DawnPipelineLayoutObject =
        layout as? DawnPipelineLayoutObject ?: throw foreign("pipeline layout", layout)

    private fun dawnBindGroup(group: WGPUBackend.BindGroup): DawnBindGroupObject =
        group as? DawnBindGroupObject ?: throw foreign("bind group", group)

    private fun dawnRenderPipeline(pipeline: WGPUBackend.RenderPipeline): DawnRenderPipelineObject =
        pipeline as? DawnRenderPipelineObject ?: throw foreign("render pipeline", pipeline)

    private fun dawnComputePipeline(pipeline: WGPUBackend.ComputePipeline): DawnComputePipelineObject =
        pipeline as? DawnComputePipelineObject ?: throw foreign("compute pipeline", pipeline)

    private fun dawnQuerySet(querySet: WGPUBackend.QuerySet): DawnQuerySetObject =
        querySet as? DawnQuerySetObject ?: throw foreign("query set", querySet)

    private fun dawnRenderBundle(bundle: WGPUBackend.RenderBundle): DawnRenderBundleObject =
        bundle as? DawnRenderBundleObject ?: throw foreign("render bundle", bundle)

    private fun dawnCanvas(surface: WGPUBackend.Surface): DawnCanvas =
        surface as? DawnCanvas ?: throw foreign("surface", surface)

    private companion object {
        /**
         * How long `Surface.release()` may wait for the GPU before giving up on a prompt teardown
         * (see `settleReleasedSurface`).
         */
        const val surfaceSettleTimeoutNanos = 2_000_000_000L
    }
}
