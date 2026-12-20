package org.lynxwebgpu.core

/**
 * The **verb interface** a GPU backend implements — the far side of `WGPUBackendEngine`.
 *
 * The Kotlin counterpart of iOS's `WGPUBackend` protocol (`iOS/Sources/LynxWebGPUCore/WGPUBackend.swift`).
 * The verbs are the same ones, in the same order, with the same contracts; where a signature differs
 * the reason is one of the three below.
 *
 * ## Why it looks like this
 *
 * `WebGPURuntime` is a contract over the whole wire (the command stream), so an implementation would
 * otherwise rebuild the batch loop, error scopes, frame lifetime, the mapping gate and serialization
 * from scratch. Orchestration lives in one place, `WGPUBackendEngine`, leaving the backend only **the
 * job of calling its GPU API with values that are already resolved**:
 *
 * - Handle → object resolution is done by the engine. A verb receives **its own objects** back.
 * - Decoding and dispatch live in the engine's one exhaustive `when`. **Adding an op means adding a
 *   verb to this interface, and the compiler catches the omission in every backend.**
 *
 * ## What differs from iOS, and why
 *
 * 1. **This engine assumes a backend that validates natively** (Dawn — the validator browsers use).
 *    iOS's engine also carries the spec checks a permissive API (Metal) needs, switched off when
 *    `capabilities.validatesNatively` is true. Only that switched-off path is ported here, so the flag
 *    is not a switch but a **precondition** the engine checks at construction. A value reaching a verb
 *    is decoded and resolved, **not** spec-checked: the backend's own validator rejects a bad one
 *    (reported through `drainImmediateDiagnostics`), and converting a JS-sized `Long` down to what a
 *    GPU call takes is the backend's job, with a range check that raises a `WGPUError`. A few verbs
 *    and metadata fields below exist only for the spec-checking path and are never used by this
 *    engine; they are kept so the interface stays one for one with iOS.
 * 2. **Backend objects are released explicitly.** On iOS ARC drops a Dawn reference when the engine
 *    lets go of its wrapper. The JVM bindings have no finalizer: a native reference lives until
 *    `close()` is called. So every object a backend hands the engine is a [Object], and the engine
 *    calls [Object.release] exactly once when the handle is destroyed, expires, or the device is reset.
 *    The backend itself ends the same way — [close], the last verb the engine calls.
 * 3. **A canvas's platform surface comes and goes.** An Android `Surface` is destroyed whenever the
 *    app is backgrounded. The engine keeps the canvas and its configuration, releases the backend
 *    surface, and builds a new one with [makeSurface] when the platform hands over the next.
 *
 * ## Threading
 *
 * Every verb is called under the engine's execution lock — `execute` (JS thread), `pumpEvents` (main
 * tick), surface verbs (main thread) and `readBuffer` registration are all serialized by that one
 * lock. A backend needs no lock of its own, but completion callbacks (the closures of `submit` and
 * `readBuffer`) may be invoked **from any thread** — the engine-side wrapper retakes its lock.
 */
interface WGPUBackend {

    // --- Object types ------------------------------------------------------------------------

    /**
     * Something the backend made and the engine now holds. The engine never looks inside — a verb
     * gets the same object back and downcasts it to the backend's own class.
     */
    interface Object {
        /**
         * Drops the backend's native reference. Called by the engine **exactly once**, under the
         * execution lock, and never while the current batch can still hand this object to a verb
         * (the engine defers releases to the end of the batch).
         *
         * It releases a reference; it does not have to destroy the GPU resource — another object the
         * backend made (a bind group holding a buffer) may legitimately keep it alive.
         */
        fun release()
    }

    interface Buffer : Object
    interface Texture : Object
    interface TextureView : Object
    interface Sampler : Object
    interface ShaderModule : Object
    interface BindGroupLayout : Object
    interface PipelineLayout : Object
    interface BindGroup : Object
    interface RenderPipeline : Object
    interface ComputePipeline : Object
    interface QuerySet : Object
    interface RenderBundle : Object

    /** A canvas's surface — releasing it must stop every use of the platform surface before returning. */
    interface Surface : Object

    // --- Capabilities ------------------------------------------------------------------------

    val capabilities: WGPUBackendCapabilities

    /** Whether this device supports that compression family. */
    fun supportsTextureCompression(format: WGPUTextureFormat): Boolean

    /**
     * On a device that cannot do indirect draw/dispatch, **the backend throws with its own context.**
     * The rest of indirect-argument validation (alignment, range, usage) is the validator's.
     */
    fun ensureIndirectSupported()

    /**
     * Info, limits and features used by `navigator.gpu.requestAdapter()`. Keys use the spec spelling
     * (see `WebGPURuntime.adapterInfo`). `preferredCanvasFormat` is required — the engine reports it
     * for a canvas that has no surface yet.
     */
    fun adapterInfo(): Map<String, Any?>

    /** Asynchronous completion pump (`WebGPURuntime.processEvents`). Called under the engine lock. */
    fun pumpEvents()

    /** On discarding the device (`reset`) — drop mid-frame state (acquired surface textures, encoders, …). */
    fun reset()

    /**
     * The end of the backend's life — drops the device and everything else it holds natively.
     *
     * **The last verb.** The engine calls it exactly once (`WGPUBackendEngine.close`), under the
     * execution lock like every other verb, after `reset()` and after every object and surface it held
     * has had its `release()` — and calls no verb afterwards, whatever still arrives from a page that is
     * going away. Completions still waiting are settled before it returns, as in `reset()`.
     *
     * No iOS counterpart, for the reason [Object.release] has none: there the backend's `deinit` runs
     * when its last reference goes, and a batch still queued holds one.
     */
    fun close()

    // --- Batch lifetime ----------------------------------------------------------------------

    /** Batch start — the seat for per-batch setup (drop a leftover encoder). */
    fun beginBatch()

    /**
     * After the batch is submitted, the backend hands over the diagnostics that only surface late
     * (pump events, then drain the uncaptured-error sink — encoder errors raised at `finish`,
     * stragglers). The engine routes them into error scopes / the batch result.
     */
    fun collectBatchDiagnostics(): List<WGPUError>

    /**
     * Diagnostics the backend's own validator has **already raised** — handed over without pumping
     * anything. The engine calls this after **every command** (and once at batch start), so each
     * error is filed with the error scopes **as they were when the offending command ran**.
     * Collecting only at batch end would file it with the scopes open at the end instead: a
     * `push → create → pop` in one batch (the shim's `createRenderPipelineAsync`, a user's per-frame
     * scope) would resolve clean while the error leaked to `uncapturederror`.
     *
     * Must be cheap (it runs per command). Dawn: drain the uncaptured-error sink, which its validator
     * fills synchronously during the offending API call.
     */
    fun drainImmediateDiagnostics(): List<WGPUError> = emptyList()

    /**
     * Whether a diagnostic is only a **cascading echo** of an earlier root error (Dawn: "[Invalid X]
     * is invalid due to a previous error"). The engine drops echoes from the batch result's `errors`
     * when a root error is in that same result — an overlay showing the last error would otherwise
     * always show the echo and hide the cause. **Scopes still catch echoes** — the spec raises a real
     * validation error for using an invalid object.
     */
    fun isCascadingEcho(diagnostic: WGPUError): Boolean = false

    /** Whether GPU work to submit was produced in this batch. The engine decides present, accounting and frame expiry from this value. */
    val hasPendingWork: Boolean

    /**
     * Produces empty submittable work for a batch that must present without commands (a tick's tail).
     * Failure passes silently — the next batch tries again.
     */
    fun ensureSubmittableWork()

    /**
     * Submits the batch's GPU work. Called only when `hasPendingWork` is true.
     *
     * - When `present` is true, send the surface textures acquired this frame to screen **at the
     *   moment the backend's rules require** (Dawn: `surface.present()` after submit). Afterwards the
     *   backend clears the acquired list it held.
     * - `onCompleted` is called **from any thread** when GPU execution finishes, carrying an error on
     *   failure — the engine routes it through the deferred error queue into the next batch.
     */
    fun submit(present: Boolean, onCompleted: (WGPUError?) -> Unit)

    /**
     * Hands back **one canvas's** acquisition we decided not to present — called by the engine when a
     * surface texture was obtained but that canvas's frame ended with **no GPU work to submit at all**
     * (a frame that hit an error before the first encoder looks like this), and when the canvas's
     * surface is released or the canvas is detached mid-frame.
     *
     * It is scoped to one canvas because another canvas's frame may still legitimately be in flight.
     * A no-op when that canvas has nothing acquired. Must stay safe when called after
     * `submit(present = true)` already cleared the list.
     */
    fun discardAcquiredFrame(canvas: String)

    // --- Resources ---------------------------------------------------------------------------

    fun makeBuffer(descriptor: WGPUBufferDescriptor): Buffer

    /**
     * `queue.writeBuffer` — a **queue** operation, not an encoder one.
     *
     * - It can arrive **while a pass is open** (the spec allows a queue write at any moment).
     * - Its effect lands on the queue timeline **before this batch's encoder work** (passes, copies,
     *   resolves — submitted at the end of the batch), and in call order relative to the other queue
     *   writes (`writeTexture` included). Dawn's `queue.writeBuffer` is already on the queue timeline.
     */
    fun writeBuffer(buffer: Buffer, offset: Long, data: ByteArray)

    /**
     * `unmap()` — the wire mapping state is the engine's; a backend with **real mapping**
     * (`mappedAtCreation`, `mapBufferForWrite`) releases its own here. A no-op where there is none.
     */
    fun unmapBuffer(buffer: Buffer)

    /**
     * Reads buffer contents — guarantee the values are those after previously submitted GPU work.
     * `deliver` may be called from any thread, and synchronously when the work already finished.
     */
    fun readBuffer(buffer: Buffer, offset: Long, length: Long, deliver: (WGPUResult<ByteArray>) -> Unit)

    /**
     * `mapAsync(GPUMapMode.WRITE)` — maps `[offset, offset + length)` for writing and delivers its
     * **current contents** (the spec's initial view of a write mapping), with the same completion
     * contract as `readBuffer`. The engine calls this instead of `readBuffer` for a `MAP_WRITE`
     * buffer. The buffer stays mapped until `unmapBuffer`.
     */
    fun mapBufferForWrite(buffer: Buffer, offset: Long, length: Long, deliver: (WGPUResult<ByteArray>) -> Unit)

    /**
     * The write-back of a write mapping at `unmap()` — stores `data` at buffer offset `offset`, inside
     * the mapped range (checked by the engine), **right before** `unmapBuffer` on the same buffer. It
     * is not `writeBuffer`: the target has `MAP_WRITE` usage, not `COPY_DST`, so a queue write is
     * invalid — write through the mapped range instead.
     */
    fun writeMappedBuffer(buffer: Buffer, offset: Long, data: ByteArray)

    fun makeTexture(descriptor: WGPUTextureDescriptor): Texture

    /**
     * Uploads CPU data into a texture — `writeTexture` and `copyExternalImageToTexture` converge here
     * (for the latter the engine finishes decoding, cropping and flipY and passes pixels only).
     * `bytesPerRow`/`rowsPerImage` arrive with omitted defaults already filled in by the engine. A
     * queue operation with the same ordering contract as `writeBuffer`.
     *
     * @param dataOffset where the upload starts inside `data` (the spec's
     *   `GPUTexelCopyBufferLayout.offset`) — passed down rather than sliced off, so a sub-range of a
     *   large staging array is not copied twice. The engine has checked `0 <= dataOffset <= data.size`.
     */
    fun writeTexture(
        texture: Texture, data: ByteArray, dataOffset: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
        mipLevel: Long, bytesPerRow: Long, rowsPerImage: Long,
    )

    /** `format` is the view format the engine settled on (`descriptor.format ?: source format`). */
    fun makeTextureView(texture: Texture, descriptor: WGPUTextureViewDescriptor, format: WGPUTextureFormat): TextureView

    fun makeSampler(descriptor: WGPUSamplerDescriptor): Sampler

    /**
     * In the spec a shader module **is created even when compilation fails** — compilation
     * diagnostics are not thrown but carried in the result's `failure` (the engine registers the
     * module and reports the diagnostic on the spot). Throw only when **the module itself cannot be
     * created** (an unsupported language — `language: "msl"` must be refused as `unsupported`, see
     * `docs/COMMAND-STREAM.md` §4-1).
     */
    fun makeShaderModule(descriptor: WGPUShaderModuleDescriptor, fieldPath: (String) -> String?): WGPUShaderModuleCreation

    /** `getCompilationInfo()` — diagnostics accumulated so far (including pipeline creation failure). */
    fun compilationMessages(module: ShaderModule): List<WGPUCompilationMessage>

    fun makeBindGroupLayout(entries: List<WGPUBindGroupLayoutEntry>): BindGroupLayout

    fun makePipelineLayout(groups: List<BindGroupLayout>): PipelineLayout

    /**
     * Resource resolution (handle → object, the `boundSize` default) is done by the engine.
     *
     * **`layoutEntry` is always null from this engine.** Matching entries against the layout is one
     * of the spec checks iOS's engine runs only for a backend that does not validate natively, so
     * here it never happens — even for a layout whose entries are known. Do not read visibility or
     * `hasDynamicOffset` from it; the backend's own layout object already knows them.
     */
    fun makeBindGroup(layout: BindGroupLayout, entries: List<WGPUResolvedBindGroupEntry>): BindGroup

    fun makeQuerySet(descriptor: WGPUQuerySetDescriptor): QuerySet

    /**
     * Entry-point resolution (the sole entry point when omitted) is **the backend's job**. `info`
     * carries the metadata the engine's pre-draw bookkeeping uses — leaving an item null means the
     * backend validates it natively. `fieldPath` builds the command-stream path to attach to errors
     * (`fieldPath("vertex.entryPoint")` → `commands[3].vertex.entryPoint`).
     */
    fun makeRenderPipeline(
        descriptor: WGPURenderPipelineDescriptor,
        vertexModule: ShaderModule, fragmentModule: ShaderModule?,
        layout: WGPUResolvedPipelineLayout, fieldPath: (String) -> String?,
    ): WGPURenderPipelineCreation

    fun makeComputePipeline(
        descriptor: WGPUComputePipelineDescriptor,
        module: ShaderModule,
        layout: WGPUResolvedPipelineLayout, fieldPath: (String) -> String?,
    ): WGPUComputePipelineCreation

    /**
     * `pipeline.getBindGroupLayout(index)`. Return null when no group sits at that index — the engine
     * turns it into the spec-worded error. Supply `entries` when known.
     */
    fun bindGroupLayout(pipeline: WGPUResolvedPipeline, index: Long): WGPUBindGroupLayoutCreation?

    /**
     * Native render bundle creation. The commands are values the engine already decoded, and handles
     * inside them are resolved through `resolver`.
     */
    fun makeRenderBundle(
        descriptor: WGPURenderBundleDescriptor, commands: List<WGPUCommand>, resolver: WGPUBundleResolver,
    ): RenderBundle

    // --- Surfaces ----------------------------------------------------------------------------

    /**
     * Builds a GPU surface on a platform surface.
     *
     * @param platformSurface the opaque handle the element handed over — on Android an
     *   `android.view.Surface` (see `WebGPURuntime.setCanvasSurface`).
     * @param width,height the platform surface's size in pixels.
     */
    fun makeSurface(identifier: String, platformSurface: Any, width: Long, height: Long): WGPUSurfaceCreation

    fun makeOffscreenSurface(identifier: String, width: Long, height: Long): WGPUSurfaceCreation

    fun configureSurface(surface: Surface, configuration: WGPUCanvasConfiguration)

    /** Arrives from the main thread (a layout change). */
    fun resizeSurface(surface: Surface, width: Long, height: Long)

    /** Measured current pixel size and format — used by `canvasInfo` and the batch result's `canvases` report. */
    fun surfaceReport(surface: Surface): WGPUSurfaceReport

    /**
     * Obtains the surface texture to draw this frame. Null becomes the engine's "size is zero or the
     * surface has no texture to give" error. Remembering the present target is the backend's job
     * (used by `submit(present)`).
     *
     * The returned texture is **owned by the engine** from here on like any other object: it is
     * released when the frame expires. A second acquisition on the same canvas within one frame (a
     * hand-written stream — the shim asks once per frame) may return the same instance again or a
     * new one: the engine releases each distinct instance exactly once either way.
     */
    fun acquireFrameTexture(surface: Surface): WGPUAcquiredSurfaceTexture?

    /** Reads an offscreen surface's pixels — on any other surface the backend throws in its own words. */
    fun readPixels(surface: Surface, identifier: String): WGPUPixelReadback

    // --- Passes ------------------------------------------------------------------------------

    fun beginRenderPass(pass: WGPUResolvedRenderPass)

    fun beginComputePass(pass: WGPUResolvedComputePass)

    /** Closes the open pass. Must be safe to call repeatedly. */
    fun endPass()

    /** Called only while a pass is open (the engine guarantees it). */
    fun setRenderPipeline(pipeline: RenderPipeline)

    fun setComputePipeline(pipeline: ComputePipeline)

    /**
     * Right before a draw, **only the dirty groups** come down from the engine's shadow state —
     * because binding invalidation at bundle boundaries is expressed in that shadow state.
     */
    fun applyBindGroup(group: BindGroup, index: Long, dynamicOffsets: List<Long>)

    /** Right before a draw, only the dirty slots come down. The backend converts slot and offset safely itself. */
    fun applyVertexBuffer(buffer: Buffer, offset: Long, slot: Long)

    fun setViewport(command: WGPUSetViewportCommand)

    fun setScissorRect(command: WGPUSetScissorRectCommand)

    fun setBlendConstant(color: WGPUColor)

    /** A WebIDL `u32` after its modulo conversion (0 … 2^32 − 1) — iOS's `UInt32`. */
    fun setStencilReference(reference: Long)

    fun beginOcclusionQuery(index: Long)

    /**
     * `index` is the query the engine saw opened. An `endOcclusionQuery` with none open never
     * reaches here — the engine rejects it first.
     */
    fun endOcclusionQuery(index: Long)

    /** Native bundle execution. */
    fun executeBundles(bundles: List<RenderBundle>)

    /**
     * `scope` mirrors the spec's two layers — inside a pass (Pass) or the frame region (Frame).
     * Pairing them up (the depth count) is the engine's job.
     */
    fun pushDebugGroup(label: String, scope: WGPUDebugScope)

    fun popDebugGroup(scope: WGPUDebugScope)

    /** Right before submit, close this many groups left open in the frame region. Unused by this engine (the validator reports the imbalance at `finish`). */
    fun popFrameDebugGroups(count: Int)

    fun insertDebugMarker(label: String, scope: WGPUDebugScope)

    // --- Draw / dispatch ---------------------------------------------------------------------

    fun draw(command: WGPUDrawCommand)

    fun drawIndexed(command: WGPUDrawIndexedCommand, index: WGPUResolvedIndexBinding)

    fun drawIndirect(buffer: Buffer, offset: Long)

    fun drawIndexedIndirect(buffer: Buffer, offset: Long, index: WGPUResolvedIndexBinding)

    fun dispatchWorkgroups(command: WGPUDispatchWorkgroupsCommand)

    fun dispatchWorkgroupsIndirect(buffer: Buffer, offset: Long)

    // --- Copies ------------------------------------------------------------------------------

    fun copyBufferToBuffer(source: Buffer, sourceOffset: Long, destination: Buffer, destinationOffset: Long, size: Long)

    /** Fill `[offset, offset + size)` with zeros (iOS passes the same thing as a `Range`). `size > 0`. */
    fun clearBuffer(buffer: Buffer, offset: Long, size: Long)

    /** `slice` is `origin.z`. `bytesPerRow`/`bytesPerImage` arrive resolved by the engine. */
    fun copyTextureToBuffer(
        texture: Texture, slice: Long, mipLevel: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
        buffer: Buffer, offset: Long, bytesPerRow: Long, bytesPerImage: Long,
    )

    fun copyBufferToTexture(
        buffer: Buffer, offset: Long, bytesPerRow: Long, bytesPerImage: Long,
        texture: Texture, slice: Long, mipLevel: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
    )

    fun copyTextureToTexture(
        source: Texture, sourceSlice: Long, sourceMipLevel: Long, sourceOrigin: WGPUOrigin3D,
        destination: Texture, destinationSlice: Long, destinationMipLevel: Long, destinationOrigin: WGPUOrigin3D,
        size: WGPUExtent3D,
    )

    /**
     * Choosing the resolve by kind (occlusion/timestamp) is the backend's job.
     *
     * `count` is never 0 (the engine drops that as a no-op) but **can be negative** — a hand-written
     * stream's `queryCount`, or `firstQuery` past the end of the set when the count was omitted. The
     * backend's range-checked conversion is what rejects it.
     */
    fun resolveQuerySet(querySet: QuerySet, first: Long, count: Long, destination: Buffer, destinationOffset: Long)
}

// --- Capabilities ----------------------------------------------------------------------------

class WGPUBackendCapabilities(
    /** Whether the backend records and executes render bundles natively. **Must be true** for this engine (it has no record/replay path). */
    val supportsNativeRenderBundles: Boolean,
    /** Cap on vertex buffer slots (the spec default is 8). */
    val maxVertexBufferSlots: Long,
    /**
     * Whether asynchronous completions arrive only from `pumpEvents()` (Dawn's `processEvents`). True
     * makes the engine run a **self-pump while readbacks are outstanding** — the place where
     * `WebGPURuntime.processEvents`'s contract, that completions must arrive even with no frame
     * ticker (static scenes, headless), is discharged.
     */
    val needsEventPump: Boolean = false,
    /**
     * Whether the backend carries a **complete** WebGPU spec validator (Dawn — the same validator
     * browsers use). **Must be true** for this engine: it does bridging and minimal exception handling
     * only (handle lookup, wire mapping state, pass state guards, CPU path protection), and bad values
     * are rejected by the backend's own validator.
     */
    val validatesNatively: Boolean = false,
)

// --- Verb argument value types ---------------------------------------------------------------

/** Scope of a debug group or marker — inside a pass, or the frame region (`docs/COMMAND-STREAM.md`). */
enum class WGPUDebugScope { Pass, Frame }

class WGPUShaderModuleCreation(
    val module: WGPUBackend.ShaderModule,
    /** A diagnostic that makes the module unusable (a parse failure, say). The module is registered anyway. */
    val failure: WGPUError? = null,
)

/** One `getCompilationInfo()` message — the shape of the spec's `GPUCompilationMessage`. */
class WGPUCompilationMessage(
    val message: String,
    /** `"error"` / `"warning"` / `"info"`. */
    val type: String = "error",
    val lineNum: Long = 0,
    val linePos: Long = 0,
    val offset: Long = 0,
    val length: Long = 0,
)

/**
 * Pipeline metadata used by the engine's pre-draw/dispatch bookkeeping. **Null means "the backend
 * validates this itself"** — which is what a natively validating backend returns for nearly all of it.
 */
class WGPURenderPipelineInfo(
    /** Group indices that must be bound before a draw (empty groups excluded). */
    val requiredGroups: Set<Long>? = null,
    /**
     * Number of bind group layouts in the pipeline layout (trailing empty ones included). Groups bound
     * at this index or above are ignored (spec) and not sent down; null falls back to "above the
     * highest `requiredGroups` index", and with that null too every dirty group goes down.
     */
    val layoutGroupCount: Long? = null,
    /** Vertex buffer slots that must be bound before a draw (declared by `vertex.buffers`). */
    val requiredVertexSlots: Set<Long>? = null,
    val writesDepth: Boolean? = null,
    val writesStencil: Boolean? = null,
    /** The spec's minimum buffer binding size of each buffer variable, by group then binding. */
    val minimumBindingSizes: Map<Long, Map<Long, Long>>? = null,
    /** The attachment shape the pipeline was built for. `sampleCount` null means the backend validates this itself. */
    val colorFormats: List<WGPUTextureFormat>? = null,
    val depthStencilFormat: WGPUTextureFormat? = null,
    val sampleCount: Long? = null,
)

class WGPUComputePipelineInfo(
    val requiredGroups: Set<Long>? = null,
    /** See `WGPURenderPipelineInfo.layoutGroupCount`. */
    val layoutGroupCount: Long? = null,
    val minimumBindingSizes: Map<Long, Map<Long, Long>>? = null,
)

class WGPURenderPipelineCreation(val pipeline: WGPUBackend.RenderPipeline, val info: WGPURenderPipelineInfo)

class WGPUComputePipelineCreation(val pipeline: WGPUBackend.ComputePipeline, val info: WGPUComputePipelineInfo)

class WGPUBindGroupLayoutCreation(
    val layout: WGPUBackend.BindGroupLayout,
    /** Supplied when the layout entries are known. Null for a native derived layout. */
    val entries: List<WGPUBindGroupLayoutEntry>?,
)

sealed class WGPUResolvedPipelineLayout {
    data object Auto : WGPUResolvedPipelineLayout()

    class Explicit(val layout: WGPUBackend.PipelineLayout) : WGPUResolvedPipelineLayout()
}

sealed class WGPUResolvedPipeline {
    class Render(val pipeline: WGPUBackend.RenderPipeline) : WGPUResolvedPipeline()

    class Compute(val pipeline: WGPUBackend.ComputePipeline) : WGPUResolvedPipeline()
}

class WGPUResolvedBindGroupEntry(
    val binding: Long,
    /**
     * The matched layout entry. **Always null from this engine** (see [WGPUBackend.makeBindGroup]) —
     * the field stays so the type lines up with iOS's, whose validating engine fills it in.
     */
    val layoutEntry: WGPUBindGroupLayoutEntry?,
    val resource: Resource,
) {
    sealed class Resource {
        /** `boundSize` is how many bytes this binding sees — the omitted default (to the end of the buffer) was filled in by the engine. */
        class Buffer(val buffer: WGPUBackend.Buffer, val offset: Long, val boundSize: Long) : Resource()

        class Sampler(val sampler: WGPUBackend.Sampler) : Resource()

        class TextureView(val view: WGPUBackend.TextureView) : Resource()
    }
}

class WGPUResolvedIndexBinding(
    val buffer: WGPUBackend.Buffer,
    val offset: Long,
    val format: WGPUIndexFormat,
    /** Bytes per index — used to convert `drawIndexed`'s `firstIndex` into bytes. */
    val stride: Long,
)

class WGPUResolvedTimestampWrites(
    val querySet: WGPUBackend.QuerySet,
    val beginningOfPassWriteIndex: Long?,
    val endOfPassWriteIndex: Long?,
)

/** A render pass with every handle resolved into backend objects — the argument of the `beginRenderPass` verb. */
class WGPUResolvedRenderPass(
    val label: String?,
    val colorAttachments: List<ColorAttachment>,
    val depthStencil: DepthStencilAttachment?,
    val occlusionQuerySet: WGPUBackend.QuerySet?,
    val timestampWrites: WGPUResolvedTimestampWrites?,
) {
    class ColorAttachment(
        val view: WGPUBackend.TextureView,
        val resolveTarget: WGPUBackend.TextureView?,
        val loadOp: WGPULoadOp,
        val storeOp: WGPUStoreOp,
        val clearValue: WGPUColor,
    )

    class DepthStencilAttachment(
        val view: WGPUBackend.TextureView,
        /** The view's WebGPU format — used by the backend to tell depth/stencil aspects apart. */
        val format: WGPUTextureFormat,
        /** Null when readOnly — read the contents as they are and leave them (matching load/store). */
        val depthLoadOp: WGPULoadOp?,
        val depthStoreOp: WGPUStoreOp?,
        val depthClearValue: Double,
        val stencilLoadOp: WGPULoadOp?,
        val stencilStoreOp: WGPUStoreOp?,
        val stencilClearValue: Long,
        val depthReadOnly: Boolean,
        val stencilReadOnly: Boolean,
    )
}

class WGPUResolvedComputePass(val label: String?, val timestampWrites: WGPUResolvedTimestampWrites?)

// --- Surface value types ---------------------------------------------------------------------

class WGPUSurfaceCreation(
    val surface: WGPUBackend.Surface,
    /** Whether the surface has a swapchain and can fall behind — the subject of frame accounting (`WGPUFrameCoordinator`). */
    val pacesFrames: Boolean,
)

class WGPUSurfaceReport(val width: Long, val height: Long, val format: WGPUTextureFormat)

class WGPUAcquiredSurfaceTexture(
    val texture: WGPUBackend.Texture,
    /** The actual texture's format — measured, not the configured value. */
    val format: WGPUTextureFormat,
    val width: Long,
    val height: Long,
    val sampleCount: Long = 1,
)

/**
 * The lookup window for resolving handles inside commands while recording a native bundle — a narrow
 * channel so the engine registry is not handed to the backend wholesale. Each takes `(handle, path)`
 * and throws a `WGPUError` when the handle does not resolve.
 */
class WGPUBundleResolver(
    val renderPipeline: (WGPUHandle, String?) -> WGPUBackend.RenderPipeline,
    val bindGroup: (WGPUHandle, String?) -> WGPUBackend.BindGroup,
    val buffer: (WGPUHandle, String?) -> WGPUBackend.Buffer,
)
