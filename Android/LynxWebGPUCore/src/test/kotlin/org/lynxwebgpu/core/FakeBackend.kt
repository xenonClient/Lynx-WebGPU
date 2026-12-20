package org.lynxwebgpu.core

/**
 * A backend that draws nothing — the engine's far side for host-JVM tests.
 *
 * It does three things a real backend cannot be asked to do on demand:
 *
 * - **records every verb in order** ([calls]), with the objects it was handed, so a test can assert
 *   what reached the backend and in what sequence (a release *after* the draw that used the object);
 * - **counts releases per object** ([FakeObject.releaseCount]) and notes any verb that was handed an
 *   object already released ([usedAfterRelease]) — behind JNI that would be a dead pointer;
 * - **lets a test inject** what a real backend raises on its own: a validator diagnostic during a
 *   verb ([raiseOn]), an exception out of a verb ([throwOn]), late diagnostics
 *   ([batchDiagnostics]), and the completions of `submit` and `readBuffer`.
 *
 * It is deliberately not thread-safe: like a real backend it relies on the engine's execution lock.
 */
class FakeBackend(
    validatesNatively: Boolean = true,
    supportsNativeRenderBundles: Boolean = true,
    needsEventPump: Boolean = false,
) : WGPUBackend {

    /**
     * One object handed to the engine. It implements every marker interface at once, so any verb can
     * take it back — what it *is* lives in [kind].
     */
    inner class FakeObject(val kind: String, val number: Int) :
        WGPUBackend.Buffer, WGPUBackend.Texture, WGPUBackend.TextureView, WGPUBackend.Sampler,
        WGPUBackend.ShaderModule, WGPUBackend.BindGroupLayout, WGPUBackend.PipelineLayout,
        WGPUBackend.BindGroup, WGPUBackend.RenderPipeline, WGPUBackend.ComputePipeline,
        WGPUBackend.QuerySet, WGPUBackend.RenderBundle, WGPUBackend.Surface {

        val name: String get() = "$kind#$number"
        var releaseCount = 0

        /** Thrown by the next `release()` — after the release was counted. */
        var releaseFailure: RuntimeException? = null

        // Surface state (meaningful when `kind == "surface"`).
        var identifier: String? = null
        var platformSurface: Any? = null
        var width = 0L
        var height = 0L
        val configurations = ArrayList<WGPUCanvasConfiguration>()

        override fun release() {
            releaseCount += 1
            calls += "release($name)"
            releaseFailure?.let { failure ->
                releaseFailure = null
                throw failure
            }
        }

        override fun toString(): String = name
    }

    // --- What happened ---------------------------------------------------------------------------

    /** Every verb, in call order: `"draw"`, `"applyBindGroup(bindGroup#5)"`, `"release(buffer#4)"`, … */
    val calls = ArrayList<String>()

    /** Every object ever handed to the engine, in creation order. */
    val objects = ArrayList<FakeObject>()

    /** Verbs that were handed an object after its release — must stay empty. */
    val usedAfterRelease = ArrayList<String>()

    /** `present` of every `submit`, in order. */
    val submits = ArrayList<Boolean>()

    /** Canvases whose frame went to screen, in order. */
    val presented = ArrayList<String>()

    /** Every `writeTexture` as the backend saw it. */
    class TextureWrite(
        val data: ByteArray, val dataOffset: Long, val origin: WGPUOrigin3D, val size: WGPUExtent3D,
        val mipLevel: Long, val bytesPerRow: Long, val rowsPerImage: Long,
    )

    val textureWrites = ArrayList<TextureWrite>()

    var pumpCount = 0

    // --- What a test injects ---------------------------------------------------------------------

    /** Verb name → a diagnostic the validator raises **during** the next call of that verb. */
    val raiseOn = HashMap<String, WGPUError>()

    /** Verb name → something the next call of that verb throws. */
    val throwOn = HashMap<String, Throwable>()

    /** Verb name → something that runs inside the next call of that verb (to block it, say). */
    val runOn = HashMap<String, () -> Unit>()

    /** What `collectBatchDiagnostics` hands over next. */
    val batchDiagnostics = ArrayList<WGPUError>()

    /** False keeps `submit` completions in [pendingCompletions] for the test to fire. */
    var completeSubmitsImmediately = true
    val pendingCompletions = ArrayList<(WGPUError?) -> Unit>()

    /** `readBuffer`/`mapBufferForWrite` deliveries waiting for the test (or for `pumpEvents`). */
    val pendingReads = ArrayList<(WGPUResult<ByteArray>) -> Unit>()

    /** True makes `pumpEvents` deliver every pending read — a backend whose completions come from the pump. */
    var deliverReadsOnPump = false

    /** True hands the same texture object back when one canvas is acquired twice before it is presented. */
    var reuseFrameTexture = false

    var renderPipelineInfo = WGPURenderPipelineInfo()
    var computePipelineInfo = WGPUComputePipelineInfo()
    var info: Map<String, Any?> = mapOf(
        // The three numeric types a limit can arrive as.
        "limits" to mapOf("maxColorAttachments" to 8, "maxTextureDimension2D" to 8192.0, "maxBufferSize" to 268_435_456L),
        "preferredCanvasFormat" to "rgba8unorm",
    )

    private val immediateSink = ArrayList<WGPUError>()
    private val acquired = LinkedHashMap<String, FakeObject>()
    private var pendingWork = false

    fun completeSubmits(failure: WGPUError? = null) {
        val completions = ArrayList(pendingCompletions)
        pendingCompletions.clear()
        for (completion in completions) completion(failure)
    }

    fun deliverReads(result: WGPUResult<ByteArray> = WGPUResult.Success(ByteArray(4))) {
        val deliveries = ArrayList(pendingReads)
        pendingReads.clear()
        for (deliver in deliveries) deliver(result)
    }

    fun created(kind: String): List<FakeObject> = objects.filter { it.kind == kind }

    fun count(verb: String): Int = calls.count { it == verb || it.startsWith("$verb(") }

    fun indexOf(call: String): Int = calls.indexOf(call)

    private fun make(kind: String): FakeObject = FakeObject(kind, objects.size + 1).also { objects += it }

    /** The one door every verb goes through: record, check for dead objects, run what the test injected. */
    private fun verb(name: String, vararg used: WGPUBackend.Object?) {
        val fakes = used.filterIsInstance<FakeObject>()
        for (fake in fakes) {
            if (fake.releaseCount > 0) usedAfterRelease += "$name(${fake.name})"
        }
        calls += if (fakes.isEmpty()) name else "$name(${fakes.joinToString(",") { it.name }})"
        raiseOn.remove(name)?.let { immediateSink += it }
        runOn.remove(name)?.invoke()
        throwOn.remove(name)?.let { throw it }
    }

    // --- Capabilities ----------------------------------------------------------------------------

    override val capabilities = WGPUBackendCapabilities(
        supportsNativeRenderBundles = supportsNativeRenderBundles,
        maxVertexBufferSlots = 8,
        needsEventPump = needsEventPump,
        validatesNatively = validatesNatively,
    )

    override fun supportsTextureCompression(format: WGPUTextureFormat): Boolean = false

    override fun ensureIndirectSupported() = verb("ensureIndirectSupported")

    override fun adapterInfo(): Map<String, Any?> = info

    override fun pumpEvents() {
        pumpCount += 1
        verb("pumpEvents")
        if (deliverReadsOnPump) deliverReads()
    }

    override fun reset() {
        verb("reset")
        acquired.clear()
        pendingWork = false
    }

    /** Only recorded — what must not follow it is the tests' to assert on [calls]. */
    override fun close() = verb("close")

    // --- Batch lifetime --------------------------------------------------------------------------

    override fun beginBatch() = verb("beginBatch")

    override fun collectBatchDiagnostics(): List<WGPUError> {
        verb("collectBatchDiagnostics")
        val diagnostics = ArrayList(batchDiagnostics)
        batchDiagnostics.clear()
        return diagnostics
    }

    override fun drainImmediateDiagnostics(): List<WGPUError> {
        if (immediateSink.isEmpty()) return emptyList()
        val diagnostics = ArrayList(immediateSink)
        immediateSink.clear()
        return diagnostics
    }

    override fun isCascadingEcho(diagnostic: WGPUError): Boolean =
        diagnostic.message.contains("due to a previous error")

    override val hasPendingWork: Boolean get() = pendingWork

    override fun ensureSubmittableWork() {
        verb("ensureSubmittableWork")
        pendingWork = true
    }

    override fun submit(present: Boolean, onCompleted: (WGPUError?) -> Unit) {
        verb("submit")
        submits += present
        pendingWork = false
        if (present) {
            presented += acquired.keys
            acquired.clear()
        }
        if (completeSubmitsImmediately) onCompleted(null) else pendingCompletions += onCompleted
    }

    override fun discardAcquiredFrame(canvas: String) {
        calls += "discardAcquiredFrame($canvas)"
        throwOn.remove("discardAcquiredFrame")?.let { throw it }
        acquired.remove(canvas)
    }

    // --- Resources -------------------------------------------------------------------------------

    override fun makeBuffer(descriptor: WGPUBufferDescriptor): WGPUBackend.Buffer {
        verb("makeBuffer")
        return make("buffer")
    }

    override fun writeBuffer(buffer: WGPUBackend.Buffer, offset: Long, data: ByteArray) {
        verb("writeBuffer", buffer)
        pendingWork = true
    }

    override fun unmapBuffer(buffer: WGPUBackend.Buffer) = verb("unmapBuffer", buffer)

    override fun readBuffer(
        buffer: WGPUBackend.Buffer, offset: Long, length: Long, deliver: (WGPUResult<ByteArray>) -> Unit,
    ) {
        verb("readBuffer", buffer)
        pendingReads += deliver
    }

    override fun mapBufferForWrite(
        buffer: WGPUBackend.Buffer, offset: Long, length: Long, deliver: (WGPUResult<ByteArray>) -> Unit,
    ) {
        verb("mapBufferForWrite", buffer)
        pendingReads += deliver
    }

    override fun writeMappedBuffer(buffer: WGPUBackend.Buffer, offset: Long, data: ByteArray) =
        verb("writeMappedBuffer", buffer)

    override fun makeTexture(descriptor: WGPUTextureDescriptor): WGPUBackend.Texture {
        verb("makeTexture")
        return make("texture")
    }

    override fun writeTexture(
        texture: WGPUBackend.Texture, data: ByteArray, dataOffset: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
        mipLevel: Long, bytesPerRow: Long, rowsPerImage: Long,
    ) {
        verb("writeTexture", texture)
        textureWrites += TextureWrite(data, dataOffset, origin, size, mipLevel, bytesPerRow, rowsPerImage)
        pendingWork = true
    }

    override fun makeTextureView(
        texture: WGPUBackend.Texture, descriptor: WGPUTextureViewDescriptor, format: WGPUTextureFormat,
    ): WGPUBackend.TextureView {
        verb("makeTextureView", texture)
        return make("view")
    }

    override fun makeSampler(descriptor: WGPUSamplerDescriptor): WGPUBackend.Sampler {
        verb("makeSampler")
        return make("sampler")
    }

    override fun makeShaderModule(
        descriptor: WGPUShaderModuleDescriptor, fieldPath: (String) -> String?,
    ): WGPUShaderModuleCreation {
        verb("makeShaderModule")
        return WGPUShaderModuleCreation(make("module"))
    }

    override fun compilationMessages(module: WGPUBackend.ShaderModule): List<WGPUCompilationMessage> {
        verb("compilationMessages", module)
        return emptyList()
    }

    override fun makeBindGroupLayout(entries: List<WGPUBindGroupLayoutEntry>): WGPUBackend.BindGroupLayout {
        verb("makeBindGroupLayout")
        return make("bindGroupLayout")
    }

    override fun makePipelineLayout(groups: List<WGPUBackend.BindGroupLayout>): WGPUBackend.PipelineLayout {
        verb("makePipelineLayout", *groups.toTypedArray())
        return make("pipelineLayout")
    }

    override fun makeBindGroup(
        layout: WGPUBackend.BindGroupLayout, entries: List<WGPUResolvedBindGroupEntry>,
    ): WGPUBackend.BindGroup {
        verb("makeBindGroup", layout)
        return make("bindGroup")
    }

    override fun makeQuerySet(descriptor: WGPUQuerySetDescriptor): WGPUBackend.QuerySet {
        verb("makeQuerySet")
        return make("querySet")
    }

    override fun makeRenderPipeline(
        descriptor: WGPURenderPipelineDescriptor,
        vertexModule: WGPUBackend.ShaderModule, fragmentModule: WGPUBackend.ShaderModule?,
        layout: WGPUResolvedPipelineLayout, fieldPath: (String) -> String?,
    ): WGPURenderPipelineCreation {
        verb("makeRenderPipeline", vertexModule, fragmentModule)
        return WGPURenderPipelineCreation(make("renderPipeline"), renderPipelineInfo)
    }

    override fun makeComputePipeline(
        descriptor: WGPUComputePipelineDescriptor,
        module: WGPUBackend.ShaderModule,
        layout: WGPUResolvedPipelineLayout, fieldPath: (String) -> String?,
    ): WGPUComputePipelineCreation {
        verb("makeComputePipeline", module)
        return WGPUComputePipelineCreation(make("computePipeline"), computePipelineInfo)
    }

    override fun bindGroupLayout(pipeline: WGPUResolvedPipeline, index: Long): WGPUBindGroupLayoutCreation? {
        verb("bindGroupLayout")
        return if (index == 0L) WGPUBindGroupLayoutCreation(make("bindGroupLayout"), null) else null
    }

    override fun makeRenderBundle(
        descriptor: WGPURenderBundleDescriptor, commands: List<WGPUCommand>, resolver: WGPUBundleResolver,
    ): WGPUBackend.RenderBundle {
        verb("makeRenderBundle")
        return make("bundle")
    }

    // --- Surfaces --------------------------------------------------------------------------------

    override fun makeSurface(identifier: String, platformSurface: Any, width: Long, height: Long): WGPUSurfaceCreation {
        verb("makeSurface")
        val surface = make("surface")
        surface.identifier = identifier
        surface.platformSurface = platformSurface
        surface.width = width
        surface.height = height
        return WGPUSurfaceCreation(surface, pacesFrames = true)
    }

    override fun makeOffscreenSurface(identifier: String, width: Long, height: Long): WGPUSurfaceCreation {
        verb("makeOffscreenSurface")
        val surface = make("surface")
        surface.identifier = identifier
        surface.width = width
        surface.height = height
        return WGPUSurfaceCreation(surface, pacesFrames = false)
    }

    override fun configureSurface(surface: WGPUBackend.Surface, configuration: WGPUCanvasConfiguration) {
        // Recorded before the injected failure: a real configure can take effect and still report.
        (surface as FakeObject).configurations += configuration
        verb("configureSurface", surface)
    }

    override fun resizeSurface(surface: WGPUBackend.Surface, width: Long, height: Long) {
        verb("resizeSurface", surface)
        (surface as FakeObject).width = width
        surface.height = height
    }

    override fun surfaceReport(surface: WGPUBackend.Surface): WGPUSurfaceReport {
        verb("surfaceReport", surface)
        val fake = surface as FakeObject
        val format = fake.configurations.lastOrNull()?.format ?: WGPUTextureFormat.Bgra8unorm
        return WGPUSurfaceReport(fake.width, fake.height, format)
    }

    override fun acquireFrameTexture(surface: WGPUBackend.Surface): WGPUAcquiredSurfaceTexture? {
        verb("acquireFrameTexture", surface)
        val fake = surface as FakeObject
        if (fake.width == 0L || fake.height == 0L) return null
        val identifier = fake.identifier ?: "?"
        val texture = acquired[identifier]?.takeIf { reuseFrameTexture } ?: make("frameTexture")
        acquired[identifier] = texture
        val format = fake.configurations.lastOrNull()?.format ?: WGPUTextureFormat.Bgra8unorm
        return WGPUAcquiredSurfaceTexture(texture, format, fake.width, fake.height)
    }

    override fun readPixels(surface: WGPUBackend.Surface, identifier: String): WGPUPixelReadback {
        verb("readPixels", surface)
        val fake = surface as FakeObject
        return WGPUPixelReadback(
            ByteArray((fake.width * fake.height * 4).toInt()), WGPUTextureFormat.Rgba8unorm,
            fake.width, fake.height, fake.width * 4,
        )
    }

    // --- Passes ----------------------------------------------------------------------------------

    override fun beginRenderPass(pass: WGPUResolvedRenderPass) {
        verb(
            "beginRenderPass",
            *pass.colorAttachments.map { it.view }.toTypedArray(),
            *pass.colorAttachments.map { it.resolveTarget }.toTypedArray(),
            pass.depthStencil?.view, pass.occlusionQuerySet, pass.timestampWrites?.querySet,
        )
        pendingWork = true
    }

    override fun beginComputePass(pass: WGPUResolvedComputePass) {
        verb("beginComputePass", pass.timestampWrites?.querySet)
        pendingWork = true
    }

    override fun endPass() = verb("endPass")

    override fun setRenderPipeline(pipeline: WGPUBackend.RenderPipeline) = verb("setRenderPipeline", pipeline)

    override fun setComputePipeline(pipeline: WGPUBackend.ComputePipeline) = verb("setComputePipeline", pipeline)

    override fun applyBindGroup(group: WGPUBackend.BindGroup, index: Long, dynamicOffsets: List<Long>) =
        verb("applyBindGroup", group)

    override fun applyVertexBuffer(buffer: WGPUBackend.Buffer, offset: Long, slot: Long) =
        verb("applyVertexBuffer", buffer)

    override fun setViewport(command: WGPUSetViewportCommand) = verb("setViewport")

    override fun setScissorRect(command: WGPUSetScissorRectCommand) = verb("setScissorRect")

    override fun setBlendConstant(color: WGPUColor) = verb("setBlendConstant")

    override fun setStencilReference(reference: Long) = verb("setStencilReference")

    override fun beginOcclusionQuery(index: Long) = verb("beginOcclusionQuery")

    override fun endOcclusionQuery(index: Long) = verb("endOcclusionQuery")

    override fun executeBundles(bundles: List<WGPUBackend.RenderBundle>) =
        verb("executeBundles", *bundles.toTypedArray())

    override fun pushDebugGroup(label: String, scope: WGPUDebugScope) = verb("pushDebugGroup")

    override fun popDebugGroup(scope: WGPUDebugScope) = verb("popDebugGroup")

    override fun popFrameDebugGroups(count: Int) = verb("popFrameDebugGroups")

    override fun insertDebugMarker(label: String, scope: WGPUDebugScope) = verb("insertDebugMarker")

    // --- Draw / dispatch -------------------------------------------------------------------------

    override fun draw(command: WGPUDrawCommand) = verb("draw")

    override fun drawIndexed(command: WGPUDrawIndexedCommand, index: WGPUResolvedIndexBinding) =
        verb("drawIndexed", index.buffer)

    override fun drawIndirect(buffer: WGPUBackend.Buffer, offset: Long) = verb("drawIndirect", buffer)

    override fun drawIndexedIndirect(buffer: WGPUBackend.Buffer, offset: Long, index: WGPUResolvedIndexBinding) =
        verb("drawIndexedIndirect", buffer, index.buffer)

    override fun dispatchWorkgroups(command: WGPUDispatchWorkgroupsCommand) = verb("dispatchWorkgroups")

    override fun dispatchWorkgroupsIndirect(buffer: WGPUBackend.Buffer, offset: Long) =
        verb("dispatchWorkgroupsIndirect", buffer)

    // --- Copies ----------------------------------------------------------------------------------

    override fun copyBufferToBuffer(
        source: WGPUBackend.Buffer, sourceOffset: Long,
        destination: WGPUBackend.Buffer, destinationOffset: Long, size: Long,
    ) {
        verb("copyBufferToBuffer", source, destination)
        pendingWork = true
    }

    override fun clearBuffer(buffer: WGPUBackend.Buffer, offset: Long, size: Long) {
        verb("clearBuffer", buffer)
        pendingWork = true
    }

    override fun copyTextureToBuffer(
        texture: WGPUBackend.Texture, slice: Long, mipLevel: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
        buffer: WGPUBackend.Buffer, offset: Long, bytesPerRow: Long, bytesPerImage: Long,
    ) {
        verb("copyTextureToBuffer", texture, buffer)
        pendingWork = true
    }

    override fun copyBufferToTexture(
        buffer: WGPUBackend.Buffer, offset: Long, bytesPerRow: Long, bytesPerImage: Long,
        texture: WGPUBackend.Texture, slice: Long, mipLevel: Long, origin: WGPUOrigin3D, size: WGPUExtent3D,
    ) {
        verb("copyBufferToTexture", buffer, texture)
        pendingWork = true
    }

    override fun copyTextureToTexture(
        source: WGPUBackend.Texture, sourceSlice: Long, sourceMipLevel: Long, sourceOrigin: WGPUOrigin3D,
        destination: WGPUBackend.Texture, destinationSlice: Long, destinationMipLevel: Long,
        destinationOrigin: WGPUOrigin3D, size: WGPUExtent3D,
    ) {
        verb("copyTextureToTexture", source, destination)
        pendingWork = true
    }

    override fun resolveQuerySet(
        querySet: WGPUBackend.QuerySet, first: Long, count: Long,
        destination: WGPUBackend.Buffer, destinationOffset: Long,
    ) {
        verb("resolveQuerySet", querySet, destination)
        pendingWork = true
    }
}
