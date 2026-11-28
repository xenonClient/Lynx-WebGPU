package org.lynxwebgpu.android.dawn

import android.graphics.PixelFormat
import android.media.ImageReader
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.webgpu.CompositeAlphaMode
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeNoException
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.core.WGPUBackend
import org.lynxwebgpu.core.WGPUBindGroupLayoutEntry
import org.lynxwebgpu.core.WGPUBindingLayout
import org.lynxwebgpu.core.WGPUBufferBindingLayout
import org.lynxwebgpu.core.WGPUBufferDescriptor
import org.lynxwebgpu.core.WGPUBufferUsage
import org.lynxwebgpu.core.WGPUBundleResolver
import org.lynxwebgpu.core.WGPUCanvasAlphaMode
import org.lynxwebgpu.core.WGPUCanvasConfiguration
import org.lynxwebgpu.core.WGPUColor
import org.lynxwebgpu.core.WGPUCommand
import org.lynxwebgpu.core.WGPUComputePipelineDescriptor
import org.lynxwebgpu.core.WGPUDebugScope
import org.lynxwebgpu.core.WGPUDispatchWorkgroupsCommand
import org.lynxwebgpu.core.WGPUDrawCommand
import org.lynxwebgpu.core.WGPUDrawIndexedCommand
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUExtent3D
import org.lynxwebgpu.core.WGPUFloat4
import org.lynxwebgpu.core.WGPUIndexFormat
import org.lynxwebgpu.core.WGPULoadOp
import org.lynxwebgpu.core.WGPUOrigin3D
import org.lynxwebgpu.core.WGPUQuerySetDescriptor
import org.lynxwebgpu.core.WGPURenderBundleDescriptor
import org.lynxwebgpu.core.WGPURenderPipelineDescriptor
import org.lynxwebgpu.core.WGPUResolvedBindGroupEntry
import org.lynxwebgpu.core.WGPUResolvedComputePass
import org.lynxwebgpu.core.WGPUResolvedIndexBinding
import org.lynxwebgpu.core.WGPUResolvedPipeline
import org.lynxwebgpu.core.WGPUResolvedPipelineLayout
import org.lynxwebgpu.core.WGPUResolvedRenderPass
import org.lynxwebgpu.core.WGPUResult
import org.lynxwebgpu.core.WGPUSamplerDescriptor
import org.lynxwebgpu.core.WGPUSetScissorRectCommand
import org.lynxwebgpu.core.WGPUSetViewportCommand
import org.lynxwebgpu.core.WGPUShaderLanguage
import org.lynxwebgpu.core.WGPUShaderModuleDescriptor
import org.lynxwebgpu.core.WGPUShaderStage
import org.lynxwebgpu.core.WGPUStoreOp
import org.lynxwebgpu.core.WGPUTextureDescriptor
import org.lynxwebgpu.core.WGPUTextureFormat
import org.lynxwebgpu.core.WGPUTextureViewDescriptor
import org.lynxwebgpu.core.WGPUValueReader

/**
 * Drives `DawnBackend`'s verbs directly — no engine — on a device or emulator.
 *
 * What it settles is the part of the port no compiler checks: that the bindings behave the way the
 * backend assumes (errors arrive inside the failing call, completions only from the pump, bytes cross
 * JNI intact), that a value too wide for a GPU argument is refused instead of wrapped, and that every
 * object can be released — twice — without taking the process down.
 *
 * A failure here that looks like a crash (the run ends with "Process crashed") is a finding in itself:
 * it means a closed or null handle reached Dawn.
 */
@RunWith(AndroidJUnit4::class)
class DawnBackendSmokeTest {
    private lateinit var backend: DawnBackend

    @Before
    fun bringUp() {
        backend = DawnBackend()
    }

    @After
    fun tearDown() {
        // Twice on purpose — `close()` must be idempotent, like every `release()`.
        backend.close()
        backend.close()
    }

    // --- 1. Bootstrap --------------------------------------------------------------------------

    @Test
    fun adapterInfoCarriesTheRequiredKeys() {
        val info = backend.adapterInfo()
        note("adapterInfo: name=${info["name"]} backend=${info["backend"]} format=${info["preferredCanvasFormat"]}")

        val adapter = info["info"] as? Map<*, *>
        assertNotNull("info must be an object", adapter)
        for (key in listOf("vendor", "architecture", "device", "description")) {
            assertTrue("info.$key must be a string", adapter!![key] is String)
        }

        val limits = info["limits"] as? Map<*, *>
        assertNotNull("limits must be an object", limits)
        val maxTextureDimension2D = limits!!["maxTextureDimension2D"]
        assertTrue("limits use the spec spelling and carry numbers", maxTextureDimension2D is Long)
        assertTrue("maxTextureDimension2D is a real limit", (maxTextureDimension2D as Long) >= 2048)
        assertTrue("maxBufferSize is a number", limits["maxBufferSize"] is Long)

        val features = info["features"] as? List<*>
        assertNotNull("features must be an array", features)
        assertTrue("features are spec spellings", features!!.all { it is String && it == it.lowercase() })
        note("features: $features")

        val format = info["preferredCanvasFormat"] as? String
        assertNotNull("preferredCanvasFormat must be a string", format)
        assertNotNull("preferredCanvasFormat is a format Core knows", WGPUTextureFormat.fromRawValue(format!!))

        assertEquals("dawn-vulkan", info["backend"])
        assertTrue(backend.capabilities.validatesNatively)
        assertTrue(backend.capabilities.supportsNativeRenderBundles)
        assertTrue(backend.capabilities.needsEventPump)
        assertTrue(backend.capabilities.maxVertexBufferSlots >= 8)
    }

    // --- 2. Offscreen render -------------------------------------------------------------------

    @Test
    fun aTriangleDrawnOffscreenReadsBackAsPixels() {
        val surface = backend.makeOffscreenSurface("smoke", 64, 64)
        assertFalse("an offscreen surface is not paced", surface.pacesFrames)
        backend.configureSurface(surface.surface, canvasConfiguration("smoke", "rgba8unorm"))
        val module = backend.makeShaderModule(WGPUShaderModuleDescriptor(code = triangleShader)) { it }.module
        val pipeline = backend.makeRenderPipeline(
            renderPipelineDescriptor("rgba8unorm"), module, module, WGPUResolvedPipelineLayout.Auto,
        ) { it }.pipeline
        assertNoDiagnostics("creation")

        backend.beginBatch()
        val frame = backend.acquireFrameTexture(surface.surface)
        assertNotNull("a configured offscreen surface has a texture to give", frame)
        assertEquals(WGPUTextureFormat.Rgba8unorm, frame!!.format)
        assertEquals(64L, frame.width)
        val view = backend.makeTextureView(frame.texture, viewDescriptor(), frame.format)
        backend.beginRenderPass(clearPass(view, WGPUColor(0.0, 0.0, 1.0, 1.0)))
        backend.setRenderPipeline(pipeline)
        backend.draw(drawCommand(3))
        backend.endPass()
        backend.endPass()   // must be safe to call repeatedly
        assertNoDiagnostics("encoding")
        assertTrue("an encoded pass is pending work", backend.hasPendingWork)

        var completed = false
        var completionError: WGPUError? = null
        backend.submit(present = true) { error ->
            completionError = error
            completed = true
        }
        assertFalse("submit clears the pending work", backend.hasPendingWork)
        assertFalse("the completion comes from the pump, never from inside submit", completed)
        assertTrue("onSubmittedWorkDone never arrived", pumpUntil { completed })
        assertNull("GPU work finished cleanly", completionError)
        assertEquals("the batch raised no late diagnostics", emptyList<WGPUError>(), backend.collectBatchDiagnostics())

        val pixels = backend.readPixels(surface.surface, "smoke")
        assertEquals(WGPUTextureFormat.Rgba8unorm, pixels.format)
        assertEquals(64L, pixels.width)
        assertEquals(64L, pixels.height)
        assertEquals("the triangle covers the center", WGPUFloat4(1f, 0f, 0f, 1f), pixels.rgba(32, 32))
        assertEquals("the clear colour shows in the corner", WGPUFloat4(0f, 0f, 1f, 1f), pixels.rgba(1, 1))

        releaseTwice(view, frame.texture, pipeline, module, surface.surface)
        assertNoDiagnostics("release")
    }

    @Test
    fun aRenderBundleExecutesNatively() {
        val surface = backend.makeOffscreenSurface("bundle", 32, 32)
        backend.configureSurface(surface.surface, canvasConfiguration("bundle", "rgba8unorm"))
        val module = backend.makeShaderModule(WGPUShaderModuleDescriptor(code = triangleShader)) { it }.module
        val pipeline = backend.makeRenderPipeline(
            renderPipelineDescriptor("rgba8unorm"), module, module, WGPUResolvedPipelineLayout.Auto,
        ) { it }.pipeline
        val bundle = backend.makeRenderBundle(
            WGPURenderBundleDescriptor(reader("colorFormats" to listOf("rgba8unorm"))),
            listOf(
                WGPUCommand.decode(reader("op" to "setPipeline", "pipeline" to 7)),
                WGPUCommand.decode(reader("op" to "draw", "vertexCount" to 3)),
            ),
            WGPUBundleResolver(
                renderPipeline = { _, _ -> pipeline },
                bindGroup = { _, _ -> throw AssertionError("no bind group in this bundle") },
                buffer = { _, _ -> throw AssertionError("no buffer in this bundle") },
            ),
        )
        assertNoDiagnostics("bundle creation")

        backend.beginBatch()
        val frame = backend.acquireFrameTexture(surface.surface)!!
        val view = backend.makeTextureView(frame.texture, viewDescriptor(), frame.format)
        backend.beginRenderPass(clearPass(view, WGPUColor(0.0, 1.0, 0.0, 1.0)))
        backend.executeBundles(listOf(bundle))
        backend.endPass()
        var completed = false
        backend.submit(present = true) { completed = true }
        assertTrue(pumpUntil { completed })
        assertEquals(emptyList<WGPUError>(), backend.collectBatchDiagnostics())

        val pixels = backend.readPixels(surface.surface, "bundle")
        assertEquals("the bundle's triangle covers the center", WGPUFloat4(1f, 0f, 0f, 1f), pixels.rgba(16, 16))
        assertEquals("the clear colour shows in the corner", WGPUFloat4(0f, 1f, 0f, 1f), pixels.rgba(0, 0))

        releaseTwice(bundle, view, frame.texture, pipeline, module, surface.surface)
    }

    // --- 3. Errors arrive with the command that caused them --------------------------------------

    @Test
    fun aRejectedCallIsReportedRightAfterItsVerb() {
        assertNoDiagnostics("a fresh backend")

        // MAP_READ | MAP_WRITE is refused by Dawn's validator (Core's decoder would refuse it earlier —
        // the descriptor is built directly here to get past that and reach Dawn).
        val buffer = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.MapRead or WGPUBufferUsage.MapWrite)
        )
        val afterBuffer = backend.drainImmediateDiagnostics()
        note("invalid buffer → $afterBuffer")
        assertEquals("exactly this verb's error, with no pump in between", 1, afterBuffer.size)
        assertEquals(WGPUError.Kind.Validation, afterBuffer[0].kind)
        assertTrue("Dawn's own words come through", afterBuffer[0].message.startsWith("Dawn: "))
        assertEquals("drained once, it is gone", emptyList<WGPUError>(), backend.drainImmediateDiagnostics())

        // A module that does not parse is still created (spec) — the diagnostic rides the same channel.
        val module = backend.makeShaderModule(WGPUShaderModuleDescriptor(code = "this is not wgsl")) { it }
        assertNull("a compile error is not thrown and not a creation failure", module.failure)
        val afterModule = backend.drainImmediateDiagnostics()
        assertTrue("the compile error is filed with this verb", afterModule.isNotEmpty())
        assertTrue(afterModule.all { it.kind == WGPUError.Kind.Validation })
        assertEquals(emptyList<WGPUError>(), backend.drainImmediateDiagnostics())

        val messages = backend.compilationMessages(module.module)
        note("compilationMessages → ${messages.map { "${it.type}@${it.lineNum}:${it.linePos} ${it.message}" }}")
        assertTrue("getCompilationInfo reports the same failure", messages.any { it.type == "error" })
        assertTrue("with a source position", messages.first { it.type == "error" }.lineNum >= 1)

        // Using the invalid buffer echoes the root error — and is recognised as an echo.
        val layout = backend.makeBindGroupLayout(listOf(uniformEntry()))
        assertNoDiagnostics("a valid layout")
        val group = backend.makeBindGroup(
            layout,
            listOf(
                WGPUResolvedBindGroupEntry(
                    binding = 0, layoutEntry = null,
                    resource = WGPUResolvedBindGroupEntry.Resource.Buffer(buffer, offset = 0, boundSize = 16),
                )
            ),
        )
        val echoes = backend.drainImmediateDiagnostics()
        assertTrue("using an invalid object is an error too", echoes.isNotEmpty())
        assertTrue("…and reads as a cascade of the first", echoes.all { backend.isCascadingEcho(it) })
        assertFalse("a root error is not an echo", backend.isCascadingEcho(afterBuffer[0]))

        releaseTwice(group, layout, module.module, buffer)
        assertNoDiagnostics("release")
    }

    // --- 4. Bytes cross JNI intact -------------------------------------------------------------

    @Test
    fun bufferContentsRoundTrip() {
        val bytes = ByteArray(16) { (it * 7 + 1).toByte() }

        // COPY_SRC: readBuffer goes through a staging copy.
        val copied = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc)
        )
        backend.writeBuffer(copied, 0, bytes)
        var delivered: WGPUResult<ByteArray>? = null
        backend.readBuffer(copied, 0, 16) { delivered = it }
        assertNull("delivery comes from the pump, never from inside readBuffer", delivered)
        assertTrue("readBuffer never delivered", pumpUntil { delivered != null })
        assertArrayEquals(bytes, delivered.bytes())

        // A range that is not aligned to 4 at either end — the staging copy is widened, the answer is not.
        delivered = null
        backend.readBuffer(copied, 4, 5) { delivered = it }
        assertTrue(pumpUntil { delivered != null })
        assertArrayEquals(bytes.copyOfRange(4, 9), delivered.bytes())
        delivered = null
        backend.readBuffer(copied, 3, 6) { delivered = it }
        assertTrue(pumpUntil { delivered != null })
        assertArrayEquals(bytes.copyOfRange(3, 9), delivered.bytes())
        delivered = null
        backend.readBuffer(copied, 0, -1) { delivered = it }
        assertTrue("a negative range is refused on the spot", delivered is WGPUResult.Failure)

        // A write at an offset, with a scratch buffer that is far larger than the data.
        backend.writeBuffer(copied, 8, byteArrayOf(-1, -2, -3, -4))
        delivered = null
        backend.readBuffer(copied, 0, 16) { delivered = it }
        assertTrue(pumpUntil { delivered != null })
        val patched = bytes.copyOf().also { byteArrayOf(-1, -2, -3, -4).copyInto(it, 8) }
        assertArrayEquals("only the four bytes written changed", patched, delivered.bytes())

        // MAP_READ: readBuffer maps the buffer itself — an unaligned sub-range included.
        val mappable = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.MapRead)
        )
        backend.writeBuffer(mappable, 0, bytes)
        delivered = null
        backend.readBuffer(mappable, 3, 6) { delivered = it }
        assertTrue(pumpUntil { delivered != null })
        assertArrayEquals(bytes.copyOfRange(3, 9), delivered.bytes())

        // Initial data shorter than the buffer and not a multiple of 4 must not be dropped.
        val seeded = backend.makeBuffer(
            WGPUBufferDescriptor(
                size = 8, usage = WGPUBufferUsage.CopySrc, initialData = byteArrayOf(9, 8, 7, 6, 5, 4),
            )
        )
        delivered = null
        backend.readBuffer(seeded, 0, 8) { delivered = it }
        assertTrue(pumpUntil { delivered != null })
        assertArrayEquals(byteArrayOf(9, 8, 7, 6, 5, 4, 0, 0), delivered.bytes())

        // Out of range is a failure delivered, not an exception and not a crash.
        delivered = null
        backend.readBuffer(mappable, 12, 8) { delivered = it }
        assertTrue(pumpUntil { delivered != null })
        assertTrue("reading past the end fails cleanly", delivered is WGPUResult.Failure)

        assertNoDiagnostics("valid reads and writes")
        releaseTwice(copied, mappable, seeded)
    }

    /**
     * The last `size % 4` bytes of a buffer whose size is not a multiple of 4 are out of Dawn's reach
     * (a limit — see `DawnBackend.readBuffer`). A range that needs them is refused by name, not
     * answered with zeros, and nothing Dawn would reject is sent to it; the rest of the buffer reads.
     */
    @Test
    fun theUnreachableTailOfAnUnalignedBufferIsRefusedNotZeroed() {
        val usages = listOf(
            WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc,   // read through a staging copy
            WGPUBufferUsage.CopyDst or WGPUBufferUsage.MapRead,   // mapped itself
        )
        val buffers = usages.map { usage ->
            val buffer = backend.makeBuffer(WGPUBufferDescriptor(size = 6, usage = usage))
            backend.writeBuffer(buffer, 0, byteArrayOf(9, 8, 7, 6))

            var delivered: WGPUResult<ByteArray>? = null
            backend.readBuffer(buffer, 0, 6) { delivered = it }
            val refusal = delivered as? WGPUResult.Failure
            assertNotNull("a read that needs the tail is refused on the spot — got $delivered", refusal)
            assertTrue(refusal!!.error.message, refusal.error.message.contains("not a multiple of 4"))

            assertArrayEquals("the part Dawn can reach still reads", byteArrayOf(8, 7, 6), read(buffer, 1, 3))

            // An empty range has nothing to fetch — even one that starts inside the tail.
            delivered = null
            backend.readBuffer(buffer, 6, 0) { delivered = it }
            assertArrayEquals(ByteArray(0), delivered.bytes())
            buffer
        }
        assertNoDiagnostics("reads around an unaligned tail")
        releaseTwice(*buffers.toTypedArray())
    }

    @Test
    fun aWriteMappingIsWrittenBackAtUnmap() {
        val buffer = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.MapWrite or WGPUBufferUsage.CopySrc)
        )
        var mapped: WGPUResult<ByteArray>? = null
        backend.mapBufferForWrite(buffer, 0, 16) { mapped = it }
        assertNull("the mapping resolves from the pump", mapped)
        assertTrue(pumpUntil { mapped != null })
        assertArrayEquals("a new buffer maps as zeros", ByteArray(16), mapped.bytes())

        val written = ByteArray(16) { (0x40 + it).toByte() }
        backend.writeMappedBuffer(buffer, 0, written)
        backend.unmapBuffer(buffer)
        assertNoDiagnostics("map → write → unmap")

        var readBack: WGPUResult<ByteArray>? = null
        backend.readBuffer(buffer, 0, 16) { readBack = it }
        assertTrue(pumpUntil { readBack != null })
        assertArrayEquals(written, readBack.bytes())

        // Unmapping while the map is still pending aborts it: the failure is delivered — by the pump —
        // and the buffer is usable again afterwards.
        var aborted: WGPUResult<ByteArray>? = null
        backend.mapBufferForWrite(buffer, 0, 16) { aborted = it }
        backend.unmapBuffer(buffer)
        assertNull("an aborted map is not delivered from inside unmapBuffer", aborted)
        assertTrue(pumpUntil { aborted != null })
        assertTrue("the aborted mapping reports failure", aborted is WGPUResult.Failure)
        val notMapped = assertThrows(WGPUError::class.java) { backend.writeMappedBuffer(buffer, 0, written) }
        assertEquals(WGPUError.Kind.Backend, notMapped.kind)

        // Releasing a buffer whose map is pending must deliver too, and must not touch the buffer.
        var orphaned: WGPUResult<ByteArray>? = null
        backend.mapBufferForWrite(buffer, 0, 16) { orphaned = it }
        releaseTwice(buffer)
        assertTrue(pumpUntil { orphaned != null })
        assertTrue(orphaned is WGPUResult.Failure)
        backend.drainImmediateDiagnostics()
    }

    // --- The values a port gets silently wrong: sentinels, masks, read-only attachments -------------

    /**
     * One frame through the verbs whose arguments have an "undefined" or all-ones form — a depth/stencil
     * pipeline (masks of 2^32 − 1), an indexed draw from real buffers (`WHOLE_SIZE` bindings), a second
     * pass with the depth/stencil attachment read-only (load/store ops `Undefined`), an occlusion query,
     * and the encoder copies. Dawn's validator is the judge: a wrong sentinel shows up as a diagnostic.
     */
    @Test
    fun depthStencilIndexedDrawingQueriesAndCopies() {
        val size = 32L
        val surface = backend.makeOffscreenSurface("depth", size, size).surface
        backend.configureSurface(surface, canvasConfiguration("depth", "rgba8unorm"))
        val module = backend.makeShaderModule(
            WGPUShaderModuleDescriptor(
                code = """
                    @vertex fn vs(@location(0) p: vec2f) -> @builtin(position) vec4f { return vec4f(p, 0.5, 1.0); }
                    @fragment fn green() -> @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }
                    @fragment fn red() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
                """.trimIndent()
            )
        ) { it }.module

        fun pipeline(fragment: String, depthWrite: Boolean, compare: String) = backend.makeRenderPipeline(
            WGPURenderPipelineDescriptor(
                reader(
                    "layout" to "auto",
                    "vertex" to mapOf(
                        "module" to 1,
                        "buffers" to listOf(
                            mapOf(
                                "arrayStride" to 8,
                                "attributes" to listOf(
                                    mapOf("format" to "float32x2", "offset" to 0, "shaderLocation" to 0)
                                ),
                            )
                        ),
                    ),
                    "fragment" to mapOf(
                        "module" to 1, "entryPoint" to fragment, "targets" to listOf(mapOf("format" to "rgba8unorm")),
                    ),
                    "depthStencil" to mapOf(
                        "format" to "depth24plus-stencil8",
                        "depthWriteEnabled" to depthWrite,
                        "depthCompare" to compare,
                    ),
                )
            ),
            module, module, WGPUResolvedPipelineLayout.Auto,
        ) { it }.pipeline
        val writing = pipeline("green", depthWrite = true, compare = "less")
        val reading = pipeline("red", depthWrite = false, compare = "less-equal")

        // A quad over the middle half of the target, as two indexed triangles.
        val vertices = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN).apply {
            for (value in floatArrayOf(-0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f)) putFloat(value)
        }.array()
        val indices = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN).apply {
            for (index in shortArrayOf(0, 1, 2, 2, 1, 3)) putShort(index)
        }.array()
        val vertexBuffer = backend.makeBuffer(
            WGPUBufferDescriptor(
                size = 32, usage = WGPUBufferUsage.Vertex or WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc,
            )
        )
        backend.writeBuffer(vertexBuffer, 0, vertices)
        val indexBuffer = backend.makeBuffer(
            WGPUBufferDescriptor(size = 12, usage = WGPUBufferUsage.Index, initialData = indices)
        )
        val indexBinding = WGPUResolvedIndexBinding(
            indexBuffer, offset = 0, format = WGPUIndexFormat.Uint16, stride = 2,
        )
        val depthTexture = backend.makeTexture(
            WGPUTextureDescriptor(
                reader("size" to listOf(size, size), "format" to "depth24plus-stencil8", "usage" to 0x10)
            )
        )
        val depthView = backend.makeTextureView(depthTexture, viewDescriptor(), WGPUTextureFormat.Depth24plusStencil8)
        val querySet = backend.makeQuerySet(WGPUQuerySetDescriptor(reader("type" to "occlusion", "count" to 1)))
        val resolved = backend.makeBuffer(
            WGPUBufferDescriptor(size = 8, usage = WGPUBufferUsage.QueryResolve or WGPUBufferUsage.CopySrc)
        )
        val texels = backend.makeBuffer(
            WGPUBufferDescriptor(size = 256 * size, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc)
        )
        val scratch = backend.makeBuffer(
            WGPUBufferDescriptor(
                size = 16, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc,
                initialData = ByteArray(16) { 0x55 },
            )
        )
        assertNoDiagnostics("creation")

        backend.beginBatch()
        val frame = backend.acquireFrameTexture(surface)!!
        val colorView = backend.makeTextureView(frame.texture, viewDescriptor(), frame.format)
        backend.pushDebugGroup("frame", WGPUDebugScope.Frame)

        // Pass 1 — writes depth, counts the samples that pass.
        backend.beginRenderPass(
            WGPUResolvedRenderPass(
                label = "write depth",
                colorAttachments = listOf(
                    WGPUResolvedRenderPass.ColorAttachment(
                        view = colorView, resolveTarget = null,
                        loadOp = WGPULoadOp.Clear, storeOp = WGPUStoreOp.Store, clearValue = WGPUColor.black,
                    )
                ),
                depthStencil = WGPUResolvedRenderPass.DepthStencilAttachment(
                    view = depthView, format = WGPUTextureFormat.Depth24plusStencil8,
                    depthLoadOp = WGPULoadOp.Clear, depthStoreOp = WGPUStoreOp.Store, depthClearValue = 1.0,
                    stencilLoadOp = WGPULoadOp.Clear, stencilStoreOp = WGPUStoreOp.Store, stencilClearValue = 0,
                    depthReadOnly = false, stencilReadOnly = false,
                ),
                occlusionQuerySet = querySet,
                timestampWrites = null,
            )
        )
        backend.setRenderPipeline(writing)
        backend.applyVertexBuffer(vertexBuffer, offset = 0, slot = 0)
        backend.setViewport(WGPUSetViewportCommand(reader("width" to size, "height" to size)))
        backend.setScissorRect(WGPUSetScissorRectCommand(reader("width" to size, "height" to size)))
        backend.setBlendConstant(WGPUColor(0.25, 0.5, 0.75, 1.0))
        backend.setStencilReference(0xFFFF_FFFFL)
        backend.insertDebugMarker("quad", WGPUDebugScope.Pass)
        backend.beginOcclusionQuery(0)
        backend.drawIndexed(WGPUDrawIndexedCommand(reader("indexCount" to 6)), indexBinding)
        backend.endOcclusionQuery(0)
        backend.endPass()
        assertNoDiagnostics("the depth-writing pass")

        // Pass 2 — the same attachment, read-only: its ops must go down as Undefined.
        backend.beginRenderPass(
            WGPUResolvedRenderPass(
                label = "read depth",
                colorAttachments = listOf(
                    WGPUResolvedRenderPass.ColorAttachment(
                        view = colorView, resolveTarget = null,
                        loadOp = WGPULoadOp.Load, storeOp = WGPUStoreOp.Store, clearValue = WGPUColor.black,
                    )
                ),
                depthStencil = WGPUResolvedRenderPass.DepthStencilAttachment(
                    view = depthView, format = WGPUTextureFormat.Depth24plusStencil8,
                    depthLoadOp = null, depthStoreOp = null, depthClearValue = 1.0,
                    stencilLoadOp = null, stencilStoreOp = null, stencilClearValue = 0,
                    depthReadOnly = true, stencilReadOnly = true,
                ),
                occlusionQuerySet = null,
                timestampWrites = null,
            )
        )
        backend.setRenderPipeline(reading)
        backend.applyVertexBuffer(vertexBuffer, offset = 0, slot = 0)
        backend.drawIndexed(WGPUDrawIndexedCommand(reader("indexCount" to 6)), indexBinding)
        backend.endPass()
        assertNoDiagnostics("the read-only depth pass")

        // The engine lets a negative count through; the range-checked conversion is what refuses it.
        val negativeCount = assertThrows(WGPUError::class.java) {
            backend.resolveQuerySet(querySet, first = 0, count = -1, destination = resolved, destinationOffset = 0)
        }
        assertEquals(WGPUError.Kind.Validation, negativeCount.kind)
        backend.resolveQuerySet(querySet, first = 0, count = 1, destination = resolved, destinationOffset = 0)
        backend.copyTextureToBuffer(
            frame.texture, slice = 0, mipLevel = 0, origin = WGPUOrigin3D(), size = WGPUExtent3D(size, size),
            buffer = texels, offset = 0, bytesPerRow = 256, bytesPerImage = 256 * size,
        )
        backend.clearBuffer(scratch, offset = 4, size = 4)
        backend.copyBufferToBuffer(vertexBuffer, 0, scratch, 8, 8)
        backend.popDebugGroup(WGPUDebugScope.Frame)
        assertNoDiagnostics("the copies")

        var completed = false
        backend.submit(present = true) { completed = true }
        assertTrue(pumpUntil { completed })
        assertEquals(
            "a wrong sentinel would be a diagnostic", emptyList<WGPUError>(), backend.collectBatchDiagnostics(),
        )

        val pixels = backend.readPixels(surface, "depth")
        assertEquals("the second pass passed the depth test", WGPUFloat4(1f, 0f, 0f, 1f), pixels.rgba(16, 16))
        assertEquals("outside the quad stays clear", WGPUFloat4(0f, 0f, 0f, 1f), pixels.rgba(1, 1))

        val copiedTexels = read(texels, 0, 256 * size)
        val center = (16 * 256 + 16 * 4).let { base -> (0 until 4).map { copiedTexels[base + it].toInt() and 0xFF } }
        assertEquals("copyTextureToBuffer saw the same picture", listOf(255, 0, 0, 255), center)

        val samples = ByteBuffer.wrap(read(resolved, 0, 8)).order(ByteOrder.LITTLE_ENDIAN).long
        assertEquals("the occlusion query counted the quad's samples", 16L * 16L, samples)

        val patched = read(scratch, 0, 16)
        assertArrayEquals("untouched", ByteArray(4) { 0x55 }, patched.copyOfRange(0, 4))
        assertArrayEquals("clearBuffer zeroed its range", ByteArray(4), patched.copyOfRange(4, 8))
        assertArrayEquals(
            "copyBufferToBuffer landed at its offset", vertices.copyOfRange(0, 8), patched.copyOfRange(8, 16),
        )

        releaseTwice(
            colorView, frame.texture, scratch, texels, resolved, querySet, depthView, depthTexture,
            indexBuffer, vertexBuffer, reading, writing, module, surface,
        )
        assertNoDiagnostics("release")
    }

    @Test
    fun aComputePassWritesAStorageBuffer() {
        val module = backend.makeShaderModule(
            WGPUShaderModuleDescriptor(
                code = """
                    @group(0) @binding(0) var<storage, read_write> data: array<u32>;
                    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
                        data[id.x] = id.x * 2u + 1u;
                    }
                """.trimIndent()
            )
        ) { it }.module
        val pipeline = backend.makeComputePipeline(
            WGPUComputePipelineDescriptor(reader("layout" to "auto", "compute" to mapOf("module" to 1))),
            module, WGPUResolvedPipelineLayout.Auto,
        ) { it }.pipeline
        val layout = backend.bindGroupLayout(WGPUResolvedPipeline.Compute(pipeline), 0)!!.layout
        val storage = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.Storage or WGPUBufferUsage.CopySrc)
        )
        val group = backend.makeBindGroup(
            layout,
            listOf(
                WGPUResolvedBindGroupEntry(
                    binding = 0, layoutEntry = null,
                    resource = WGPUResolvedBindGroupEntry.Resource.Buffer(storage, offset = 0, boundSize = 16),
                )
            ),
        )
        assertNoDiagnostics("creation")

        backend.beginBatch()
        backend.beginComputePass(WGPUResolvedComputePass(label = "fill", timestampWrites = null))
        backend.setComputePipeline(pipeline)
        backend.applyBindGroup(group, index = 0, dynamicOffsets = emptyList())
        backend.pushDebugGroup("dispatch", WGPUDebugScope.Pass)
        backend.dispatchWorkgroups(WGPUDispatchWorkgroupsCommand(reader("x" to 4)))
        backend.popDebugGroup(WGPUDebugScope.Pass)
        backend.endPass()
        var completed = false
        backend.submit(present = false) { completed = true }
        assertTrue(pumpUntil { completed })
        assertEquals(emptyList<WGPUError>(), backend.collectBatchDiagnostics())

        val words = ByteBuffer.wrap(read(storage, 0, 16)).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer()
        assertEquals(listOf(1, 3, 5, 7), (0 until 4).map { words.get(it) })

        releaseTwice(group, storage, layout, pipeline, module)
        assertNoDiagnostics("release")
    }

    // --- Nothing the engine is waiting on is left hanging ----------------------------------------

    /**
     * A `reset()` or `close()` may be the last thing that happens to a backend — nothing pumps
     * afterwards. Every closure still waiting on the GPU has to be completed right there, and exactly
     * once: the Dawn callback that arrives later must not call it again.
     */
    @Test
    fun resetAndCloseCompleteWhatIsStillWaiting() {
        val readable = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc)
        )
        val mappable = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.MapRead)
        )
        val writable = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.MapWrite or WGPUBufferUsage.CopySrc)
        )

        val reads = ArrayList<WGPUResult<ByteArray>>()
        var submits = 0
        backend.readBuffer(readable, 0, 16) { reads.add(it) }
        backend.readBuffer(mappable, 0, 16) { reads.add(it) }
        backend.mapBufferForWrite(writable, 0, 16) { reads.add(it) }
        backend.beginBatch()
        backend.ensureSubmittableWork()
        backend.submit(present = false) { submits += 1 }
        assertEquals("nothing is delivered before a pump", 0, reads.size + submits)

        backend.reset()
        assertEquals("reset() completes every read, with no pump", 3, reads.size)
        assertTrue("…as failures", reads.all { it is WGPUResult.Failure })
        assertEquals("reset() completes the submit", 1, submits)

        // The Dawn callbacks still arrive. They must only tidy up.
        repeat(100) {
            backend.pumpEvents()
            Thread.sleep(1)
        }
        assertEquals("a late callback does not deliver a second time", 3, reads.size)
        assertEquals(1, submits)
        assertNoDiagnostics("abandoned completions")

        // The buffers are whole again: an abandoned write mapping was unmapped, a read works.
        backend.writeBuffer(readable, 0, ByteArray(16) { it.toByte() })
        assertArrayEquals(ByteArray(16) { it.toByte() }, read(readable, 0, 16))
        assertArrayEquals(ByteArray(16), read(mappable, 0, 16))
        assertThrows(WGPUError::class.java) { backend.writeMappedBuffer(writable, 0, ByteArray(16)) }
        assertNoDiagnostics("buffers after a reset")

        // close(): the same promise, on a backend of its own (the fixture's is closed in tearDown).
        val other = DawnBackend()
        val buffer = other.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.CopyDst or WGPUBufferUsage.CopySrc)
        )
        val closedReads = ArrayList<WGPUResult<ByteArray>>()
        var closedSubmits = 0
        // Enough queued GPU work that the read cannot have finished by the time close() pumps.
        other.beginBatch()
        other.ensureSubmittableWork()
        other.submit(present = false) { closedSubmits += 1 }
        other.readBuffer(buffer, 0, 16) { closedReads.add(it) }
        other.close()
        assertEquals("close() leaves no read waiting", 1, closedReads.size)
        assertEquals("close() leaves no submit waiting", 1, closedSubmits)
        other.close()
        buffer.release()   // releasing after close() is allowed: each object owns its own reference
        buffer.release()
        assertEquals(1, closedReads.size)

        releaseTwice(readable, mappable, writable)
    }

    // --- 5. msl is refused cleanly -------------------------------------------------------------

    @Test
    fun mslIsRefusedAsUnsupported() {
        val error = assertThrows(WGPUError::class.java) {
            backend.makeShaderModule(
                WGPUShaderModuleDescriptor(code = "float4 main() { return 0; }", language = WGPUShaderLanguage.Msl)
            ) { "commands[0].$it" }
        }
        assertEquals(WGPUError.Kind.Unsupported, error.kind)
        assertEquals("commands[0].language", error.path)
        assertNoDiagnostics("a refusal that never reached Dawn")
    }

    // --- 6. A value too wide for the GPU argument is refused, not wrapped -------------------------

    @Test
    fun aValueBeyondU32IsValidationNotAWrappedDraw() {
        assertEquals("2^32 − 1 crosses JNI as the bit pattern", -1, dawnU32(0xFFFF_FFFFL, "x"))
        assertEquals(Int.MIN_VALUE, dawnU32(0x8000_0000L, "x"))
        assertThrows(WGPUError::class.java) { dawnU32(0x1_0000_0000L, "x") }
        assertThrows(WGPUError::class.java) { dawnU32(-1, "x") }
        assertThrows(WGPUError::class.java) { dawnU64(-1, "x") }
        assertThrows(WGPUError::class.java) { dawnI32(0x8000_0000L, "x") }
        assertThrows(WGPUError::class.java) { dawnU16(0x1_0000L, "x") }

        val surface = backend.makeOffscreenSurface("wide", 16, 16)
        backend.configureSurface(surface.surface, canvasConfiguration("wide", "rgba8unorm"))
        val module = backend.makeShaderModule(WGPUShaderModuleDescriptor(code = triangleShader)) { it }.module
        val pipeline = backend.makeRenderPipeline(
            renderPipelineDescriptor("rgba8unorm"), module, module, WGPUResolvedPipelineLayout.Auto,
        ) { it }.pipeline
        backend.beginBatch()
        val frame = backend.acquireFrameTexture(surface.surface)!!
        val view = backend.makeTextureView(frame.texture, viewDescriptor(), frame.format)
        backend.beginRenderPass(clearPass(view, WGPUColor.black))
        backend.setRenderPipeline(pipeline)

        // 2^40 + 3 — a bare `toInt()` would draw three vertices.
        val wide = WGPUDrawCommand(reader("vertexCount" to 1_099_511_627_779.0, path = "commands[5]"))
        val error = assertThrows(WGPUError::class.java) { backend.draw(wide) }
        assertEquals(WGPUError.Kind.Validation, error.kind)
        assertTrue("the message names the field: ${error.message}", error.message.contains("commands[5].vertexCount"))
        assertTrue(error.message.contains("u32"))

        val negative = assertThrows(WGPUError::class.java) { backend.setStencilReference(-1) }
        assertEquals(WGPUError.Kind.Validation, negative.kind)
        backend.setStencilReference(0xFFFF_FFFFL)   // the largest u32 is valid, and negative as an Int

        backend.endPass()
        backend.reset()   // drops the half-built frame
        assertFalse(backend.hasPendingWork)
        releaseTwice(view, frame.texture, pipeline, module, surface.surface)
        assertNoDiagnostics("a refused value never reached Dawn")
    }

    // --- 7. Everything releases, twice ---------------------------------------------------------

    @Test
    fun everyObjectReleasesAndReleasesAgain() {
        val buffer = backend.makeBuffer(
            WGPUBufferDescriptor(size = 16, usage = WGPUBufferUsage.Uniform or WGPUBufferUsage.CopyDst)
        )
        val texture = backend.makeTexture(
            WGPUTextureDescriptor(reader("size" to listOf(4, 4), "format" to "rgba8unorm", "usage" to (0x04 or 0x02)))
        )
        backend.writeTexture(
            texture, ByteArray(8) + ByteArray(64) { it.toByte() }, dataOffset = 8,
            origin = WGPUOrigin3D(), size = WGPUExtent3D(4, 4),
            mipLevel = 0, bytesPerRow = 16, rowsPerImage = 4,
        )
        val view = backend.makeTextureView(texture, viewDescriptor(), WGPUTextureFormat.Rgba8unorm)
        val sampler = backend.makeSampler(WGPUSamplerDescriptor(reader()))
        val renderModule = backend.makeShaderModule(WGPUShaderModuleDescriptor(code = triangleShader)) { it }.module
        val computeModule = backend.makeShaderModule(
            WGPUShaderModuleDescriptor(code = "@compute @workgroup_size(1) fn main() {}")
        ) { it }.module
        val layout = backend.makeBindGroupLayout(listOf(uniformEntry()))
        val pipelineLayout = backend.makePipelineLayout(listOf(layout))
        val group = backend.makeBindGroup(
            layout,
            listOf(
                WGPUResolvedBindGroupEntry(
                    binding = 0, layoutEntry = null,
                    resource = WGPUResolvedBindGroupEntry.Resource.Buffer(buffer, offset = 0, boundSize = 16),
                )
            ),
        )
        val renderPipeline = backend.makeRenderPipeline(
            renderPipelineDescriptor("rgba8unorm"), renderModule, renderModule,
            WGPUResolvedPipelineLayout.Explicit(pipelineLayout),
        ) { it }.pipeline
        val computePipeline = backend.makeComputePipeline(
            WGPUComputePipelineDescriptor(reader("layout" to "auto", "compute" to mapOf("module" to 2))),
            computeModule, WGPUResolvedPipelineLayout.Auto,
        ) { it }.pipeline
        val derivedLayout = backend.bindGroupLayout(WGPUResolvedPipeline.Render(renderPipeline), 0)
        assertNotNull("an explicit layout has a group 0", derivedLayout)
        assertNull("a derived layout's entries are unknown", derivedLayout!!.entries)
        val querySet = backend.makeQuerySet(WGPUQuerySetDescriptor(reader("type" to "occlusion", "count" to 4)))
        val bundle = backend.makeRenderBundle(
            WGPURenderBundleDescriptor(reader("colorFormats" to listOf("rgba8unorm"))),
            listOf(
                WGPUCommand.decode(reader("op" to "setPipeline", "pipeline" to 7)),
                WGPUCommand.decode(reader("op" to "setBindGroup", "index" to 0, "bindGroup" to 8)),
                WGPUCommand.decode(reader("op" to "draw", "vertexCount" to 3)),
            ),
            WGPUBundleResolver(
                renderPipeline = { _, _ -> renderPipeline },
                bindGroup = { _, _ -> group },
                buffer = { _, _ -> buffer },
            ),
        )
        val surface = backend.makeOffscreenSurface("release", 8, 8).surface
        backend.configureSurface(surface, canvasConfiguration("release", "rgba8unorm"))
        val frame = backend.acquireFrameTexture(surface)!!.texture
        backend.resizeSurface(surface, 16, 16)   // replaces the backing texture under a live frame
        assertEquals(16L, backend.surfaceReport(surface).width)
        val frameView = backend.makeTextureView(frame, viewDescriptor(), WGPUTextureFormat.Rgba8unorm)
        backend.discardAcquiredFrame("release")
        assertNoDiagnostics("creating one of everything")

        val everything: List<WGPUBackend.Object> = listOf(
            bundle, querySet, derivedLayout.layout, computePipeline, renderPipeline, group, pipelineLayout, layout,
            computeModule, renderModule, sampler, view, texture, buffer, frameView, frame, surface,
        )
        releaseTwice(*everything.toTypedArray())
        assertNoDiagnostics("releasing one of everything")

        // A released object handed back to a verb is an error with a name, not a call into freed memory.
        val stale = assertThrows(WGPUError::class.java) { backend.writeBuffer(buffer, 0, ByteArray(4)) }
        assertEquals(WGPUError.Kind.Backend, stale.kind)
    }

    // --- Beyond the seven: the window canvas, on a Surface that is not a screen ------------------

    /**
     * `DawnWindowCanvas` needs an `android.view.Surface`. A view's is not available to an instrumented
     * test without an Activity, but an `ImageReader`'s is a real `ANativeWindow` — enough to run the
     * whole swapchain path (create, configure, acquire, present, release, create again) and to read
     * back what was presented. What it cannot show is the compositor's side: `TextureView`, alpha
     * blending with the views behind, behaviour across a real background/foreground cycle.
     *
     * Skipped (not failed) where the device's Vulkan cannot build a swapchain on such a surface.
     */
    @Test
    fun aWindowSurfacePresentsWhatWasDrawnAndCanBeReplaced() {
        val size = 64
        val images = ImageReader.newInstance(size, size, PixelFormat.RGBA_8888, 3)
        try {
            val first = try {
                backend.makeSurface("window", images.surface, size.toLong(), size.toLong())
            } catch (unsupported: WGPUError) {
                assumeNoException("this device cannot put a Dawn surface on an ImageReader", unsupported)
                return
            }
            assertTrue("a window surface is paced", first.pacesFrames)
            val format = backend.adapterInfo()["preferredCanvasFormat"] as String
            note("window surface: preferredCanvasFormat=$format report=${backend.surfaceReport(first.surface).format}")
            assertEquals(
                "the first surface's first format becomes the preferred one",
                format, backend.surfaceReport(first.surface).format.rawValue,
            )

            val module = backend.makeShaderModule(WGPUShaderModuleDescriptor(code = triangleShader)) { it }.module
            val pipeline = backend.makeRenderPipeline(
                renderPipelineDescriptor(format), module, module, WGPUResolvedPipelineLayout.Auto,
            ) { it }.pipeline

            fun drawFrame(surface: WGPUBackend.Surface, clear: WGPUColor): Boolean {
                backend.beginBatch()
                val frame = backend.acquireFrameTexture(surface) ?: return false
                val view = backend.makeTextureView(frame.texture, viewDescriptor(), frame.format)
                backend.beginRenderPass(clearPass(view, clear))
                backend.setRenderPipeline(pipeline)
                backend.draw(drawCommand(3))
                backend.endPass()
                var completed = false
                backend.submit(present = true) { completed = true }
                assertTrue("the frame's GPU work never completed", pumpUntil { completed })
                releaseTwice(view, frame.texture)
                return true
            }

            backend.configureSurface(first.surface, canvasConfiguration("window", format))
            // What JS asked for and what the surface could do are both on record — the view that owns
            // the Surface needs the second to composite correctly.
            val canvas = first.surface as DawnWindowCanvas
            assertEquals(WGPUCanvasAlphaMode.Opaque, canvas.requestedAlphaMode)
            val applied = CompositeAlphaMode.toString(canvas.appliedAlphaMode)
            note("window surface: alpha requested=opaque applied=$applied")
            assertTrue(
                "the applied mode is a concrete one the surface has, never Auto",
                canvas.appliedAlphaMode != CompositeAlphaMode.Auto,
            )
            val drawn = drawFrame(first.surface, WGPUColor(0.0, 0.0, 1.0, 1.0))
            val diagnostics = backend.collectBatchDiagnostics()
            note("window surface: first frame drawn=$drawn diagnostics=$diagnostics")
            assumeTrue("this device's Vulkan gave no swapchain texture on an ImageReader: $diagnostics", drawn)
            assertEquals("a presented frame raises no diagnostics", emptyList<WGPUError>(), diagnostics)

            val presented = awaitImage(images)
            assertNotNull("the presented frame never reached the Surface's consumer", presented)
            assertEquals(
                "the triangle covers the center", listOf(255, 0, 0, 255), presented!!.pixel(size / 2, size / 2),
            )
            assertEquals("the clear colour shows in the corner", listOf(0, 0, 255, 255), presented.pixel(1, 1))

            // A colour space the runtime cannot honour is reported — after configuring, so the canvas
            // keeps drawing in sRGB rather than going dark.
            val wideGamut = assertThrows(WGPUError::class.java) {
                backend.configureSurface(
                    first.surface,
                    WGPUCanvasConfiguration(
                        reader("canvas" to "window", "format" to format, "colorSpace" to "display-p3")
                    ),
                )
            }
            assertEquals(WGPUError.Kind.Unsupported, wideGamut.kind)

            // A second frame, a resize, a third frame — each needs the swapchain to keep working.
            assertTrue(drawFrame(first.surface, WGPUColor(0.0, 1.0, 0.0, 1.0)))
            backend.resizeSurface(first.surface, 32, 32)
            assertTrue("the surface reconfigures itself at the next acquire", drawFrame(first.surface, WGPUColor.black))
            assertEquals(32L, backend.surfaceReport(first.surface).width)
            assertEquals(emptyList<WGPUError>(), backend.collectBatchDiagnostics())

            // The app goes to the background: the surface is released, twice for good measure, and a
            // frame that was acquired but never presented must not be put out afterwards.
            backend.beginBatch()
            val abandoned = backend.acquireFrameTexture(first.surface)
            backend.discardAcquiredFrame("window")
            releaseTwice(first.surface)
            abandoned?.texture?.release()
            assertNoDiagnostics("releasing a surface mid-frame")
            val gone = assertThrows(WGPUError::class.java) { backend.acquireFrameTexture(first.surface) }
            assertEquals(WGPUError.Kind.Backend, gone.kind)

            // …and comes back: a new surface on the same window, as `setCanvasSurface` would build —
            // **with no pump in between**. `release()` has to have freed the window by itself; if it
            // has not, Android refuses the window as still in use and Dawn loses the device over it.
            val second = backend.makeSurface("window", images.surface, size.toLong(), size.toLong())
            backend.configureSurface(second.surface, canvasConfiguration("window", format))
            drainImages(images)
            val redrawn = drawFrame(second.surface, WGPUColor(0.0, 0.0, 1.0, 1.0))
            val afterReplace = backend.collectBatchDiagnostics()
            note("window surface: replaced on the same window drawn=$redrawn diagnostics=$afterReplace")
            assertTrue("a replacement surface on the same window draws: $afterReplace", redrawn)
            assertEquals(emptyList<WGPUError>(), afterReplace)
            val again = awaitImage(images)
            assertNotNull("the replacement surface's frame never reached the consumer", again)
            assertEquals(listOf(255, 0, 0, 255), again!!.pixel(size / 2, size / 2))

            // A window that already has a surface on it is refused at creation — one failed canvas,
            // not a lost device: the surface that owns the window keeps drawing.
            val inUse = assertThrows(WGPUError::class.java) {
                backend.makeSurface("intruder", images.surface, size.toLong(), size.toLong())
            }
            assertEquals(WGPUError.Kind.Backend, inUse.kind)
            assertTrue("the owner still draws after the refusal", drawFrame(second.surface, WGPUColor.black))
            assertEquals(
                "a refused window costs nothing but that canvas",
                emptyList<WGPUError>(), backend.collectBatchDiagnostics(),
            )

            releaseTwice(second.surface, pipeline, module)
            assertEquals(emptyList<WGPUError>(), backend.collectBatchDiagnostics())
        } finally {
            images.close()
        }
    }

    @Test
    fun aPlatformSurfaceOfTheWrongKindIsRefused() {
        val error = assertThrows(WGPUError::class.java) { backend.makeSurface("bogus", "not a Surface", 8, 8) }
        assertEquals(WGPUError.Kind.Backend, error.kind)
        assertNoDiagnostics("a refusal that never reached Dawn")
    }

    // --- Fixtures ------------------------------------------------------------------------------

    private val triangleShader = """
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
            var p = array<vec2f, 3>(vec2f(0.0, 0.8), vec2f(-0.8, -0.8), vec2f(0.8, -0.8));
            return vec4f(p[i], 0.0, 1.0);
        }
        @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
    """.trimIndent()

    private fun reader(vararg fields: Pair<String, Any?>, path: String = ""): WGPUValueReader =
        WGPUValueReader(mapOf(*fields), path)

    private fun canvasConfiguration(canvas: String, format: String): WGPUCanvasConfiguration =
        WGPUCanvasConfiguration(reader("canvas" to canvas, "format" to format))

    private fun renderPipelineDescriptor(format: String): WGPURenderPipelineDescriptor =
        WGPURenderPipelineDescriptor(
            reader(
                "layout" to "auto",
                "vertex" to mapOf("module" to 1),
                "fragment" to mapOf("module" to 1, "targets" to listOf(mapOf("format" to format))),
            )
        )

    private fun viewDescriptor(): WGPUTextureViewDescriptor = WGPUTextureViewDescriptor(reader())

    private fun drawCommand(vertexCount: Int): WGPUDrawCommand = WGPUDrawCommand(reader("vertexCount" to vertexCount))

    private fun clearPass(view: WGPUBackend.TextureView, clear: WGPUColor): WGPUResolvedRenderPass =
        WGPUResolvedRenderPass(
            label = "smoke",
            colorAttachments = listOf(
                WGPUResolvedRenderPass.ColorAttachment(
                    view = view, resolveTarget = null,
                    loadOp = WGPULoadOp.Clear, storeOp = WGPUStoreOp.Store, clearValue = clear,
                )
            ),
            depthStencil = null,
            occlusionQuerySet = null,
            timestampWrites = null,
        )

    private fun uniformEntry(): WGPUBindGroupLayoutEntry =
        WGPUBindGroupLayoutEntry(
            binding = 0, visibility = WGPUShaderStage.Fragment,
            layout = WGPUBindingLayout.Buffer(WGPUBufferBindingLayout()),
        )

    private fun WGPUResult<ByteArray>?.bytes(): ByteArray = when (this) {
        is WGPUResult.Success -> value
        is WGPUResult.Failure -> throw AssertionError("expected bytes, got $error")
        null -> throw AssertionError("nothing was delivered")
    }

    private fun read(buffer: WGPUBackend.Buffer, offset: Long, length: Long): ByteArray {
        var delivered: WGPUResult<ByteArray>? = null
        backend.readBuffer(buffer, offset, length) { delivered = it }
        assertTrue("readBuffer never delivered", pumpUntil { delivered != null })
        return delivered.bytes()
    }

    private fun releaseTwice(vararg objects: WGPUBackend.Object) {
        for (released in objects) released.release()
        for (released in objects) released.release()
    }

    private fun assertNoDiagnostics(after: String) {
        assertEquals("$after raised diagnostics", emptyList<WGPUError>(), backend.drainImmediateDiagnostics())
    }

    /** The engine's self-pump, in miniature: completions arrive only from `pumpEvents()`. */
    private fun pumpUntil(timeoutMillis: Long = 5_000, done: () -> Boolean): Boolean {
        val deadline = SystemClock.uptimeMillis() + timeoutMillis
        while (!done()) {
            if (SystemClock.uptimeMillis() > deadline) return false
            backend.pumpEvents()
            Thread.sleep(1)
        }
        return true
    }

    private class Readout(val bytes: ByteArray, val rowStride: Int, val pixelStride: Int) {
        fun pixel(x: Int, y: Int): List<Int> {
            val base = y * rowStride + x * pixelStride
            return (0 until 4).map { bytes[base + it].toInt() and 0xFF }
        }
    }

    private fun awaitImage(images: ImageReader, timeoutMillis: Long = 3_000): Readout? {
        val deadline = SystemClock.uptimeMillis() + timeoutMillis
        while (SystemClock.uptimeMillis() < deadline) {
            val image = images.acquireLatestImage()
            if (image != null) {
                try {
                    val plane = image.planes[0]
                    val bytes = ByteArray(plane.buffer.remaining()).also { plane.buffer.get(it) }
                    return Readout(bytes, plane.rowStride, plane.pixelStride)
                } finally {
                    image.close()
                }
            }
            backend.pumpEvents()
            Thread.sleep(5)
        }
        return null
    }

    private fun drainImages(images: ImageReader) {
        while (true) {
            val image = images.acquireLatestImage() ?: return
            image.close()
        }
    }

    private fun note(message: String) {
        Log.i("DawnBackendSmoke", message)
    }
}
