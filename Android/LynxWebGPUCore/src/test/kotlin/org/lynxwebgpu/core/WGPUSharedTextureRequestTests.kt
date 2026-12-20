package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * `importSharedTexture`'s payload half — what the bridge receives, the resize rule, and the "exactly
 * one callback" guarantee for a payload that cannot be read. The bridge needs Lynx and a device to
 * run, so this is where its parsing is checked.
 *
 * The same cases as iOS's `SharedTextureRequestTests`, with the same numbers.
 */
class WGPUSharedTextureRequestTests {

    private fun validationPath(payload: Map<String, Any?>): Pair<WGPUError.Kind?, String?> {
        val error = try {
            WGPUSharedTextureRequest(WGPUValueReader(payload))
            null
        } catch (error: WGPUError) {
            error
        }
        return error?.kind to error?.path
    }

    // --- Parsing ---------------------------------------------------------------------------------

    @Test
    fun `reads the JS payload`() {
        val request = WGPUSharedTextureRequest(
            WGPUValueReader(
                mapOf(
                    "key" to "clouds@2x", "url" to "file:///tmp/clouds.png",
                    "resizeWidth" to 640, "resizeHeight" to 480, "label" to "clouds",
                )
            )
        )
        assertEquals(
            WGPUSharedTextureRequest(
                key = "clouds@2x", name = "file:///tmp/clouds.png", resizeWidth = 640, resizeHeight = 480, label = "clouds",
            ),
            request,
        )
    }

    @Test
    fun `optional fields may be left out`() {
        val request = WGPUSharedTextureRequest(WGPUValueReader(mapOf("key" to "k", "url" to "a.png")))
        assertNull(request.resizeWidth)
        assertNull(request.resizeHeight)
        assertNull(request.label)
    }

    @Test
    fun `rejects a missing or empty key or url`() {
        val payloads = listOf(
            mapOf("url" to "a.png"),
            mapOf("key" to "", "url" to "a.png"),
            mapOf("key" to "k"),
            mapOf("key" to "k", "url" to ""),
        )
        for (payload in payloads) {
            assertEquals("$payload", WGPUError.Kind.Validation, validationPath(payload).first)
        }
    }

    @Test
    fun `rejects a resize below one`() {
        for (field in listOf("resizeWidth", "resizeHeight")) {
            for (value in listOf(0, -3)) {
                val (kind, path) = validationPath(mapOf("key" to "k", "url" to "a.png", field to value))
                assertEquals(WGPUError.Kind.Validation, kind)
                assertEquals(field, path)
            }
        }
    }

    // --- The resize rule -------------------------------------------------------------------------

    @Test
    fun `both sizes given are taken as they are`() {
        val request = WGPUSharedTextureRequest(key = "k", name = "a", resizeWidth = 100, resizeHeight = 300)
        val size = request.targetSize(sourceWidth = 3370, sourceHeight = 3917)
        assertEquals(100L, size.width)
        assertEquals("keeping the aspect ratio is the caller's call", 300L, size.height)
    }

    @Test
    fun `one size given derives the other from the aspect ratio, rounded up`() {
        val byWidth = WGPUSharedTextureRequest(key = "k", name = "a", resizeWidth = 1000)
            .targetSize(sourceWidth = 3370, sourceHeight = 3917)
        assertEquals(1000L, byWidth.width)
        assertEquals("3917 × 1000 / 3370 = 1162.3, rounded up as HTML createImageBitmap does", 1163L, byWidth.height)

        val byHeight = WGPUSharedTextureRequest(key = "k", name = "a", resizeHeight = 1000)
            .targetSize(sourceWidth = 3370, sourceHeight = 3917)
        assertEquals("3370 × 1000 / 3917 = 860.4, rounded up", 861L, byHeight.width)
        assertEquals(1000L, byHeight.height)

        val sliver = WGPUSharedTextureRequest(key = "k", name = "a", resizeWidth = 1)
            .targetSize(sourceWidth = 4000, sourceHeight = 10)
        assertEquals("a derived axis never reaches 0", 1L, sliver.height)

        val exact = WGPUSharedTextureRequest(key = "k", name = "a", resizeWidth = 10)
            .targetSize(sourceWidth = 40, sourceHeight = 20)
        assertEquals("an exact quotient is not bumped up", 5L, exact.height)
    }

    @Test
    fun `no size given keeps the source size`() {
        val size = WGPUSharedTextureRequest(key = "k", name = "a").targetSize(sourceWidth = 1807, sourceHeight = 3917)
        assertEquals(1807L, size.width)
        assertEquals(3917L, size.height)
    }

    @Test
    fun `same pixels means the same source and requested size`() {
        val base = WGPUSharedTextureRequest(key = "k", name = "a.png", resizeWidth = 10, label = "one")
        assertTrue(
            "the key and the label do not change the pixels",
            base.describesSamePixels(WGPUSharedTextureRequest(key = "other", name = "a.png", resizeWidth = 10, label = "two")),
        )
        assertFalse(base.describesSamePixels(WGPUSharedTextureRequest(key = "k", name = "b.png", resizeWidth = 10)))
        assertFalse(base.describesSamePixels(WGPUSharedTextureRequest(key = "k", name = "a.png", resizeWidth = 20)))
        assertFalse(base.describesSamePixels(WGPUSharedTextureRequest(key = "k", name = "a.png")))
    }

    // --- The bridge entry point ------------------------------------------------------------------

    /** Runs `start` and returns every callback it made — the contract is exactly one. */
    private fun callbacks(params: Map<String, Any?>, runtime: WebGPURuntime): List<Map<String, Any?>> {
        val results = ArrayList<Map<String, Any?>>()
        WGPUSharedTextureImport.start(params, runtime, provider = null) { results += it }
        return results
    }

    private fun kindOf(result: Map<String, Any?>): Any? = ((result["errors"] as List<*>)[0] as Map<*, *>)["kind"]

    @Test
    fun `a broken payload calls back once with a validation error`() {
        val runtime = NoSharingRuntime()
        for (params in listOf(mapOf("key" to "k", "url" to "a.png"), mapOf("id" to 3, "url" to "a.png"))) {
            val results = callbacks(params, runtime)
            assertEquals("$params", 1, results.size)
            assertEquals(false, results[0]["ok"])
            assertEquals("$params", "validation", kindOf(results[0]))
        }
    }

    /**
     * A runtime that does not implement shared textures still answers — `unsupported`, once — which
     * is also what shows `start` parsed the request and handed it on.
     */
    @Test
    fun `a runtime without shared textures answers unsupported`() {
        val results = callbacks(mapOf("id" to 3, "key" to "k", "url" to "a.png"), NoSharingRuntime())
        assertEquals(1, results.size)
        assertEquals(false, results[0]["ok"])
        assertEquals("unsupported", kindOf(results[0]))
    }

    @Test
    fun `the request reaches the runtime as it was sent`() {
        var received: Pair<Long, WGPUSharedTextureRequest>? = null
        val runtime = object : NoSharingRuntime() {
            override fun importSharedTexture(
                handle: Long, request: WGPUSharedTextureRequest, provider: WGPUAssetProvider?,
                completion: (Map<String, Any?>) -> Unit,
            ) {
                received = handle to request
            }
        }
        callbacks(mapOf("id" to 7, "key" to "sky", "url" to "sky.png", "resizeWidth" to 512), runtime)

        assertEquals(7L to WGPUSharedTextureRequest(key = "sky", name = "sky.png", resizeWidth = 512), received)
    }
}

/**
 * The smallest `WebGPURuntime` — it does not implement `importSharedTexture`, so the interface's
 * default answers for it.
 */
private open class NoSharingRuntime : WebGPURuntime {
    override fun execute(payload: Map<String, Any?>): Map<String, Any?> = mapOf("ok" to true)
    override fun adapterInfo(): Map<String, Any?> = emptyMap()
    override fun shaderCompilationInfo(handle: Long): Map<String, Any?> = emptyMap()
    override fun canvasInfo(identifier: String): Map<String, Any?> = emptyMap()
    override fun readBuffer(handle: Long, offset: Long, size: Long?, completion: (Map<String, Any?>) -> Unit) {}
    override fun decodeImage(
        handle: Long, data: ByteArray?, name: String?, options: WGPUImageDecodeOptions,
        provider: WGPUAssetProvider?, completion: (Map<String, Any?>) -> Unit,
    ) {}
    override fun attachCanvas(identifier: String) {}
    override fun setCanvasSurface(identifier: String, surface: Any, width: Long, height: Long) {}
    override fun releaseCanvasSurface(identifier: String) {}
    override fun attachOffscreenCanvas(identifier: String, width: Long, height: Long) {}
    override fun resizeCanvas(identifier: String, width: Long, height: Long) {}
    override fun detachCanvas(identifier: String) {}
    override fun readCanvasPixels(identifier: String): WGPUPixelReadback = throw WGPUError.unsupported("no canvases")
    override val isReadyForNextFrame: Boolean get() = true
    override fun reset() {}
}
