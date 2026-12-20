package org.lynxwebgpu.android

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.conformance.ConformanceHarness
import org.lynxwebgpu.conformance.ConformanceHarness.Pixel
import org.lynxwebgpu.conformance.WebGPUUsage
import org.lynxwebgpu.core.WGPUAssetProvider
import org.lynxwebgpu.core.WGPUSharedTextureImport
import org.lynxwebgpu.core.WGPUSharedTextureRequest

/**
 * `importSharedTexture` on the shipped runtime — the platform decoder, a real Dawn device and the
 * default asset provider. The bookkeeping (one texture per key, who holds it, every failure path) is
 * judged on the host JVM (`WGPUSharedTextureTests`); what is left for here is what only real pixels
 * show: the bytes that land in the texture, that a shader can read them, and that a `file://` URL
 * the way an app builds one reaches the file.
 */
@RunWith(AndroidJUnit4::class)
class SharedTextureTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val provider = WGPUAndroidAssetProvider(context)
    private val runtime = LynxWebGPUContext()
    private val harness = ConformanceHarness(runtime)

    @After
    fun tearDown() {
        harness.close()
        runtime.close()
    }

    /** A PNG whose pixel at (x, y) is `color(x, y)` — a straight (non-premultiplied) ARGB colour. */
    private fun png(width: Int, height: Int, color: (x: Int, y: Int) -> Int): ByteArray {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            for (y in 0 until height) for (x in 0 until width) bitmap.setPixel(x, y, color(x, y))
            val encoded = ByteArrayOutputStream()
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, encoded)
            return encoded.toByteArray()
        } finally {
            bitmap.recycle()
        }
    }

    /** Opaque red on the left half, blue at alpha 128 on the right. 64 wide, so a row is 256 bytes. */
    private val redAndTranslucentBlue = png(64, 4) { x, _ -> if (x < 32) 0xFFFF0000.toInt() else 0x800000FF.toInt() }

    private fun import(
        handle: Long, request: WGPUSharedTextureRequest, provider: WGPUAssetProvider = this.provider,
    ): Map<String, Any?> {
        val done = CountDownLatch(1)
        var answer: Map<String, Any?>? = null
        runtime.importSharedTexture(handle, request, provider) {
            answer = it
            done.countDown()
        }
        assertTrue("importSharedTexture never answered", done.await(10, TimeUnit.SECONDS))
        return answer!!
    }

    /** Copies the shared texture under `handle` out through a buffer — the `COPY_SRC` half of its usage. */
    private fun pixels(handle: Long, width: Long, height: Long): (x: Int, y: Int) -> Pixel {
        // The spec wants a row stride that is a multiple of 256.
        val stride = (width * 4 + 255) / 256 * 256
        val buffer = 900L + handle
        harness.executeExpectingSuccess(
            listOf(
                mapOf(
                    "op" to "createBuffer", "id" to buffer, "size" to stride * height,
                    "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead),
                ),
                mapOf(
                    "op" to "copyTextureToBuffer",
                    "source" to mapOf("texture" to handle),
                    "destination" to mapOf("buffer" to buffer, "bytesPerRow" to stride),
                    "copySize" to mapOf("width" to width, "height" to height),
                ),
            )
        )
        val bytes = harness.readBufferSync(buffer)
        return { x, y ->
            val at = (y * stride + x * 4).toInt()
            Pixel(bytes[at].toInt() and 0xFF, bytes[at + 1].toInt() and 0xFF, bytes[at + 2].toInt() and 0xFF, bytes[at + 3].toInt() and 0xFF)
        }
    }

    private fun assertPixel(expected: Pixel, actual: Pixel, note: String) {
        val close = abs(expected.r - actual.r) <= 2 && abs(expected.g - actual.g) <= 2 &&
            abs(expected.b - actual.b) <= 2 && abs(expected.a - actual.a) <= 2
        assertTrue("$note — expected $expected, got $actual", close)
    }

    @Test
    fun theTextureHoldsTheImagePremultipliedAndCanBeCopiedOut() {
        provider.register(redAndTranslucentBlue, "sky.png")

        val answer = import(1, WGPUSharedTextureRequest(key = "sky", name = "sky.png"))

        assertEquals(mapOf("ok" to true, "width" to 64L, "height" to 4L, "format" to "rgba8unorm"), answer)
        val pixel = pixels(1, 64, 4)
        assertPixel(Pixel(255, 0, 0, 255), pixel(0, 0), "the first row comes first, the first pixel first")
        assertPixel(Pixel(0, 0, 128, 128), pixel(63, 3), "blue at alpha 128 is stored premultiplied")
    }

    @Test
    fun aShaderReadsIt() {
        provider.register(redAndTranslucentBlue, "sky.png")
        assertEquals(true, import(1, WGPUSharedTextureRequest(key = "sky", name = "sky.png"))["ok"])

        val shader = """
            @group(0) @binding(0) var source: texture_2d<f32>;

            @vertex
            fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                var positions = array<vec2f, 3>(
                    vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0),
                );
                return vec4f(positions[index], 0.0, 1.0);
            }

            @fragment
            fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
                // The left half of the canvas reads the opaque texel, the right half the translucent one.
                let x = select(63, 0, position.x < 32.0);
                return textureLoad(source, vec2i(x, 0), 0);
            }
        """.trimIndent()
        harness.executeExpectingSuccess(
            listOf(
                // The canvas, and this batch's drawable texture (10) and its view (11).
                mapOf("op" to "configureCanvas", "canvas" to harness.canvas, "format" to "rgba8unorm"),
                mapOf("op" to "getCurrentTexture", "id" to 10L, "canvas" to harness.canvas),
                mapOf("op" to "createTextureView", "id" to 11L, "texture" to 10L),
                mapOf("op" to "createShaderModule", "id" to 2L, "code" to shader),
                mapOf("op" to "createTextureView", "id" to 3L, "texture" to 1L),
                mapOf(
                    "op" to "createRenderPipeline", "id" to 5L, "layout" to "auto",
                    "vertex" to mapOf("module" to 2L, "entryPoint" to "vs_main"),
                    "fragment" to mapOf(
                        "module" to 2L, "entryPoint" to "fs_main",
                        "targets" to listOf(mapOf("format" to "rgba8unorm")),
                    ),
                ),
                mapOf("op" to "getBindGroupLayout", "id" to 6L, "pipeline" to 5L, "index" to 0L),
                mapOf(
                    "op" to "createBindGroup", "id" to 7L, "layout" to 6L,
                    "entries" to listOf(mapOf("binding" to 0L, "resource" to mapOf("textureView" to 3L))),
                ),
                mapOf(
                    "op" to "beginRenderPass",
                    "colorAttachments" to listOf(
                        mapOf(
                            "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                            "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 0L, "a" to 0L),
                        )
                    ),
                ),
                mapOf("op" to "setPipeline", "pipeline" to 5L),
                mapOf("op" to "setBindGroup", "index" to 0L, "bindGroup" to 7L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )

        harness.expectPixel(x = 8, y = 32, equals = Pixel(255, 0, 0, 255), note = "the opaque texel")
        harness.expectPixel(x = 56, y = 32, equals = Pixel(0, 0, 128, 128), note = "the premultiplied texel")
    }

    @Test
    fun oneKeyIsOneTextureForAsLongAsAHandleHoldsIt() {
        provider.register(redAndTranslucentBlue, "sky.png")
        val request = WGPUSharedTextureRequest(key = "sky", name = "sky.png")

        assertEquals(true, import(1, request)["ok"])
        assertEquals(true, import(2, request)["ok"])
        assertEquals("two handles, one texture", 1, runtime.liveSharedTextureCount)
        assertEquals(2, runtime.liveObjectCount)

        harness.executeExpectingSuccess(listOf(mapOf("op" to "destroy", "id" to 1L)))
        assertEquals(1, runtime.liveSharedTextureCount)
        // The other handle still reads the same pixels.
        assertPixel(Pixel(255, 0, 0, 255), pixels(2, 64, 4)(0, 0), "after the first handle is gone")

        harness.executeExpectingSuccess(listOf(mapOf("op" to "destroy", "id" to 2L)))
        assertEquals(0, runtime.liveSharedTextureCount)

        // The key is free again — and a texture made after the first was released works like the first.
        assertEquals(true, import(3, request)["ok"])
        assertPixel(Pixel(0, 0, 128, 128), pixels(3, 64, 4)(63, 0), "a re-import after the last handle went")
    }

    /** A source far larger than the target comes out reduced — at the exact size the request works out to. */
    @Test
    fun aLargeImageComesOutAtTheSizeAskedFor() {
        // 0xFF336699 everywhere, except a top-left quadrant of 0xFF993366.
        provider.register(
            png(1024, 512) { x, y -> if (x < 512 && y < 256) 0xFF993366.toInt() else 0xFF336699.toInt() },
            "wide.png",
        )

        val byWidth = import(1, WGPUSharedTextureRequest(key = "wide@100", name = "wide.png", resizeWidth = 100))
        assertEquals(mapOf("ok" to true, "width" to 100L, "height" to 50L, "format" to "rgba8unorm"), byWidth)
        val reduced = pixels(1, 100, 50)
        assertPixel(Pixel(0x99, 0x33, 0x66, 255), reduced(10, 5), "inside the top-left quadrant")
        assertPixel(Pixel(0x33, 0x66, 0x99, 255), reduced(90, 5), "the top-right quadrant")
        assertPixel(Pixel(0x33, 0x66, 0x99, 255), reduced(10, 45), "the bottom-left quadrant — rows are not flipped")

        val exact = import(2, WGPUSharedTextureRequest(key = "wide@64x16", name = "wide.png", resizeWidth = 64, resizeHeight = 16))
        assertEquals(64L to 16L, exact["width"] to exact["height"])

        val asIs = import(3, WGPUSharedTextureRequest(key = "wide", name = "wide.png"))
        assertEquals(1024L to 512L, asIs["width"] to asIs["height"])
        assertEquals(3, runtime.liveSharedTextureCount)
    }

    /**
     * The whole native path an app's bundle drives, minus Lynx: the bridge's entry point, the default
     * provider, and a `file://` URL as `Path.toUri()` writes it — with the directory's space escaped.
     */
    @Test
    fun aFileURLWithEscapesReachesTheFile() {
        val directory = File(context.cacheDir, "shared texture test/My Theme").apply { mkdirs() }
        val file = File(directory, "sky@2x.png")
        try {
            file.writeBytes(redAndTranslucentBlue)
            val url = file.toPath().toUri().toString()
            assertTrue("the test needs an escaped URL — $url", url.startsWith("file:///") && url.contains("%20"))

            val done = CountDownLatch(1)
            var answer: Map<String, Any?>? = null
            WGPUSharedTextureImport.start(
                mapOf("id" to 1L, "key" to "theme:sky@2x", "url" to url, "label" to "sky"), runtime, provider,
            ) {
                answer = it
                done.countDown()
            }
            assertTrue("importSharedTexture never answered", done.await(10, TimeUnit.SECONDS))

            assertEquals(mapOf("ok" to true, "width" to 64L, "height" to 4L, "format" to "rgba8unorm"), answer)
            assertPixel(Pixel(255, 0, 0, 255), pixels(1, 64, 4)(0, 0), "read from the file")
        } finally {
            file.delete()
            directory.delete()
            directory.parentFile?.delete()
        }
    }

    @Test
    fun whatCannotBeImportedIsAnErrorAndLeavesNothing() {
        provider.register(byteArrayOf(1, 2, 3, 4), "broken.png")
        provider.register(redAndTranslucentBlue, "sky.png")

        val broken = import(1, WGPUSharedTextureRequest(key = "broken", name = "broken.png"))
        val missing = import(2, WGPUSharedTextureRequest(key = "missing", name = "no-such-asset.png"))
        val tooLarge = import(3, WGPUSharedTextureRequest(key = "huge", name = "sky.png", resizeWidth = 1_000_000))

        for (answer in listOf(broken, missing, tooLarge)) assertEquals("$answer", false, answer["ok"])
        assertEquals(0, runtime.liveSharedTextureCount)
        assertEquals(0, runtime.liveObjectCount)
        // None of it reached the device as an error either.
        harness.executeExpectingSuccess(emptyList())
    }
}
