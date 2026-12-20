package org.lynxwebgpu.core

import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * `importSharedTexture` in the engine, on the host JVM against [FakeBackend] — one texture per key,
 * coalesced requests, failures that reach every waiter, and entries that live exactly as long as a
 * handle holds them.
 *
 * The cases iOS splits between `SharedTextureCacheTests` (the cache's bookkeeping) and
 * `SharedTextureTests` (the runtime around it) land here together, because here the engine is both.
 * What only a real decoder and a real GPU can show — the pixels — is in the instrumented
 * `SharedTextureTest`.
 */
class WGPUSharedTextureTests {
    private val fake = FakeBackend()
    private val direct = Executor { it.run() }
    private val decoder = FakeDecoder()
    private val provider = FakeProvider()
    private val engine = WGPUBackendEngine(fake, imageDecoder = decoder, backgroundExecutor = direct)

    private val request = WGPUSharedTextureRequest(key = "clouds", name = "clouds.png")

    /**
     * An "image" of whatever size the test says. It never looks at the bytes: what is under test is
     * what the engine asks of a decoder and does with the answer.
     */
    private class FakeDecoder(var sourceWidth: Long = 8, var sourceHeight: Long = 4) : WGPUImageDecoding {
        /** Every `decodeAtSize`, as (width, height). */
        val decodes: MutableList<Pair<Long, Long>> = Collections.synchronizedList(ArrayList())

        /** Holds `decodeAtSize` until the test opens it. */
        var gate: CountDownLatch? = null
        var sizeFailure: Throwable? = null
        var decodeFailure: Throwable? = null
        var premultiplied = true

        /** Replaces the pixels (4 bytes each, row after row) when the test cares what is uploaded. */
        var pixels: ByteArray? = null

        /** Replaces the whole answer — a decoder that does not keep its contract. */
        var answer: WGPUImageBitmapObject? = null

        override fun decode(data: ByteArray, options: WGPUImageDecodeOptions): WGPUImageBitmapObject =
            throw AssertionError("importSharedTexture decodes with decodeAtSize")

        override fun pixelSize(data: ByteArray): WGPUExtent3D {
            sizeFailure?.let { throw it }
            return WGPUExtent3D(sourceWidth, sourceHeight)
        }

        override fun decodeAtSize(data: ByteArray, width: Long, height: Long): WGPUImageBitmapObject {
            gate?.let { assertTrue("the test never opened the decoder's gate", it.await(5, TimeUnit.SECONDS)) }
            decodeFailure?.let { throw it }
            decodes += width to height
            answer?.let { return it }
            val bytes = pixels ?: ByteArray((width * height * 4).toInt()) { (it + 1).toByte() }
            return WGPUImageBitmapObject(width, height, bytes, width * 4, premultiplied)
        }
    }

    private class FakeProvider : WGPUAssetProvider {
        val requested: MutableList<String> = Collections.synchronizedList(ArrayList())
        val missing = HashSet<String>()
        var bytes = byteArrayOf(1, 2, 3)

        override fun loadAsset(name: String, completion: (WGPUResult<ByteArray>) -> Unit) {
            requested += name
            if (name in missing) {
                completion(WGPUResult.Failure(WGPUError.validation("'$name' is not in the bundle")))
            } else {
                completion(WGPUResult.Success(bytes))
            }
        }
    }

    // --- Helpers ---------------------------------------------------------------------------------

    private fun op(name: String, vararg fields: Pair<String, Any?>): Map<String, Any?> = mapOf("op" to name, *fields)

    /** Imports and returns every answer the callback got — the contract is exactly one. */
    private fun import(
        handle: Long,
        request: WGPUSharedTextureRequest = this.request,
        into: WGPUBackendEngine = engine,
        provider: WGPUAssetProvider? = this.provider,
    ): List<Map<String, Any?>> {
        val answers = ArrayList<Map<String, Any?>>()
        into.importSharedTexture(handle, request, provider) { answers += it }
        return answers
    }

    @Suppress("UNCHECKED_CAST")
    private fun error(answer: Map<String, Any?>): Map<String, Any?> = (answer["errors"] as List<*>)[0] as Map<String, Any?>

    private fun kindOf(answers: List<Map<String, Any?>>): List<Any?> = answers.map { error(it)["kind"] }

    private fun messageOf(answers: List<Map<String, Any?>>): String = error(answers.single())["message"] as String

    @Suppress("UNCHECKED_CAST")
    private fun messages(result: Map<String, Any?>): List<String> =
        (result["errors"] as? List<Map<String, Any?>> ?: emptyList()).map { it["message"] as String }

    private fun textures() = fake.created("texture")

    // --- One texture per key ---------------------------------------------------------------------

    @Test
    fun `an import makes one texture, fills it once and registers it under the JS handle`() {
        val answers = import(1)

        assertEquals(
            listOf(mapOf("ok" to true, "width" to 8L, "height" to 4L, "format" to "rgba8unorm")),
            answers,
        )
        assertEquals(1, fake.count("makeTexture"))
        assertEquals(1, fake.count("writeTexture"))
        val write = fake.textureWrites.single()
        assertEquals(WGPUExtent3D(8, 4), write.size)
        assertEquals(32L, write.bytesPerRow)
        assertEquals(4L, write.rowsPerImage)
        assertEquals(8 * 4 * 4, write.data.size)
        assertEquals(1, engine.liveObjectCount)
        assertEquals(1, engine.liveSharedTextureCount)
    }

    @Test
    fun `a second request gets the same texture without making another`() {
        import(1)
        val second = import(2)

        assertEquals(true, second.single()["ok"])
        assertEquals(1, engine.sharedTextureMakeCount)
        assertEquals(1, fake.count("makeTexture"))
        assertEquals(1, decoder.decodes.size)
        assertEquals(1, engine.liveSharedTextureCount)
        assertEquals(2, engine.liveObjectCount)

        // Both handles are the one backend texture.
        assertEquals(true, engine.execute(listOf(op("createTextureView", "id" to 10, "texture" to 1)))["ok"])
        assertEquals(true, engine.execute(listOf(op("createTextureView", "id" to 11, "texture" to 2)))["ok"])
        assertEquals(2, fake.calls.count { it == "makeTextureView(${textures().single().name})" })
    }

    @Test
    fun `keys do not share`() {
        import(1)
        import(2, WGPUSharedTextureRequest(key = "stars", name = "stars.png"))

        assertEquals(2, engine.sharedTextureMakeCount)
        assertEquals(2, engine.liveSharedTextureCount)
        assertEquals(2, textures().size)
    }

    /** A texture belongs to its device, and a runtime has its own — the platform's limit, pinned here. */
    @Test
    fun `engines do not share`() {
        val otherFake = FakeBackend()
        val other = WGPUBackendEngine(otherFake, imageDecoder = decoder, backgroundExecutor = direct)

        import(1)
        import(1, into = other)

        assertEquals(1, engine.sharedTextureMakeCount)
        assertEquals(1, other.sharedTextureMakeCount)
        assertEquals(1, otherFake.count("makeTexture"))
    }

    /** Requests that arrive while the first one is still decoding wait for it — no second decode. */
    @Test
    fun `requests that arrive while the first is decoding share one make`() {
        val pool = Executors.newSingleThreadExecutor()
        try {
            val waiting = WGPUBackendEngine(fake, imageDecoder = decoder, backgroundExecutor = pool)
            decoder.gate = CountDownLatch(1)
            val answers = Collections.synchronizedList(ArrayList<Map<String, Any?>>())
            val both = CountDownLatch(2)
            for (handle in 1L..2L) {
                waiting.importSharedTexture(handle, request, provider) {
                    answers += it
                    both.countDown()
                }
            }
            assertEquals("the second request joined the first", 1, waiting.sharedTextureMakeCount)
            assertEquals("requests in flight are not counted", 0, waiting.liveSharedTextureCount)

            decoder.gate!!.countDown()
            assertTrue(both.await(5, TimeUnit.SECONDS))

            assertEquals(listOf(true, true), answers.map { it["ok"] })
            assertEquals(1, fake.count("makeTexture"))
            assertEquals(2, waiting.liveObjectCount)
        } finally {
            pool.shutdownNow()
        }
    }

    /** A failed decode reaches every waiter with the same error and leaves nothing behind. */
    @Test
    fun `a failure reaches every waiter and the next request tries again`() {
        val pool = Executors.newSingleThreadExecutor()
        try {
            val waiting = WGPUBackendEngine(fake, imageDecoder = decoder, backgroundExecutor = pool)
            decoder.gate = CountDownLatch(1)
            decoder.decodeFailure = WGPUError.validation("could not decode the image")
            val answers = Collections.synchronizedList(ArrayList<Map<String, Any?>>())
            val both = CountDownLatch(2)
            for (handle in 1L..2L) {
                waiting.importSharedTexture(handle, request, provider) {
                    answers += it
                    both.countDown()
                }
            }
            decoder.gate!!.countDown()
            assertTrue(both.await(5, TimeUnit.SECONDS))

            assertEquals(
                listOf("could not decode the image", "could not decode the image"),
                answers.map { error(it)["message"] },
            )
            assertEquals(0, waiting.liveSharedTextureCount)
            assertEquals(0, waiting.liveObjectCount)
            assertEquals(0, fake.count("makeTexture"))

            // The file may have arrived since — a later request decodes again.
            decoder.gate = null
            decoder.decodeFailure = null
            val retried = CountDownLatch(1)
            waiting.importSharedTexture(3, request, provider) { retried.countDown() }
            assertTrue(retried.await(5, TimeUnit.SECONDS))
            assertEquals(2, waiting.sharedTextureMakeCount)
            assertEquals(1, waiting.liveSharedTextureCount)
        } finally {
            pool.shutdownNow()
        }
    }

    /** The same key asking for different pixels breaks the caller's contract: the first texture wins, and the engine says so. */
    @Test
    fun `a key reused for other pixels warns and keeps the first`() {
        val warnings = ArrayList<String>()
        engine.warnSharedTextureConflict = { warnings += it }

        import(1, WGPUSharedTextureRequest(key = "bg", name = "sunset.png"))
        import(2, WGPUSharedTextureRequest(key = "bg", name = "sunset.png", label = "another label"))
        assertEquals("a different label is the same pixels", emptyList<String>(), warnings)

        decoder.sourceWidth = 640
        val other = import(3, WGPUSharedTextureRequest(key = "bg", name = "night.png", resizeWidth = 64))

        assertEquals("the first content wins — its size comes back, not the one asked for", 8L, other.single()["width"])
        assertEquals(1, warnings.size)
        assertTrue(warnings[0], warnings[0].contains("'sunset.png'") && warnings[0].contains("'night.png' at 64x"))
        assertEquals(1, engine.sharedTextureMakeCount)
    }

    // --- Who holds it ----------------------------------------------------------------------------

    @Test
    fun `the texture goes with its last handle, and the next request makes it again`() {
        import(1)
        import(2)
        val texture = textures().single()

        assertEquals(true, engine.execute(listOf(op("destroy", "id" to 1)))["ok"])
        assertEquals("one handle still holds it", 0, texture.releaseCount)
        assertEquals(1, engine.liveSharedTextureCount)

        assertEquals(true, engine.execute(listOf(op("destroy", "id" to 2)))["ok"])
        assertEquals("released once, with the last handle", 1, texture.releaseCount)
        assertEquals(0, engine.liveSharedTextureCount)

        import(3)
        assertEquals(2, engine.sharedTextureMakeCount)
        assertNotSame(texture, textures().last())
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    /**
     * A view outlives its texture's `destroy` — and keeps the entry with it, so a re-import does not
     * put a second copy in memory.
     */
    @Test
    fun `a remaining view keeps the entry`() {
        import(1)
        assertEquals(
            true,
            engine.execute(listOf(op("createTextureView", "id" to 60, "texture" to 1), op("destroy", "id" to 1)))["ok"],
        )
        val texture = textures().single()
        assertEquals(0, texture.releaseCount)
        assertEquals(1, engine.liveSharedTextureCount)

        import(2)
        assertEquals(1, engine.sharedTextureMakeCount)

        assertEquals(true, engine.execute(listOf(op("destroy", "id" to 2), op("destroy", "id" to 60)))["ok"])
        assertEquals(1, texture.releaseCount)
        assertEquals(0, engine.liveSharedTextureCount)
        // The view went before the texture under it.
        val view = fake.created("view").single()
        assertTrue(fake.indexOf("release(${view.name})") < fake.indexOf("release(${texture.name})"))
    }

    @Test
    fun `reset lets go of every hold`() {
        import(1)
        import(2)
        engine.execute(listOf(op("createTextureView", "id" to 60, "texture" to 1)))
        val texture = textures().single()

        engine.reset()

        assertEquals(1, texture.releaseCount)
        assertEquals(0, engine.liveSharedTextureCount)
        assertEquals(0, engine.liveObjectCount)

        // The device lives on, so the key can be imported again.
        assertEquals(true, import(3).single()["ok"])
        assertEquals(2, engine.sharedTextureMakeCount)
    }

    @Test
    fun `a handle imported twice holds the texture once`() {
        import(1)
        import(1)
        val texture = textures().single()
        assertEquals(1, engine.liveObjectCount)

        engine.execute(listOf(op("destroy", "id" to 1)))

        assertEquals(1, texture.releaseCount)
        assertEquals(0, engine.liveSharedTextureCount)
    }

    // --- Read-only -------------------------------------------------------------------------------

    @Test
    fun `an imported texture cannot be written, whatever usage it was made with`() {
        import(1)

        val result = engine.execute(
            listOf(
                op(
                    "writeTexture", "texture" to 1, "data" to List(16) { 0 },
                    "size" to mapOf("width" to 2, "height" to 2), "bytesPerRow" to 8,
                ),
                op("createTextureView", "id" to 2, "texture" to 1),
                op("beginRenderPass", "colorAttachments" to listOf(mapOf("view" to 2))),
                op("createTextureView", "id" to 3, "texture" to 1, "format" to "rgba8unorm-srgb"),
            )
        )

        assertEquals(3, messages(result).size)
        assertEquals(2, messages(result).count { it.contains("cannot write to a shared texture") })
        assertEquals(1, messages(result).count { it.contains("must keep its format rgba8unorm") })
        assertEquals("only the import's own upload reached the backend", 1, fake.count("writeTexture"))
    }

    // --- Sizes -----------------------------------------------------------------------------------

    @Test
    fun `the target size follows the request`() {
        decoder.sourceWidth = 3370
        decoder.sourceHeight = 3917

        val exact = import(1, WGPUSharedTextureRequest(key = "a", name = "a.png", resizeWidth = 100, resizeHeight = 300))
        val byWidth = import(2, WGPUSharedTextureRequest(key = "b", name = "a.png", resizeWidth = 1000))
        val byHeight = import(3, WGPUSharedTextureRequest(key = "c", name = "a.png", resizeHeight = 1000))
        val asIs = import(4, WGPUSharedTextureRequest(key = "d", name = "a.png"))

        assertEquals(listOf(100L to 300L, 1000L to 1163L, 861L to 1000L, 3370L to 3917L), decoder.decodes)
        assertEquals(
            listOf(100L to 300L, 1000L to 1163L, 861L to 1000L, 3370L to 3917L),
            listOf(exact, byWidth, byHeight, asIs).map { it.single()["width"] to it.single()["height"] },
        )
    }

    /** Only the target is held to the texture limit: a source too large for a texture is fine once it is asked for smaller. */
    @Test
    fun `a source past the device limit is taken when it is asked for smaller`() {
        decoder.sourceWidth = 20_000
        decoder.sourceHeight = 10_000

        val asIs = import(1)
        assertEquals(listOf("validation"), kindOf(asIs))
        assertEquals(
            "importSharedTexture: 20000x10000 exceeds maxTextureDimension2D (8192) — pass resizeWidth/resizeHeight",
            messageOf(asIs),
        )
        assertEquals(0, engine.liveSharedTextureCount)

        val smaller = import(2, WGPUSharedTextureRequest(key = "clouds@2048", name = "clouds.png", resizeWidth = 2048))
        assertEquals(mapOf("ok" to true, "width" to 2048L, "height" to 1024L, "format" to "rgba8unorm"), smaller.single())
    }

    @Test
    fun `a requested axis outside the device limit is a validation error that names it`() {
        val tooWide = import(1, WGPUSharedTextureRequest(key = "a", name = "a.png", resizeWidth = 9000))
        assertEquals(
            "importSharedTexture: resizeWidth must be between 1 and maxTextureDimension2D (8192) — got 9000",
            messageOf(tooWide),
        )
        val tooTall = import(2, WGPUSharedTextureRequest(key = "b", name = "a.png", resizeHeight = 100_000))
        assertTrue(messageOf(tooTall), messageOf(tooTall).contains("resizeHeight must be between 1 and"))

        // A request built without the payload's own check (native-only use) is still held to it.
        val zero = import(3, WGPUSharedTextureRequest(key = "c", name = "a.png", resizeWidth = 0))
        assertEquals(listOf("validation"), kindOf(zero))
        assertEquals(emptyList<Pair<Long, Long>>(), decoder.decodes)
    }

    /** A huge one-axis resize on a sliver derives an axis no texture can have. */
    @Test
    fun `a derived axis past the device limit is a validation error`() {
        decoder.sourceWidth = 10
        decoder.sourceHeight = 4000

        val answers = import(1, WGPUSharedTextureRequest(key = "sliver", name = "a.png", resizeWidth = 100))

        assertEquals(listOf("validation"), kindOf(answers))
        assertTrue(messageOf(answers), messageOf(answers).contains("100x40000 exceeds maxTextureDimension2D"))
        assertEquals(0, fake.count("makeTexture"))
    }

    // --- Alpha -----------------------------------------------------------------------------------

    /** The texture's contract is premultiplied alpha, whatever a decoder hands back. */
    @Test
    fun `straight alpha from a decoder is premultiplied before the upload`() {
        decoder.sourceWidth = 2
        decoder.sourceHeight = 1
        decoder.premultiplied = false
        decoder.pixels = byteArrayOf(200.toByte(), 100, 50, 128.toByte(), 10, 20, 30, 255.toByte())

        import(1)

        assertArrayEquals(
            byteArrayOf(100, 50, 25, 128.toByte(), 10, 20, 30, 255.toByte()),
            fake.textureWrites.single().data,
        )
    }

    // --- The asset provider ----------------------------------------------------------------------

    /** The provider's access scope must hold for a texture that is already there. */
    @Test
    fun `the provider is asked even on a hit`() {
        import(1)
        import(2)
        assertEquals(listOf("clouds.png", "clouds.png"), provider.requested)

        provider.missing += "clouds.png"
        val refused = import(3)

        assertEquals(listOf("validation"), kindOf(refused))
        assertEquals("the refusal registered nothing", 2, engine.liveObjectCount)
        assertEquals("and took nothing from those who hold it", 1, engine.liveSharedTextureCount)
    }

    @Test
    fun `importSharedTexture answers exactly once whatever the asset provider does`() {
        fun provider(body: ((WGPUResult<ByteArray>) -> Unit) -> Unit) = object : WGPUAssetProvider {
            override fun loadAsset(name: String, completion: (WGPUResult<ByteArray>) -> Unit) = body(completion)
        }
        val bytes = WGPUResult.Success(byteArrayOf(1))
        var handle = 0L
        fun load(provider: WGPUAssetProvider?) = import(++handle, provider = provider)

        assertEquals(listOf("validation"), kindOf(load(null)))
        assertEquals(listOf(true), load(provider { it(bytes) }).map { it["ok"] })
        assertEquals(listOf(false), load(provider { it(WGPUResult.Failure(WGPUError.validation("no such file"))) }).map { it["ok"] })
        // Calls back twice — one import, not two.
        assertEquals(listOf(true), load(provider { it(bytes); it(bytes) }).map { it["ok"] })
        // Calls back, then throws — the import it started answers for itself.
        assertEquals(listOf(true), load(provider { it(bytes); throw IllegalStateException("late") }).map { it["ok"] })
        // Throws without calling back.
        assertEquals(listOf("backend"), kindOf(load(provider { throw IllegalStateException("no storage permission") })))

        assertEquals("three imports succeeded, each under its own handle", 3, engine.liveObjectCount)
        assertEquals(1, engine.sharedTextureMakeCount)
    }

    // --- The decoder -----------------------------------------------------------------------------

    @Test
    fun `importSharedTexture answers exactly once whatever the decoder does`() {
        val none = WGPUBackendEngine(fake, imageDecoder = null, backgroundExecutor = direct)
        assertEquals(listOf("unsupported"), kindOf(import(1, into = none)))

        provider.bytes = ByteArray(0)
        assertEquals("importSharedTexture: 'clouds.png' is empty", messageOf(import(2)))
        provider.bytes = byteArrayOf(1, 2, 3)

        decoder.sizeFailure = WGPUError.validation("could not decode the image (3B — unsupported format or corrupt data)")
        assertEquals(
            "the asset is named",
            "importSharedTexture could not decode 'clouds.png' (3B — unsupported format or corrupt data)",
            messageOf(import(3)),
        )
        decoder.sizeFailure = null

        decoder.decodeFailure = IllegalArgumentException("bad header")
        assertEquals(listOf("backend"), kindOf(import(4)))

        decoder.decodeFailure = OutOfMemoryError("a 40000x40000 bitmap")
        assertEquals(listOf("out-of-memory"), kindOf(import(5)))
        decoder.decodeFailure = null

        // Fewer bytes than the size it claims — these numbers size an upload.
        decoder.answer = WGPUImageBitmapObject(8, 4, ByteArray(16), 32, premultiplied = true)
        assertEquals(listOf("backend"), kindOf(import(6)))
        decoder.answer = null

        assertEquals(0, fake.count("makeTexture"))
        assertEquals(0, engine.liveSharedTextureCount)
        assertEquals(0, engine.liveObjectCount)

        // None of it left an entry — the key still imports.
        assertEquals(true, import(7).single()["ok"])
    }

    @Test
    fun `an executor that refuses the decode fails every waiter and leaves no entry`() {
        val refusing = WGPUBackendEngine(
            fake, imageDecoder = decoder, backgroundExecutor = { throw RejectedExecutionException("shut down") },
        )

        assertEquals(listOf("backend"), kindOf(import(1, into = refusing)))
        assertEquals(0, refusing.liveSharedTextureCount)
    }

    // --- The backend -----------------------------------------------------------------------------

    /** A natively validating backend reports through its sink, not by throwing. */
    @Test
    fun `what the backend raises while making the texture fails the import and frees what was made`() {
        fake.raiseOn["writeTexture"] = WGPUError.outOfMemory("the device ran out of memory")

        val answers = import(1)

        assertEquals(listOf("out-of-memory"), kindOf(answers))
        assertEquals(1, textures().single().releaseCount)
        assertEquals(0, engine.liveSharedTextureCount)
        assertEquals(0, engine.liveObjectCount)
        // It was the import's error and went out with it — the next batch does not carry it again.
        assertEquals(emptyList<String>(), messages(engine.execute(emptyList())))

        fake.throwOn["makeTexture"] = WGPUError.outOfMemory("failed to create the GPUTexture")
        assertEquals(listOf("out-of-memory"), kindOf(import(2)))
        assertEquals(true, import(3).single()["ok"])
    }

    /** What the validator raised earlier (a resize, a readback) is not the import's to answer for. */
    @Test
    fun `an earlier diagnostic stays on its way to the next batch`() {
        fake.raiseOn["makeOffscreenSurface"] = WGPUError.validation("an earlier complaint")
        engine.attachOffscreenCanvas("c", 4, 4)

        assertEquals(true, import(1).single()["ok"])

        assertEquals(listOf("an earlier complaint"), messages(engine.execute(emptyList())))
    }

    // --- Closing ---------------------------------------------------------------------------------

    @Test
    fun `a closed engine turns an import away without reaching the backend`() {
        import(1)
        engine.close()
        val callsAtClose = fake.calls.size

        assertEquals(listOf("backend"), kindOf(import(2)))
        assertEquals(callsAtClose, fake.calls.size)
        assertEquals(1, textures().single().releaseCount)
    }

    @Test
    fun `an engine closed while the image was decoding answers the waiter and makes nothing`() {
        val pool = Executors.newSingleThreadExecutor()
        try {
            val closing = WGPUBackendEngine(fake, imageDecoder = decoder, backgroundExecutor = pool)
            decoder.gate = CountDownLatch(1)
            val answers = Collections.synchronizedList(ArrayList<Map<String, Any?>>())
            val done = CountDownLatch(1)
            closing.importSharedTexture(1, request, provider) {
                answers += it
                done.countDown()
            }

            closing.close()
            decoder.gate!!.countDown()
            assertTrue(done.await(5, TimeUnit.SECONDS))

            assertEquals(listOf("backend"), kindOf(answers))
            assertEquals(0, fake.count("makeTexture"))
            assertEquals("nothing follows close()", "close", fake.calls.last())
        } finally {
            pool.shutdownNow()
        }
    }

    // --- One waiter's callback --------------------------------------------------------------------

    @Test
    fun `a callback that throws does not cost the other waiters their answer`() {
        val pool = Executors.newSingleThreadExecutor()
        try {
            val waiting = WGPUBackendEngine(fake, imageDecoder = decoder, backgroundExecutor = pool)
            decoder.gate = CountDownLatch(1)
            val second = CountDownLatch(1)
            var answer: Map<String, Any?>? = null
            waiting.importSharedTexture(1, request, provider) { throw IllegalStateException("the page is gone") }
            waiting.importSharedTexture(2, request, provider) {
                answer = it
                second.countDown()
            }

            decoder.gate!!.countDown()
            assertTrue(second.await(5, TimeUnit.SECONDS))

            assertEquals(true, answer?.get("ok"))
            assertEquals("both handles were registered before either was told", 2, waiting.liveObjectCount)
        } finally {
            pool.shutdownNow()
        }
    }
}
