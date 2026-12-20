package org.lynxwebgpu.core

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The engine's wire contract, judged on the host JVM against [FakeBackend] — no GPU, no emulator.
 *
 * What is tested is what only the engine can get wrong: the response shape, error accumulation and
 * scope attribution, deferred errors, frame lifetime, the mapping gate, **when and how often a
 * backend object is released** (the part with no iOS counterpart), the canvas/surface split, and that
 * nothing a backend throws leaves `execute`.
 */
class WGPUBackendEngineTests {
    private val fake = FakeBackend()
    private val engine = WGPUBackendEngine(fake)

    // --- Building command streams ----------------------------------------------------------------

    private fun op(name: String, vararg fields: Pair<String, Any?>): Map<String, Any?> = mapOf("op" to name, *fields)

    private fun execute(vararg commands: Map<String, Any?>, present: Boolean = true): Map<String, Any?> =
        engine.execute(commands.toList(), present)

    private fun createBuffer(id: Int, size: Int = 16, usage: Int = UNIFORM or COPY_DST) =
        op("createBuffer", "id" to id, "size" to size, "usage" to usage)

    private fun createSampler(id: Int) = op("createSampler", "id" to id)

    private fun writeBuffer(buffer: Int) = op("writeBuffer", "buffer" to buffer, "data" to listOf(1, 2, 3, 4))

    private fun pass(view: Int) = op("beginRenderPass", "colorAttachments" to listOf(mapOf("view" to view)))

    private fun acquire(id: Int, canvas: String = "c") = op("getCurrentTexture", "id" to id, "canvas" to canvas)

    private fun view(id: Int, texture: Int) = op("createTextureView", "id" to id, "texture" to texture)

    /**
     * Everything a draw needs, under fixed handles: module 1, render pipeline 2, bind group layout 3,
     * uniform buffer 4, bind group 5, vertex buffer 6, texture 7, its view 8.
     */
    private fun setUpDrawState() {
        assertOk(
            execute(
                op("createShaderModule", "id" to 1, "code" to "@vertex fn main() {}"),
                op("createRenderPipeline", "id" to 2, "layout" to "auto", "vertex" to mapOf("module" to 1)),
                op(
                    "createBindGroupLayout", "id" to 3,
                    "entries" to listOf(mapOf("binding" to 0, "visibility" to 1, "buffer" to mapOf<String, Any?>())),
                ),
                createBuffer(4),
                op(
                    "createBindGroup", "id" to 5, "layout" to 3,
                    "entries" to listOf(mapOf("binding" to 0, "resource" to mapOf("buffer" to 4))),
                ),
                createBuffer(6, usage = VERTEX),
                op("createTexture", "id" to 7, "size" to listOf(4, 4), "format" to "rgba8unorm", "usage" to 0x10),
                view(8, texture = 7),
            )
        )
    }

    // --- Reading responses -----------------------------------------------------------------------

    @Suppress("UNCHECKED_CAST")
    private fun errors(result: Map<String, Any?>): List<Map<String, Any?>> =
        result["errors"] as? List<Map<String, Any?>> ?: emptyList()

    private fun messages(result: Map<String, Any?>): List<String> = errors(result).map { it["message"] as String }

    private fun assertOk(result: Map<String, Any?>) {
        assertEquals("unexpected errors: ${errors(result)}", true, result["ok"])
        assertFalse(result.containsKey("errors"))
    }

    /** Runs a block on another thread and fails if it does not come back — a lock left held shows up here. */
    private fun onAnotherThread(block: () -> Unit) {
        var failure: Throwable? = null
        val thread = Thread {
            try {
                block()
            } catch (error: Throwable) {
                failure = error
            }
        }
        thread.start()
        thread.join(5_000)
        assertFalse("the call never returned — the engine's lock is still held", thread.isAlive)
        failure?.let { throw it }
    }

    // --- 1. Response shape -----------------------------------------------------------------------

    @Test
    fun `an empty batch answers with ok, commandCount and objects only`() {
        val result = execute()

        assertEquals(setOf("ok", "commandCount", "objects"), result.keys)
        assertEquals(true, result["ok"])
        assertEquals(0L, result["commandCount"])
        assertEquals(0L, result["objects"])
    }

    @Test
    fun `errors, canvases and errorScopes ride along only when there is something in them`() {
        engine.attachOffscreenCanvas("c", 32, 16)

        val result = execute(
            op("configureCanvas", "canvas" to "c", "format" to "rgba8unorm"),
            op("draw", "vertexCount" to 3),
            op("popErrorScope"),
            createSampler(1),
        )

        assertEquals(setOf("ok", "commandCount", "objects", "errors", "canvases", "errorScopes"), result.keys)
        assertEquals(false, result["ok"])
        assertEquals(4L, result["commandCount"])
        assertEquals(1L, result["objects"])
        assertEquals(mapOf("c" to mapOf("width" to 32L, "height" to 16L)), result["canvases"])
        // A pop with no push is a rejection, not an error object.
        assertEquals(listOf(mapOf("rejected" to true)), result["errorScopes"])
    }

    @Test
    fun `a payload without commands is a top-level failure`() {
        val result = engine.execute(mapOf("present" to true))

        assertEquals(false, result["ok"])
        assertEquals("commands", errors(result).single()["path"])
        assertFalse(result.containsKey("commandCount"))
    }

    // --- 2. Errors do not stop execution ---------------------------------------------------------

    @Test
    fun `a failing command is reported with its position and the batch carries on`() {
        val result = execute(createSampler(1), op("draw", "vertexCount" to 3), createSampler(2))

        assertEquals(false, result["ok"])
        val error = errors(result).single()
        assertEquals("validation", error["kind"])
        assertEquals("no render pass has begun (call beginRenderPass first)", error["message"])
        assertEquals("commands[1].draw", error["path"])
        // The commands on either side of it ran.
        assertEquals(2, fake.count("makeSampler"))
        assertEquals(2L, result["objects"])
        assertEquals(3L, result["commandCount"])
    }

    @Test
    fun `an error that already names a field keeps its own path`() {
        val result = execute(writeBuffer(99))

        assertEquals("commands[0].buffer", errors(result).single()["path"])
        assertTrue(messages(result).single().contains("does not exist"))
    }

    @Test
    fun `an unknown op is unsupported, and the ops around it still run`() {
        val result = execute(createSampler(1), op("teleport"), createSampler(2))

        assertEquals("unsupported", errors(result).single()["kind"])
        assertEquals(2, fake.count("makeSampler"))
    }

    // --- 3. Per-command scope attribution --------------------------------------------------------

    @Test
    fun `a validator diagnostic is filed with the scope open when its command ran`() {
        fake.raiseOn["makeSampler"] = WGPUError.validation("the sampler is wrong")

        val result = execute(
            op("pushErrorScope", "filter" to "validation"),
            createSampler(1),
            op("popErrorScope"),
            createBuffer(2),
        )

        // Caught by the scope that was open at `createSampler` — not leaked to `errors` because the
        // scope had already been popped by the time the batch ended.
        assertOk(result)
        val scopes = result["errorScopes"] as List<*>
        assertEquals(1, scopes.size)
        assertEquals("the sampler is wrong", (scopes[0] as Map<*, *>)["message"])
    }

    @Test
    fun `a diagnostic raised after the pop is not the popped scope's`() {
        fake.raiseOn["makeBuffer"] = WGPUError.validation("the buffer is wrong")

        val result = execute(
            op("pushErrorScope", "filter" to "validation"),
            createSampler(1),
            op("popErrorScope"),
            createBuffer(2),
        )

        assertEquals(listOf<Any?>(null), result["errorScopes"])
        assertEquals(listOf("the buffer is wrong"), messages(result))
    }

    @Test
    fun `a push whose filter does not decode still takes its place on the stack`() {
        val result = execute(
            op("pushErrorScope", "filter" to "validation"),
            op("pushErrorScope", "filter" to "bogus"),
            op("popErrorScope"),
            op("popErrorScope"),
        )

        // The inner pop takes the placeholder (clean); the decode failure itself went to the outer
        // scope. Had the bad push been skipped, the inner pop would have taken the outer scope.
        val scopes = result["errorScopes"] as List<*>
        assertEquals(2, scopes.size)
        assertNull(scopes[0])
        assertTrue(((scopes[1] as Map<*, *>)["message"] as String).contains("bogus"))
        assertOk(result)
    }

    @Test
    fun `an error scope outlives the batch that opened it`() {
        assertOk(execute(op("pushErrorScope", "filter" to "validation")))

        val result = execute(op("draw", "vertexCount" to 3), op("popErrorScope"))

        assertOk(result)
        assertEquals(
            "no render pass has begun (call beginRenderPass first)",
            ((result["errorScopes"] as List<*>)[0] as Map<*, *>)["message"],
        )
    }

    @Test
    fun `late diagnostics meet the scopes open at the end of the batch`() {
        fake.batchDiagnostics += WGPUError.validation("the encoder is invalid")

        val result = execute(op("pushErrorScope", "filter" to "validation"), createSampler(1))
        assertOk(result)

        val popped = execute(op("popErrorScope"))
        assertEquals("the encoder is invalid", ((popped["errorScopes"] as List<*>)[0] as Map<*, *>)["message"])
    }

    @Test
    fun `a cascading echo is dropped when its root error is in the same result`() {
        fake.batchDiagnostics += WGPUError.validation("the root cause")
        fake.batchDiagnostics += WGPUError.validation("[Invalid Buffer] is invalid due to a previous error")
        assertEquals(listOf("the root cause"), messages(execute()))

        // Alone, the echo is all there is to report.
        fake.batchDiagnostics += WGPUError.validation("[Invalid Buffer] is invalid due to a previous error")
        assertEquals(1, messages(execute()).size)
    }

    // --- 4. Deferred errors ----------------------------------------------------------------------

    @Test
    fun `a failure delivered by submit's completion surfaces in the next batch`() {
        fake.completeSubmitsImmediately = false

        assertOk(execute(createBuffer(1, usage = COPY_DST), writeBuffer(1)))
        assertEquals(listOf(true), fake.submits)

        fake.completeSubmits(WGPUError.backend("the GPU gave up"))

        val next = execute()
        assertEquals(false, next["ok"])
        assertEquals(listOf("the GPU gave up"), messages(next))
        assertEquals("backend", errors(next).single()["kind"])
        // Reported once.
        assertOk(execute())
    }

    @Test
    fun `a deferred failure is caught by a scope that is open when the next batch starts`() {
        fake.completeSubmitsImmediately = false
        assertOk(execute(op("pushErrorScope", "filter" to "internal"), createBuffer(1, usage = COPY_DST), writeBuffer(1)))
        fake.completeSubmits(WGPUError.backend("the GPU gave up"))

        val next = execute(op("popErrorScope"))

        assertOk(next)
        assertEquals("the GPU gave up", ((next["errorScopes"] as List<*>)[0] as Map<*, *>)["message"])
    }

    // --- 5. Frame lifetime -----------------------------------------------------------------------

    @Test
    fun `frame-scoped handles outlive a mid-frame batch and expire at present`() {
        engine.attachOffscreenCanvas("c", 8, 8)

        assertOk(execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass"), present = false))

        // Submitted, not presented — the surface texture and its view are still there.
        assertEquals(listOf(false), fake.submits)
        assertEquals(emptyList<String>(), fake.presented)
        assertEquals(2, engine.liveObjectCount)
        val texture = fake.created("frameTexture").single()
        val textureView = fake.created("view").single()
        assertEquals(0, texture.releaseCount)
        assertEquals(0, textureView.releaseCount)

        // The frame's closing batch draws on the same view, then presents.
        assertOk(execute(pass(view = 2), op("endPass")))

        assertEquals(listOf(false, true), fake.submits)
        assertEquals(listOf("c"), fake.presented)
        assertEquals(0, engine.liveObjectCount)
        // Expired means released too — each exactly once.
        assertEquals(1, texture.releaseCount)
        assertEquals(1, textureView.releaseCount)

        val after = execute(view(3, texture = 1), pass(view = 2))
        assertEquals(2, errors(after).size)
        assertTrue(messages(after).all { it.contains("does not exist") })
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    @Test
    fun `a tick's empty closing batch presents what a mid-frame batch acquired`() {
        engine.attachOffscreenCanvas("c", 8, 8)
        assertOk(execute(acquire(1), present = false))
        // Nothing to submit, so nothing was presented and the handle is still alive.
        assertEquals(emptyList<Boolean>(), fake.submits)
        assertEquals(1, engine.liveObjectCount)

        assertOk(execute())

        assertEquals(1, fake.count("ensureSubmittableWork"))
        assertEquals(listOf(true), fake.submits)
        assertEquals(listOf("c"), fake.presented)
        assertEquals(0, engine.liveObjectCount)
    }

    @Test
    fun `a closing batch with only bookkeeping still presents a frame drawn mid-frame`() {
        engine.attachOffscreenCanvas("c", 8, 8)
        assertOk(execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass"), present = false))

        // The tick's last flush carries one command that produces no GPU work.
        assertOk(execute(createSampler(3)))

        assertEquals(listOf(false, true), fake.submits)
        assertEquals(listOf("c"), fake.presented)
        assertEquals(1, engine.liveObjectCount)   // the sampler
    }

    @Test
    fun `a batch that only acquired presents nothing, and the next frame reclaims it`() {
        engine.attachOffscreenCanvas("c", 8, 8)

        // A frame that hit an error before its first encoder: acquired, never drawn.
        execute(acquire(1), op("draw", "vertexCount" to 3))

        assertEquals(emptyList<Boolean>(), fake.submits)
        assertEquals(emptyList<String>(), fake.presented)
        assertEquals(1, engine.liveObjectCount)
        val stale = fake.created("frameTexture").single()

        // The next frame asks the same canvas again — the stale frame is handed back first.
        assertOk(execute(acquire(2), view(3, texture = 2), pass(view = 3), op("endPass")))

        val surface = fake.created("surface").single().name
        val reclaimed = fake.indexOf("discardAcquiredFrame(c)")
        assertTrue(reclaimed in 0 until fake.calls.lastIndexOf("acquireFrameTexture($surface)"))
        assertEquals(1, stale.releaseCount)
        assertEquals(listOf("c"), fake.presented)
        assertEquals(0, engine.liveObjectCount)
    }

    @Test
    fun `reclaiming one canvas's stale frame leaves another canvas's frame alone`() {
        engine.attachOffscreenCanvas("a", 8, 8)
        engine.attachOffscreenCanvas("b", 8, 8)
        execute(acquire(1, canvas = "a"), acquire(2, canvas = "b"), present = false)

        // Canvas a starts over; canvas b's handle from the earlier batch must still resolve.
        val result = execute(acquire(3, canvas = "a"), view(4, texture = 2), present = false)

        assertOk(result)
        assertEquals(1, fake.calls.count { it == "discardAcquiredFrame(a)" })
        assertEquals(0, fake.calls.count { it == "discardAcquiredFrame(b)" })
    }

    @Test
    fun `a presented frame is counted in flight until its completion arrives`() {
        fake.completeSubmitsImmediately = false
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 8, 8)

        assertOk(execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass")))
        assertEquals(1, engine.frameCoordinator.framesInFlight("c"))

        fake.completeSubmits()
        assertEquals(0, engine.frameCoordinator.framesInFlight("c"))
    }

    @Test
    fun `a mid-frame submit is not counted as a frame`() {
        fake.completeSubmitsImmediately = false
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 8, 8)

        assertOk(execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass"), present = false))

        assertEquals(0, engine.frameCoordinator.framesInFlight("c"))
    }

    // --- 6. Mapping gate -------------------------------------------------------------------------

    @Test
    fun `a buffer being read is kept out of queue work until it is unmapped`() {
        assertOk(execute(createBuffer(1, usage = MAP_READ or COPY_DST)))
        val completions = ArrayList<Map<String, Any?>>()
        engine.readBuffer(1, 0, null) { completions += it }
        assertEquals(1, fake.count("readBuffer"))

        val rejected = execute(writeBuffer(1))

        assertTrue(messages(rejected).single().contains("is mapped and cannot be used in queue work"))
        assertEquals("commands[0].buffer", errors(rejected).single()["path"])
        assertEquals(0, fake.count("writeBuffer"))

        // The same batch can unmap and then write.
        assertOk(execute(op("unmapBuffer", "buffer" to 1), writeBuffer(1)))
        assertEquals(1, fake.count("writeBuffer"))

        // The read that was pending when unmap came is over: its completion reports the abort, once.
        fake.deliverReads()
        assertEquals(1, completions.size)
        assertEquals(false, completions[0]["ok"])
    }

    @Test
    fun `a second mapAsync on a mapped buffer is rejected and the first one still completes`() {
        assertOk(execute(createBuffer(1, usage = MAP_READ or COPY_DST)))
        val first = ArrayList<Map<String, Any?>>()
        val second = ArrayList<Map<String, Any?>>()
        engine.readBuffer(1, 0, null) { first += it }

        engine.readBuffer(1, 0, null) { second += it }

        assertTrue((((second.single()["errors"] as List<*>)[0] as Map<*, *>)["message"] as String).contains("already mapped"))
        fake.deliverReads(WGPUResult.Success(byteArrayOf(9, 8, 7, 6)))
        assertEquals(true, first.single()["ok"])
        assertEquals(4L, first.single()["byteLength"])
        assertArrayEquals(byteArrayOf(9, 8, 7, 6), first.single()["data"] as ByteArray)
    }

    @Test
    fun `a failed read leaves the buffer unmapped`() {
        assertOk(execute(createBuffer(1, usage = MAP_READ or COPY_DST)))
        val completions = ArrayList<Map<String, Any?>>()
        engine.readBuffer(1, 0, null) { completions += it }

        fake.deliverReads(WGPUResult.Failure(WGPUError.backend("the device is gone")))

        assertEquals(false, completions.single()["ok"])
        assertOk(execute(writeBuffer(1)))
    }

    @Test
    fun `a read out of range sets up no mapping`() {
        assertOk(execute(createBuffer(1, size = 16, usage = MAP_READ or COPY_DST)))
        val completions = ArrayList<Map<String, Any?>>()

        engine.readBuffer(1, 8, 16) { completions += it }
        engine.readBuffer(1, Long.MIN_VALUE, null) { completions += it }
        engine.readBuffer(1, 4, Long.MAX_VALUE) { completions += it }

        assertEquals(3, completions.size)
        assertTrue(completions.all { it["ok"] == false })
        assertEquals(0, fake.count("readBuffer"))
        assertOk(execute(writeBuffer(1)))
    }

    @Test
    fun `a write mapping's bytes are written back before the mapping is released`() {
        assertOk(execute(createBuffer(1, usage = MAP_WRITE or COPY_SRC)))
        engine.readBuffer(1, 8, 8) {}
        assertEquals(1, fake.count("mapBufferForWrite"))
        fake.deliverReads()
        fake.calls.clear()

        assertOk(execute(op("unmapBuffer", "buffer" to 1, "offset" to 8, "data" to List(8) { it })))

        val buffer = fake.created("buffer").single().name
        assertEquals(listOf("writeMappedBuffer($buffer)", "unmapBuffer($buffer)"), fake.calls.filter { it.contains(buffer) })
    }

    @Test
    fun `a write-back outside the mapped range is rejected and the mapping is released anyway`() {
        assertOk(execute(createBuffer(1, usage = MAP_WRITE or COPY_SRC)))
        engine.readBuffer(1, 8, 8) {}
        fake.deliverReads()

        val result = execute(op("unmapBuffer", "buffer" to 1, "offset" to 0, "data" to List(8) { it }))

        assertTrue(messages(result).single().contains("outside the mapped range"))
        assertEquals(0, fake.count("writeMappedBuffer"))
        assertEquals(1, fake.count("unmapBuffer"))
        // Unmapped: it can be mapped again.
        val again = ArrayList<Map<String, Any?>>()
        engine.readBuffer(1, 0, 8) { again += it }
        assertEquals(0, again.size)
        assertEquals(2, fake.count("mapBufferForWrite"))
    }

    @Test
    fun `a draw with a bind group holding a mapped buffer is rejected`() {
        setUpDrawState()
        assertOk(execute(createBuffer(10, usage = MAP_READ or COPY_DST), op(
            "createBindGroup", "id" to 11, "layout" to 3,
            "entries" to listOf(mapOf("binding" to 0, "resource" to mapOf("buffer" to 10))),
        )))
        engine.readBuffer(10, 0, null) {}

        val result = execute(
            pass(view = 8), op("setPipeline", "pipeline" to 2),
            op("setBindGroup", "index" to 0, "bindGroup" to 11),
            op("draw", "vertexCount" to 3), op("endPass"),
        )

        assertEquals(listOf("cannot draw with a bind group holding a mapped buffer (call unmap() first)"), messages(result))
        assertEquals(0, fake.count("draw"))
    }

    @Test
    fun `a queue write is accepted while a pass is open`() {
        setUpDrawState()

        assertOk(execute(pass(view = 8), writeBuffer(4), op("endPass")))

        val begun = fake.indexOf("beginRenderPass(${fake.created("view").single().name})")
        assertTrue(begun in 0 until fake.calls.indexOfFirst { it.startsWith("writeBuffer(") })
    }

    // --- 7. Releasing ----------------------------------------------------------------------------

    @Test
    fun `an object destroyed mid-batch is released after the batch's last backend call, once`() {
        setUpDrawState()
        val group = fake.created("bindGroup").single()
        val vertexBuffer = fake.created("buffer")[1]
        fake.calls.clear()

        val result = execute(
            pass(view = 8),
            op("setPipeline", "pipeline" to 2),
            op("setBindGroup", "index" to 0, "bindGroup" to 5),
            op("setVertexBuffer", "slot" to 0, "buffer" to 6),
            op("destroy", "id" to 5),
            op("destroy", "id" to 6),
            op("draw", "vertexCount" to 3),
            op("endPass"),
        )

        assertOk(result)
        // The draw handed both destroyed objects to the backend — alive.
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
        assertTrue(fake.indexOf("applyBindGroup(${group.name})") >= 0)
        assertTrue(fake.indexOf("applyVertexBuffer(${vertexBuffer.name})") >= 0)
        assertTrue(fake.indexOf("draw") < fake.indexOf("release(${group.name})"))
        // Released only once the batch was submitted and its late diagnostics collected.
        assertTrue(fake.indexOf("submit") < fake.indexOf("release(${group.name})"))
        assertTrue(fake.indexOf("collectBatchDiagnostics") < fake.indexOf("release(${group.name})"))
        assertTrue(fake.indexOf("collectBatchDiagnostics") < fake.indexOf("release(${vertexBuffer.name})"))
        assertEquals(1, group.releaseCount)
        assertEquals(1, vertexBuffer.releaseCount)

        // Nothing is released a second time by later batches.
        execute()
        execute(op("destroy", "id" to 5))
        assertEquals(1, group.releaseCount)
        assertEquals(1, vertexBuffer.releaseCount)
    }

    @Test
    fun `reset releases everything alive, each once`() {
        setUpDrawState()
        engine.attachOffscreenCanvas("c", 8, 8)
        execute(acquire(20), view(21, texture = 20), present = false)
        val alive = fake.objects.filter { it.kind != "surface" }
        assertEquals(10, alive.size)
        assertTrue(alive.all { it.releaseCount == 0 })

        engine.reset()

        assertEquals(0, engine.liveObjectCount)
        assertEquals(alive.map { it.name to 1 }, alive.map { it.name to it.releaseCount })
        // A canvas belongs to the UI tree, not to the device: its surface stays.
        assertEquals(0, fake.created("surface").single().releaseCount)

        engine.reset()
        assertTrue(alive.all { it.releaseCount == 1 })
    }

    @Test
    fun `reset forgets surface-less canvases and every stored configuration, and keeps surfaces`() {
        // An ownerless entry: its configure arrived after the element was already detached.
        assertOk(execute(op("configureCanvas", "canvas" to "ownerless", "format" to "rgba16float")))
        // An element still alive, waiting for its surface.
        engine.attachCanvas("waiting")
        // A canvas on screen, configured by the page that is about to leave.
        engine.attachCanvas("shown")
        engine.setCanvasSurface("shown", Any(), 64, 64)
        assertOk(execute(op("configureCanvas", "canvas" to "shown", "format" to "rgba16float")))
        val shown = fake.created("surface").single()

        engine.reset()

        assertEquals(listOf("shown"), engine.registeredSurfaceIdentifiers)
        assertEquals(0, shown.releaseCount)
        assertEquals(listOf("canvas 'ownerless' is not registered"), messages(execute(acquire(1, canvas = "ownerless"))))
        assertEquals(false, engine.canvasInfo("ownerless")["ok"])

        // The next page's first surface under the same id does not get the old page's configuration …
        engine.setCanvasSurface("ownerless", Any(), 8, 8)
        engine.setCanvasSurface("shown", Any(), 32, 32)
        val (_, reborn, replaced) = fake.created("surface")
        assertEquals(emptyList<WGPUCanvasConfiguration>(), reborn.configurations)
        assertEquals(emptyList<WGPUCanvasConfiguration>(), replaced.configurations)
        // … and an element that was only waiting gets its entry back with its surface.
        engine.setCanvasSurface("waiting", Any(), 16, 16)
        assertEquals(listOf("ownerless", "shown", "waiting"), engine.registeredSurfaceIdentifiers)
        assertOk(execute(acquire(2, canvas = "waiting"), view(3, texture = 2), pass(view = 3), op("endPass")))
    }

    @Test
    fun `overwriting a handle releases the object it displaced`() {
        assertOk(execute(createSampler(1)))
        val first = fake.created("sampler").single()

        assertOk(execute(createSampler(1)))

        val second = fake.created("sampler")[1]
        assertEquals(1, first.releaseCount)
        assertEquals(0, second.releaseCount)
        assertEquals(1, engine.liveObjectCount)
    }

    @Test
    fun `a frame-scoped handle JS destroyed itself is not released again at expiry`() {
        engine.attachOffscreenCanvas("c", 8, 8)

        assertOk(
            execute(
                acquire(1), view(2, texture = 1), view(3, texture = 1),
                pass(view = 3), op("endPass"),
                op("destroy", "id" to 2),
                present = false,
            )
        )
        val destroyed = fake.created("view")[0]
        assertEquals(1, destroyed.releaseCount)

        assertOk(execute(pass(view = 3), op("endPass")))

        val frame = listOf(destroyed, fake.created("view")[1], fake.created("frameTexture").single())
        assertEquals(listOf(1, 1, 1), frame.map { it.releaseCount })
    }

    @Test
    fun `a surface texture the backend hands back twice in one frame is released once`() {
        fake.reuseFrameTexture = true
        engine.attachOffscreenCanvas("c", 8, 8)

        // Two handles, one backend object. Destroying the first handle must not release it while
        // the second still names it.
        assertOk(
            execute(
                acquire(1), acquire(2), op("destroy", "id" to 1),
                view(3, texture = 2), pass(view = 3), op("endPass"),
                present = false,
            )
        )
        val texture = fake.created("frameTexture").single()
        assertEquals(0, texture.releaseCount)

        assertOk(execute(pass(view = 3), op("endPass")))

        assertEquals(1, texture.releaseCount)
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    @Test
    fun `a surface texture destroyed and acquired again in one batch is released once`() {
        fake.reuseFrameTexture = true
        engine.attachOffscreenCanvas("c", 8, 8)

        assertOk(
            execute(
                acquire(1), op("destroy", "id" to 1), acquire(2),
                view(3, texture = 2), pass(view = 3), op("endPass"),
            )
        )

        assertEquals(1, fake.created("frameTexture").single().releaseCount)
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    @Test
    fun `a release that throws does not stop the others`() {
        assertOk(execute(createSampler(1), createSampler(2), createSampler(3)))
        val samplers = fake.created("sampler")
        samplers[0].releaseFailure = IllegalStateException("already closed")

        val result = execute(op("destroy", "id" to 1), op("destroy", "id" to 2), op("destroy", "id" to 3))

        assertOk(result)
        assertEquals(listOf(1, 1, 1), samplers.map { it.releaseCount })
    }

    @Test
    fun `a reset from inside a batch does not pull objects out from under the open pass`() {
        setUpDrawState()
        // A host that resets from a callback while the batch is still running.
        fake.runOn["applyBindGroup"] = { engine.reset() }

        execute(
            pass(view = 8),
            op("setPipeline", "pipeline" to 2),
            op("setBindGroup", "index" to 0, "bindGroup" to 5),
            op("setVertexBuffer", "slot" to 0, "buffer" to 6),
            op("draw", "vertexCount" to 3),
            op("endPass"),
        )

        // The vertex buffer and the draw came after the reset, and nothing they used was dead yet.
        assertTrue(fake.count("applyVertexBuffer") == 1 && fake.count("draw") == 1)
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
        assertTrue(fake.objects.all { it.releaseCount == 1 })
    }

    @Test
    fun `an image bitmap in the registry is discarded without a release`() {
        val decoding = WGPUBackendEngine(fake, imageDecoder = decoder { bitmap(2, 2) }, backgroundExecutor = direct)
        decoding.decodeImage(1, ByteArray(1), null, WGPUImageDecodeOptions(), null) {}
        assertEquals(1, decoding.liveObjectCount)

        assertEquals(true, decoding.execute(listOf(op("destroy", "id" to 1)))["ok"])

        assertEquals(0, decoding.liveObjectCount)
        assertEquals(0, fake.calls.count { it.startsWith("release(") })
    }

    @Test
    fun `a shared texture is never released by the engine and cannot be written`() {
        val shared = fake.makeTexture(textureDescriptor()) as FakeBackend.FakeObject
        engine.registerSharedTexture(shared, 1, WGPUTextureFormat.Rgba8unorm, WGPUExtent3D(4, 4))

        val result = execute(
            op("writeTexture", "texture" to 1, "data" to List(64) { 0 }, "size" to listOf(4, 4)),
            view(2, texture = 1),
            pass(view = 2),
            op("destroy", "id" to 1),
        )

        assertEquals(2, errors(result).size)
        assertTrue(messages(result).all { it.contains("cannot write to a shared texture") })
        assertEquals(0, fake.count("writeTexture"))
        assertEquals(0, fake.count("beginRenderPass"))
        assertEquals(0, shared.releaseCount)
    }

    // --- 8. Canvas -------------------------------------------------------------------------------

    @Test
    fun `a configure that arrives before the surface is remembered and applied when it comes`() {
        engine.attachCanvas("c")

        val result = execute(op("configureCanvas", "canvas" to "c", "format" to "rgba8unorm"))

        assertOk(result)
        // Nothing to measure yet, so nothing is reported — see the next test for why not 0×0.
        assertFalse(result.containsKey("canvases"))
        assertEquals(0, fake.count("configureSurface"))

        val platformSurface = Any()
        engine.setCanvasSurface("c", platformSurface, 100, 50)

        val surface = fake.created("surface").single()
        assertTrue(surface.platformSurface === platformSurface)
        assertEquals(listOf(WGPUTextureFormat.Rgba8unorm), surface.configurations.map { it.format })
        assertTrue(fake.indexOf("makeSurface") < fake.indexOf("configureSurface(${surface.name})"))
        // And the canvas now reports its real size.
        assertEquals(mapOf("c" to mapOf("width" to 100L, "height" to 50L)), execute(acquire(1))["canvases"])
    }

    @Test
    fun `a canvas with no surface is left out of the response's canvases`() {
        // The shim caches whatever size a response carries, zero included, and a scene that skips
        // zero-sized frames would then never draw again — so a size that does not exist is not sent.
        engine.attachCanvas("pending")
        engine.attachCanvas("gone")
        engine.setCanvasSurface("gone", Any(), 64, 64)
        engine.releaseCanvasSurface("gone")
        engine.attachOffscreenCanvas("ready", 32, 16)

        // Only surface-less canvases touched: the key itself is absent (the omission rule).
        val none = execute(
            op("configureCanvas", "canvas" to "pending"),
            op("configureCanvas", "canvas" to "gone"),
            acquire(1, canvas = "pending"),
            acquire(2, canvas = "gone"),
        )
        assertFalse(none.containsKey("canvases"))
        assertEquals(2, errors(none).size)
        assertEquals(0, fake.count("surfaceReport"))

        // Touched together with one that has a surface: that one alone is reported.
        val mixed = execute(
            op("configureCanvas", "canvas" to "pending"),
            op("configureCanvas", "canvas" to "ready"),
        )
        assertOk(mixed)
        assertEquals(mapOf("ready" to mapOf("width" to 32L, "height" to 16L)), mixed["canvases"])

        // Once its surface is there, the canvas reports like any other.
        engine.setCanvasSurface("pending", Any(), 100, 50)
        val arrived = execute(acquire(3, canvas = "pending"))
        assertEquals(mapOf("pending" to mapOf("width" to 100L, "height" to 50L)), arrived["canvases"])
    }

    @Test
    fun `a surface that cannot be measured is left out of canvases and the failure is reported`() {
        engine.attachOffscreenCanvas("c", 32, 16)
        fake.throwOn["surfaceReport"] = IllegalStateException("the swapchain is gone")

        val result = execute(op("configureCanvas", "canvas" to "c"))

        assertFalse(result.containsKey("canvases"))
        assertEquals(listOf("backend"), errors(result).map { it["kind"] })
    }

    @Test
    fun `a configure that outruns the element is kept for it`() {
        // The JS thread's first batch can beat the UI thread's `attachCanvas`; JS configures only once.
        val result = execute(op("configureCanvas", "canvas" to "c", "format" to "rgba16float"))

        assertOk(result)
        assertFalse(result.containsKey("canvases"))
        assertEquals(0, fake.count("configureSurface"))
        assertEquals(listOf("c"), engine.registeredSurfaceIdentifiers)

        // The element arrives, then its surface — and finds the configuration waiting.
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)

        val surface = fake.created("surface").single()
        assertEquals(listOf(WGPUTextureFormat.Rgba16float), surface.configurations.map { it.format })
        assertOk(execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass")))
    }

    @Test
    fun `a configure for a canvas no element carries waits without an error`() {
        assertOk(execute(op("configureCanvas", "canvas" to "typo")))

        // Where the misspelling shows: the canvas never gets a surface, and the message says what to look for.
        assertEquals(
            listOf(
                "canvas 'typo' has no surface right now (no <webgpu-canvas canvas-id=\"typo\"> " +
                    "has put one under it yet, or the app is in the background)"
            ),
            messages(execute(acquire(1, canvas = "typo"))),
        )
        assertEquals(mapOf("ok" to true, "width" to 0L, "height" to 0L, "format" to "bgra8unorm"), engine.canvasInfo("typo"))

        // Detaching forgets it like any other canvas, configuration and all.
        engine.detachCanvas("typo")
        assertEquals(listOf("canvas 'typo' is not registered"), messages(execute(acquire(2, canvas = "typo"))))
        engine.setCanvasSurface("typo", Any(), 8, 8)
        assertEquals(emptyList<WGPUCanvasConfiguration>(), fake.created("surface").single().configurations)
    }

    @Test
    fun `getCurrentTexture on a canvas with no surface is rejected in its own words`() {
        engine.attachCanvas("c")

        val result = execute(acquire(1))

        assertEquals(
            listOf(
                "canvas 'c' has no surface right now (no <webgpu-canvas canvas-id=\"c\"> " +
                    "has put one under it yet, or the app is in the background)"
            ),
            messages(result),
        )
        assertEquals("validation", errors(result).single()["kind"])
        assertEquals(0, fake.count("acquireFrameTexture"))
        assertEquals(0, engine.liveObjectCount)
        assertFalse(result.containsKey("canvases"))

        assertEquals(listOf("canvas 'ghost' is not registered"), messages(execute(acquire(2, canvas = "ghost"))))
    }

    @Test
    fun `releaseCanvasSurface has released the surface by the time it returns`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        assertOk(execute(op("configureCanvas", "canvas" to "c"), acquire(1), view(2, texture = 1), present = false))
        val surface = fake.created("surface").single()
        fake.calls.clear()

        engine.releaseCanvasSurface("c")

        assertEquals(1, surface.releaseCount)
        // The frame acquired from it went first: handed back, its handles expired and released.
        assertEquals(
            listOf(
                "discardAcquiredFrame(c)",
                "release(${fake.created("frameTexture").single().name})",
                "release(${fake.created("view").single().name})",
                "release(${surface.name})",
            ),
            fake.calls,
        )
        assertEquals(0, engine.liveObjectCount)
        // The canvas is still attached — only without a surface.
        assertTrue(messages(execute(acquire(3))).single().contains("has no surface right now"))

        engine.releaseCanvasSurface("c")
        assertEquals(1, surface.releaseCount)
    }

    @Test
    fun `a new surface gets the configuration again`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        assertOk(execute(op("configureCanvas", "canvas" to "c", "format" to "rgba16float", "alphaMode" to "premultiplied")))
        engine.releaseCanvasSurface("c")

        engine.setCanvasSurface("c", Any(), 32, 32)

        val (first, second) = fake.created("surface")
        assertEquals(1, first.releaseCount)
        assertEquals(0, second.releaseCount)
        val reapplied = second.configurations.single()
        assertEquals(WGPUTextureFormat.Rgba16float, reapplied.format)
        assertEquals(WGPUCanvasAlphaMode.Premultiplied, reapplied.alphaMode)
        assertOk(execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass")))
    }

    // --- What the element's view reads (canvasConfiguration + listener) — issue #19 ---------------

    @Test
    fun `canvasConfiguration answers what JS configured, with or without a surface`() {
        assertNull(engine.canvasConfiguration("c"))
        engine.attachCanvas("c")
        assertNull(engine.canvasConfiguration("c"))

        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied")))
        assertEquals(WGPUCanvasAlphaMode.Premultiplied, engine.canvasConfiguration("c")?.alphaMode)

        // A surface coming and going keeps it — the view keeps compositing the same way.
        engine.setCanvasSurface("c", Any(), 64, 64)
        engine.releaseCanvasSurface("c")
        assertEquals(WGPUCanvasAlphaMode.Premultiplied, engine.canvasConfiguration("c")?.alphaMode)

        // A configure with no alphaMode is "opaque" (the spec default), not "unchanged".
        assertOk(execute(op("configureCanvas", "canvas" to "c")))
        assertEquals(WGPUCanvasAlphaMode.Opaque, engine.canvasConfiguration("c")?.alphaMode)

        engine.detachCanvas("c")
        assertNull(engine.canvasConfiguration("c"))
    }

    @Test
    fun `a configure that outran the element is waiting for it`() {
        // The element is created on the UI thread while JS configures on its own (see `configureCanvas`):
        // the element reads the configuration when it attaches, since the listener fired before it existed.
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied")))
        engine.attachCanvas("c")
        assertEquals(WGPUCanvasAlphaMode.Premultiplied, engine.canvasConfiguration("c")?.alphaMode)
    }

    @Test
    fun `the listener hears every configure after it is stored`() {
        val heard = ArrayList<Pair<String, WGPUCanvasAlphaMode>>()
        var storedWhenHeard: WGPUCanvasAlphaMode? = null
        engine.setCanvasConfigurationListener { identifier, configuration ->
            heard.add(identifier to configuration.alphaMode)
            storedWhenHeard = engine.canvasConfiguration(identifier)?.alphaMode
        }
        engine.attachCanvas("c")

        // Without a surface yet — the view composites whether or not there is one.
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied")))
        assertEquals(WGPUCanvasAlphaMode.Premultiplied, storedWhenHeard)

        engine.setCanvasSurface("c", Any(), 64, 64)
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "opaque")))
        // The same configuration again is still reported — comparing is the listener's business.
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "opaque")))

        assertEquals(
            listOf(
                "c" to WGPUCanvasAlphaMode.Premultiplied,
                "c" to WGPUCanvasAlphaMode.Opaque,
                "c" to WGPUCanvasAlphaMode.Opaque,
            ),
            heard,
        )
        // A surface arriving re-applies the configuration to the backend, but tells the listener
        // nothing — the configuration did not change.
        engine.releaseCanvasSurface("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        assertEquals(3, heard.size)

        engine.setCanvasConfigurationListener(null)
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied")))
        assertEquals(3, heard.size)
    }

    @Test
    fun `the listener hears a configure the backend then rejects`() {
        // The alpha mode is JS's request either way — a dropped usage bit does not make it opaque.
        val heard = ArrayList<WGPUCanvasAlphaMode>()
        engine.setCanvasConfigurationListener { _, configuration -> heard.add(configuration.alphaMode) }
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        fake.throwOn["configureSurface"] = WGPUError.validation("usage 0x8 is not supported by this surface")

        val result = execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied"))

        assertEquals(listOf("usage 0x8 is not supported by this surface"), messages(result))
        assertEquals(listOf(WGPUCanvasAlphaMode.Premultiplied), heard)
        assertEquals(WGPUCanvasAlphaMode.Premultiplied, engine.canvasConfiguration("c")?.alphaMode)
    }

    @Test
    fun `reset forgets the configuration without telling the listener`() {
        // The decision (see `setCanvasConfigurationListener`): the frame on screen survives a reset, so
        // the view keeps compositing it as drawn — only a new element starts from the opaque default.
        val heard = ArrayList<WGPUCanvasAlphaMode>()
        engine.setCanvasConfigurationListener { _, configuration -> heard.add(configuration.alphaMode) }
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied")))

        engine.reset()

        assertNull(engine.canvasConfiguration("c"))
        assertEquals(listOf(WGPUCanvasAlphaMode.Premultiplied), heard)
        // The next page configures again, and that is heard as usual.
        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "opaque")))
        assertEquals(listOf(WGPUCanvasAlphaMode.Premultiplied, WGPUCanvasAlphaMode.Opaque), heard)
    }

    @Test
    fun `a listener that throws does not fail the configure`() {
        engine.setCanvasConfigurationListener { _, _ -> throw IllegalStateException("host bug") }
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)

        assertOk(execute(op("configureCanvas", "canvas" to "c", "alphaMode" to "premultiplied")))
        assertEquals(1, fake.created("surface").single().configurations.size)
    }

    @Test
    fun `a surface that replaces another releases the old one and its frame`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        assertOk(execute(acquire(1), present = false))

        engine.setCanvasSurface("c", Any(), 32, 32)

        val (first, second) = fake.created("surface")
        assertEquals(1, first.releaseCount)
        assertEquals(0, second.releaseCount)
        assertEquals(1, fake.created("frameTexture").single().releaseCount)
        assertTrue(fake.indexOf("release(${first.name})") < fake.calls.lastIndexOf("makeSurface"))
        assertEquals(0, engine.liveObjectCount)
    }

    @Test
    fun `a surface is accepted for a canvas nobody attached, and a negative size is ignored`() {
        engine.setCanvasSurface("c", Any(), -1, 64)
        assertEquals(0, fake.count("makeSurface"))
        assertEquals(emptyList<String>(), engine.registeredSurfaceIdentifiers)

        engine.setCanvasSurface("c", Any(), 64, 64)
        assertEquals(listOf("c"), engine.registeredSurfaceIdentifiers)
        assertOk(execute(acquire(1)))
    }

    @Test
    fun `a configuration the new surface refuses surfaces in the next batch`() {
        engine.attachCanvas("c")
        assertOk(execute(op("configureCanvas", "canvas" to "c", "format" to "rgba16float")))
        fake.throwOn["configureSurface"] = WGPUError.validation("this surface cannot do rgba16float")

        engine.setCanvasSurface("c", Any(), 64, 64)

        assertEquals(listOf("this surface cannot do rgba16float"), messages(execute()))
        assertOk(execute())
    }

    @Test
    fun `a surface the backend cannot build surfaces in the next batch and leaves the canvas without one`() {
        engine.attachCanvas("c")
        fake.throwOn["makeSurface"] = IllegalStateException("no adapter for this window")

        engine.setCanvasSurface("c", Any(), 64, 64)

        val next = execute(acquire(1))
        assertEquals(2, errors(next).size)
        assertEquals("backend", errors(next)[0]["kind"])
        assertTrue(messages(next)[1].contains("has no surface right now"))
    }

    @Test
    fun `canvasInfo reports a canvas with no surface as zero-sized`() {
        engine.attachCanvas("c")

        // Before any configure: the format the adapter prefers.
        assertEquals(mapOf("ok" to true, "width" to 0L, "height" to 0L, "format" to "rgba8unorm"), engine.canvasInfo("c"))

        execute(op("configureCanvas", "canvas" to "c", "format" to "bgra8unorm"))
        assertEquals(mapOf("ok" to true, "width" to 0L, "height" to 0L, "format" to "bgra8unorm"), engine.canvasInfo("c"))

        engine.setCanvasSurface("c", Any(), 640, 480)
        assertEquals(mapOf("ok" to true, "width" to 640L, "height" to 480L, "format" to "bgra8unorm"), engine.canvasInfo("c"))

        val missing = engine.canvasInfo("ghost")
        assertEquals(false, missing["ok"])
        assertEquals("canvas 'ghost' does not exist (registered: c)", ((missing["errors"] as List<*>)[0] as Map<*, *>)["message"])
    }

    @Test
    fun `detaching a canvas releases its surface and the frame it held`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 64, 64)
        assertOk(execute(acquire(1), present = false))

        engine.detachCanvas("c")

        assertEquals(1, fake.created("surface").single().releaseCount)
        assertEquals(1, fake.created("frameTexture").single().releaseCount)
        assertEquals(1, fake.calls.count { it == "discardAcquiredFrame(c)" })
        assertEquals(0, engine.liveObjectCount)
        assertEquals(emptyList<String>(), engine.registeredSurfaceIdentifiers)
        assertEquals(emptyList<String>(), engine.frameCoordinator.trackedCanvases)
        // Nothing left to release a second time.
        engine.detachCanvas("c")
        assertEquals(1, fake.created("surface").single().releaseCount)
    }

    @Test
    fun `a detach from another thread waits for the running batch before it releases`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 8, 8)
        val surface = fake.created("surface").single()
        val inside = CountDownLatch(1)
        val letGo = CountDownLatch(1)
        fake.runOn["beginRenderPass"] = {
            inside.countDown()
            letGo.await(5, TimeUnit.SECONDS)
        }
        var result: Map<String, Any?>? = null
        val batch = Thread { result = execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass")) }
        batch.start()
        assertTrue(inside.await(5, TimeUnit.SECONDS))

        // The element is torn down on another thread while the batch is inside the pass.
        val detach = Thread { engine.detachCanvas("c") }
        detach.start()
        detach.join(200)
        assertTrue("detach must wait for the batch", detach.isAlive)
        assertEquals(0, surface.releaseCount)

        letGo.countDown()
        batch.join(5_000)
        detach.join(5_000)
        assertFalse(detach.isAlive)
        assertOk(result!!)
        assertEquals(1, surface.releaseCount)
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    @Test
    fun `a canvas detached while its surface was being built is not brought back`() {
        engine.attachCanvas("c")
        fake.runOn["makeSurface"] = { engine.detachCanvas("c") }

        engine.setCanvasSurface("c", Any(), 8, 8)

        assertEquals(emptyList<String>(), engine.registeredSurfaceIdentifiers)
        assertEquals(1, fake.created("surface").single().releaseCount)
        assertEquals(emptyList<String>(), engine.frameCoordinator.trackedCanvases)
    }

    @Test
    fun `a canvas without a surface does not hold frame ticks back`() {
        fake.completeSubmitsImmediately = false
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 8, 8)
        repeat(WGPUFrameCoordinator.defaultMaxFramesInFlight) { frame ->
            val texture = 10 * frame + 1
            assertOk(execute(acquire(texture), view(texture + 1, texture = texture), pass(view = texture + 1), op("endPass")))
        }
        assertFalse(engine.isReadyForNextFrame)

        engine.releaseCanvasSurface("c")

        assertTrue(engine.isReadyForNextFrame)
        engine.setCanvasSurface("c", Any(), 8, 8)
        assertEquals(listOf("c"), engine.frameCoordinator.trackedCanvases)
    }

    @Test
    fun `resize reaches the surface, and is ignored when negative or when there is none`() {
        engine.attachCanvas("c")
        engine.resizeCanvas("c", 10, 10)
        assertEquals(0, fake.count("resizeSurface"))

        engine.setCanvasSurface("c", Any(), 64, 64)
        engine.resizeCanvas("c", -1, 10)
        assertEquals(0, fake.count("resizeSurface"))

        engine.resizeCanvas("c", 128, 96)
        assertEquals(128L, engine.canvasInfo("c")["width"])
        assertEquals(96L, engine.canvasInfo("c")["height"])
    }

    @Test
    fun `an offscreen canvas replaces what was registered under its name, and its pixels can be read`() {
        engine.attachOffscreenCanvas("c", 4, 2)
        engine.attachOffscreenCanvas("c", 8, 8)

        val (first, second) = fake.created("surface")
        assertEquals(1, first.releaseCount)
        assertEquals(0, second.releaseCount)
        assertEquals(8L, engine.readCanvasPixels("c").width)

        assertThrows(WGPUError::class.java) { engine.attachOffscreenCanvas("d", -1, 4) }
        val error = assertThrows(WGPUError::class.java) { engine.readCanvasPixels("ghost") }
        assertEquals("canvas 'ghost' is not an offscreen surface — its pixels cannot be read", error.message)
    }

    // --- 9. Exception isolation ------------------------------------------------------------------

    @Test
    fun `whatever a verb throws is recorded as a backend error and the batch carries on`() {
        fake.throwOn["makeSampler"] = IllegalStateException("the JNI handle is gone")

        val result = execute(createSampler(1), createSampler(2))

        assertEquals(false, result["ok"])
        val error = errors(result).single()
        assertEquals("backend", error["kind"])
        assertEquals("commands[0]", error["path"])
        assertTrue((error["message"] as String).contains("the JNI handle is gone"))
        assertEquals(2L, result["commandCount"])
        assertEquals(1L, result["objects"])

        // The lock was let go: another thread gets through.
        onAnotherThread { assertOk(engine.execute(listOf(createSampler(3)))) }
    }

    @Test
    fun `a failure with no command to attach to is recorded too`() {
        for (verb in listOf("beginBatch", "collectBatchDiagnostics", "endPass")) {
            fake.throwOn[verb] = IllegalStateException("$verb blew up")

            val result = execute(createSampler(1))

            assertEquals(verb, listOf("backend"), errors(result).map { it["kind"] })
            assertTrue(verb, messages(result).single().contains("$verb blew up"))
            assertEquals(verb, 1L, result["commandCount"])
        }
        onAnotherThread { assertOk(engine.execute(emptyList<Map<String, Any?>>())) }
    }

    @Test
    fun `a submit that throws still ends the frame and gives the in-flight count back`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 8, 8)
        fake.throwOn["submit"] = IllegalStateException("the surface was lost")

        val result = execute(acquire(1), view(2, texture = 1), pass(view = 2), op("endPass"))

        assertEquals(listOf("backend"), errors(result).map { it["kind"] })
        assertEquals(0, engine.frameCoordinator.framesInFlight("c"))
        assertTrue(engine.isReadyForNextFrame)
        // The frame is over all the same: its handles expired and were released.
        assertEquals(0, engine.liveObjectCount)
        assertEquals(1, fake.created("frameTexture").single().releaseCount)
        assertOk(execute(acquire(3), view(4, texture = 3), pass(view = 4), op("endPass")))
    }

    @Test
    fun `a backend that throws while taking a read leaves the buffer unmapped and answers once`() {
        assertOk(execute(createBuffer(1, usage = MAP_READ or COPY_DST)))
        fake.throwOn["readBuffer"] = IllegalStateException("the buffer was destroyed natively")
        val completions = ArrayList<Map<String, Any?>>()

        engine.readBuffer(1, 0, null) { completions += it }

        assertEquals(false, completions.single()["ok"])
        assertOk(execute(writeBuffer(1)))
    }

    @Test
    fun `a pump that throws does not escape processEvents`() {
        fake.throwOn["pumpEvents"] = IllegalStateException("a callback threw")

        engine.processEvents()

        assertTrue(messages(execute()).single().contains("a callback threw"))
        onAnotherThread { engine.processEvents() }
    }

    @Test
    fun `processEvents skips its tick while a batch holds the lock`() {
        val inside = CountDownLatch(1)
        val letGo = CountDownLatch(1)
        fake.runOn["makeSampler"] = {
            inside.countDown()
            letGo.await(5, TimeUnit.SECONDS)
        }
        val batch = Thread { execute(createSampler(1)) }
        batch.start()
        assertTrue(inside.await(5, TimeUnit.SECONDS))

        // Returns at once, and without touching the backend the batch is in the middle of using.
        engine.processEvents()
        assertEquals(0, fake.pumpCount)

        letGo.countDown()
        batch.join(5_000)
        engine.processEvents()
        assertEquals(1, fake.pumpCount)
    }

    @Test
    fun `a readback completes with no frame ticker when completions come from the pump`() {
        val pumped = FakeBackend(needsEventPump = true).apply { deliverReadsOnPump = true }
        val pumpedEngine = WGPUBackendEngine(pumped)
        pumpedEngine.execute(listOf(createBuffer(1, usage = MAP_READ or COPY_DST)))
        val done = CountDownLatch(1)
        var answer: Map<String, Any?>? = null

        pumpedEngine.readBuffer(1, 0, null) {
            answer = it
            done.countDown()
        }

        // Nobody calls processEvents here: the engine's own pump has to bring the completion in.
        assertTrue("the readback never completed", done.await(10, TimeUnit.SECONDS))
        assertEquals(true, answer!!["ok"])
    }

    // --- 10. Precondition ------------------------------------------------------------------------

    @Test
    fun `a backend that does not validate natively is refused at construction`() {
        val error = assertThrows(IllegalArgumentException::class.java) {
            WGPUBackendEngine(FakeBackend(validatesNatively = false))
        }
        assertTrue(error.message!!.contains("validatesNatively = false"))

        assertThrows(IllegalArgumentException::class.java) {
            WGPUBackendEngine(FakeBackend(supportsNativeRenderBundles = false))
        }
    }

    // --- 11. Closing -----------------------------------------------------------------------------
    //
    // Behind the bindings a closed device is a dead pointer, so "no verb after `close()`" is the
    // engine's to keep: a page being torn down goes on calling for a while (0.8.0-rc2 died of it).

    @Test
    fun `close releases every canvas and object, then closes the backend — once`() {
        engine.attachCanvas("c")
        engine.setCanvasSurface("c", Any(), 8, 8)
        engine.attachOffscreenCanvas("o", 4, 4)
        assertOk(execute(createBuffer(1), createSampler(2)))

        engine.close()
        engine.close()

        assertEquals(1, fake.count("close"))
        assertEquals("the backend goes last", "close", fake.calls.last())
        assertEquals(listOf(1, 1, 1, 1), fake.objects.map { it.releaseCount })
        assertEquals(emptyList<String>(), engine.registeredSurfaceIdentifiers)
        assertEquals(0, engine.liveObjectCount)
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    @Test
    fun `a closed engine turns every entry away without reaching the backend`() {
        // An adapter that must not be asked again: a closed engine may not even read its limits.
        fake.info = mapOf("ok" to true, "preferredCanvasFormat" to "rgba8unorm")
        var decodes = 0
        val closedEngine = WGPUBackendEngine(
            fake,
            imageDecoder = decoder {
                decodes += 1
                bitmap(1, 1)
            },
            backgroundExecutor = direct,
        )
        closedEngine.close()
        val reached = fake.calls.toList()

        // The late batch itself — the one that used to reach `GPUDevice.createShaderModule`.
        val batch = closedEngine.execute(
            listOf(op("createShaderModule", "id" to 1, "code" to "@vertex fn main() {}"))
        )
        assertEquals(false, batch["ok"])
        assertEquals("backend", errors(batch).single()["kind"])
        assertTrue(messages(batch).single().contains("is closed"))

        // Queries answer with the same failure.
        assertEquals(false, closedEngine.adapterInfo()["ok"])
        assertEquals(false, closedEngine.shaderCompilationInfo(1)["ok"])
        assertEquals(false, closedEngine.canvasInfo("c")["ok"])

        // Asynchronous calls still answer exactly once.
        val answers = ArrayList<Map<String, Any?>>()
        closedEngine.readBuffer(1, 0, null) { answers += it }
        closedEngine.decodeImage(2, ByteArray(8), null, WGPUImageDecodeOptions(), null) { answers += it }
        assertEquals(listOf<Any?>("backend", "backend"), answers.map(::kindOf))
        assertEquals("nothing was decoded for a runtime that is gone", 0, decodes)

        // The calls that return nothing do nothing …
        closedEngine.attachCanvas("c")
        closedEngine.setCanvasSurface("c", Any(), 8, 8)
        closedEngine.resizeCanvas("c", 16, 16)
        closedEngine.releaseCanvasSurface("c")
        closedEngine.detachCanvas("c")
        closedEngine.processEvents()
        closedEngine.reset()
        closedEngine.close()

        // … and the ones that are handed something refuse it.
        val orphan = fake.FakeObject("surface", 99)
        assertThrows(WGPUError::class.java) { closedEngine.attachOffscreenCanvas("o", 4, 4) }
        assertThrows(WGPUError::class.java) { closedEngine.registerSurface(orphan, "o", pacesFrames = false) }
        assertThrows(WGPUError::class.java) {
            closedEngine.registerSharedTexture(orphan, 3, WGPUTextureFormat.Rgba8unorm, WGPUExtent3D(4, 4))
        }
        assertThrows(WGPUError::class.java) { closedEngine.readCanvasPixels("o") }

        assertEquals("nothing reached the backend after close()", reached, fake.calls)
        assertEquals(0, fake.pumpCount)
        assertEquals(0, orphan.releaseCount)
        assertEquals(emptyList<String>(), closedEngine.registeredSurfaceIdentifiers)
        assertEquals(0, closedEngine.liveObjectCount)
    }

    @Test
    fun `close from another thread waits for the running batch, and the next batch is turned away`() {
        val inside = CountDownLatch(1)
        val letGo = CountDownLatch(1)
        fake.runOn["makeSampler"] = {
            inside.countDown()
            letGo.await(5, TimeUnit.SECONDS)
        }
        var result: Map<String, Any?>? = null
        val batch = Thread { result = execute(createSampler(1), createBuffer(2)) }
        batch.start()
        assertTrue(inside.await(5, TimeUnit.SECONDS))

        // The app closes the runtime (main thread) while the GPU thread is in the middle of a batch.
        val close = Thread { engine.close() }
        close.start()
        close.join(200)
        assertTrue("close must wait for the batch", close.isAlive)

        letGo.countDown()
        batch.join(5_000)
        close.join(5_000)
        assertFalse(close.isAlive)
        assertOk(result!!)
        // The batch ran to its end on a live backend: its second command got there before the close.
        assertTrue(fake.indexOf("makeBuffer") in 0 until fake.indexOf("close"))
        assertEquals("close", fake.calls.last())

        // The batch that was queued behind it.
        assertEquals(false, execute(createSampler(3))["ok"])
        assertEquals("close", fake.calls.last())
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
    }

    @Test
    fun `close from inside a batch takes effect when that batch ends`() {
        fake.runOn["makeSampler"] = { engine.close() }

        val result = execute(createSampler(1), createBuffer(2))

        assertOk(result)
        // The rest of the batch still had a backend to reach.
        assertTrue(fake.indexOf("makeBuffer") in 0 until fake.indexOf("close"))
        assertEquals(1, fake.count("close"))
        assertEquals("close", fake.calls.last())
        assertEquals(listOf(1, 1), fake.objects.map { it.releaseCount })
        assertEquals(false, execute(createSampler(3))["ok"])
        assertEquals("close", fake.calls.last())
    }

    @Test
    fun `the readback self-pump stops at close, even with a read the backend never settled`() {
        val pumped = FakeBackend(needsEventPump = true)
        val pumpedEngine = WGPUBackendEngine(pumped)
        pumpedEngine.execute(listOf(createBuffer(1, usage = MAP_READ or COPY_DST)))
        val pumping = CountDownLatch(1)
        pumped.runOn["pumpEvents"] = { pumping.countDown() }
        pumpedEngine.readBuffer(1, 0, null) {}
        assertTrue("the self-pump never started", pumping.await(5, TimeUnit.SECONDS))

        pumpedEngine.close()

        // Taking the engine's lock again is what makes the pump thread's writes visible here.
        pumpedEngine.processEvents()
        assertEquals("close", pumped.calls.last())
        Thread.sleep(50)
        pumpedEngine.processEvents()
        assertEquals("the pump reached a closed backend", "close", pumped.calls.last())
    }

    // --- Minimal exception handling the engine keeps ---------------------------------------------

    @Test
    fun `values the engine would do arithmetic with are rejected before it does`() {
        setUpDrawState()

        val result = execute(
            // A stride whose product overflows 64 bits.
            op(
                "writeTexture", "texture" to 7, "data" to List(4) { 0 }, "size" to listOf(4, 4, 4),
                "bytesPerRow" to 4_000_000_000L, "rowsPerImage" to 4_000_000_000L,
            ),
            op("writeTexture", "texture" to 7, "data" to List(4) { 0 }, "size" to listOf(1, 1), "origin" to listOf(-1, 0)),
            op("writeTexture", "texture" to 7, "data" to List(4) { 0 }, "size" to listOf(1, 1), "mipLevel" to 5),
            op("writeTexture", "texture" to 7, "data" to List(4) { 0 }, "size" to listOf(1, 1), "offset" to 5),
            op("createTextureView", "id" to 30, "texture" to 7, "baseMipLevel" to 3),
            pass(view = 8),
            op("setPipeline", "pipeline" to 2),
            op("draw", "vertexCount" to -3),
            op("setScissorRect", "x" to -1, "y" to 0, "width" to 1, "height" to 1),
            op("setViewport", "width" to Double.NaN, "height" to 1),
            op("endPass"),
            op("clearBuffer", "buffer" to 4, "offset" to -4, "size" to 4),
        )

        assertEquals(
            listOf(
                "writeTexture: the copy size overflows",
                "writeTexture: the destination origin must not be negative",
                "writeTexture: mipLevel must be between 0 and 0",
                "writeTexture: offset 5 is outside the data",
                "baseMipLevel must be between 0 and 0",
                "draw: vertexCount must be a non-negative 32-bit integer",
                "setScissorRect arguments must not be negative",
                "setViewport arguments must be finite numbers",
                "clearBuffer's offset and size cannot be negative",
            ),
            messages(result).map { message -> message.substringBefore(" (") },
        )
        assertEquals(0, fake.count("writeTexture") + fake.count("draw") + fake.count("clearBuffer"))
    }

    @Test
    fun `what the validator owns goes down to the backend unchecked`() {
        setUpDrawState()

        // Out of range for the 16-byte buffer, misaligned, zero-count — all the backend's to judge.
        val result = execute(
            op("writeBuffer", "buffer" to 4, "data" to List(3) { 0 }, "bufferOffset" to 1000),
            pass(view = 8),
            op("setPipeline", "pipeline" to 2),
            op("draw", "vertexCount" to 0),
            op("endPass"),
        )

        assertOk(result)
        assertEquals(1, fake.count("writeBuffer"))
        assertEquals(1, fake.count("draw"))
    }

    @Test
    fun `executing bundles resets the pass bindings`() {
        setUpDrawState()
        assertOk(
            execute(
                op(
                    "createRenderBundle", "id" to 40, "colorFormats" to listOf("rgba8unorm"),
                    "commands" to listOf(op("setPipeline", "pipeline" to 2), op("draw", "vertexCount" to 3)),
                )
            )
        )

        val result = execute(
            pass(view = 8),
            op("setPipeline", "pipeline" to 2),
            op("executeBundles", "bundles" to listOf(40)),
            op("draw", "vertexCount" to 3),
            op("endPass"),
        )

        assertEquals(listOf("setPipeline is required before draw"), messages(result))
        assertEquals(1, fake.count("executeBundles"))

        val refused = execute(
            op(
                "createRenderBundle", "id" to 41, "colorFormats" to listOf("rgba8unorm"),
                "commands" to listOf(op("setViewport", "width" to 1, "height" to 1)),
            )
        )
        assertTrue(messages(refused).single().contains("'setViewport' cannot go in a render bundle"))
    }

    // --- The ported op paths ---------------------------------------------------------------------

    @Test
    fun `every op of the command stream runs clean and reaches its verb`() {
        val all = WGPUBackendEngine(fake, imageDecoder = decoder { bitmap(2, 2) }, backgroundExecutor = direct)
        all.attachOffscreenCanvas("c", 8, 8)
        all.decodeImage(50, ByteArray(1), null, WGPUImageDecodeOptions(), null) {}
        val everything = 0x338   // INDEX | VERTEX | INDIRECT | QUERY_RESOLVE | COPY_DST
        val bufferEntry = listOf(mapOf("binding" to 0, "visibility" to 1, "buffer" to mapOf<String, Any?>()))
        val stream = listOf(
            op("pushErrorScope", "filter" to "validation"),
            op("createShaderModule", "id" to 1, "code" to "@vertex fn main() {}"),
            op("createRenderPipeline", "id" to 2, "layout" to "auto", "vertex" to mapOf("module" to 1)),
            op("createBindGroupLayout", "id" to 3, "entries" to bufferEntry),
            op("createPipelineLayout", "id" to 4, "bindGroupLayouts" to listOf(3)),
            op("createComputePipeline", "id" to 5, "layout" to 4, "compute" to mapOf("module" to 1)),
            createBuffer(6, size = 64, usage = UNIFORM or COPY_DST or COPY_SRC),
            op(
                "createBindGroup", "id" to 7, "layout" to 3,
                "entries" to listOf(mapOf("binding" to 0, "resource" to mapOf("buffer" to 6))),
            ),
            createBuffer(8, size = 512, usage = everything),
            op("createTexture", "id" to 9, "size" to listOf(4, 4), "format" to "rgba8unorm", "usage" to 0x1f),
            op("createTexture", "id" to 16, "size" to listOf(4, 4), "format" to "rgba8unorm", "usage" to 0x1f),
            view(10, texture = 9),
            createSampler(11),
            op("createQuerySet", "id" to 12, "type" to "occlusion", "count" to 4),
            op("getBindGroupLayout", "id" to 13, "pipeline" to 2, "index" to 0),
            op(
                "createRenderBundle", "id" to 14, "colorFormats" to listOf("rgba8unorm"),
                "commands" to listOf(op("setPipeline", "pipeline" to 2), op("draw", "vertexCount" to 3)),
            ),
            writeBuffer(6),
            op("writeTexture", "texture" to 9, "data" to List(64) { 0 }, "size" to listOf(4, 4)),
            op(
                "copyExternalImageToTexture",
                "source" to mapOf("source" to 50), "destination" to mapOf("texture" to 9),
            ),
            op("configureCanvas", "canvas" to "c"),
            acquire(15),
            op("pushDebugGroup", "groupLabel" to "frame"),
            op("insertDebugMarker", "markerLabel" to "here"),
            op("popDebugGroup"),
            op("copyBufferToBuffer", "source" to 6, "destination" to 8, "size" to 16),
            op("clearBuffer", "buffer" to 8),
            op(
                "copyTextureToBuffer", "source" to mapOf("texture" to 9),
                "destination" to mapOf("buffer" to 8, "bytesPerRow" to 256), "copySize" to listOf(1, 1),
            ),
            op(
                "copyBufferToTexture", "source" to mapOf("buffer" to 8, "bytesPerRow" to 256),
                "destination" to mapOf("texture" to 9), "copySize" to listOf(1, 1),
            ),
            op(
                "copyTextureToTexture", "source" to mapOf("texture" to 9),
                "destination" to mapOf("texture" to 16), "copySize" to listOf(4, 4),
            ),
            op("beginRenderPass", "colorAttachments" to listOf(mapOf("view" to 10)), "occlusionQuerySet" to 12),
            op("setPipeline", "pipeline" to 2),
            op("setBindGroup", "index" to 0, "bindGroup" to 7),
            op("setVertexBuffer", "slot" to 0, "buffer" to 8),
            op("setIndexBuffer", "buffer" to 8, "format" to "uint16"),
            op("setViewport", "width" to 4, "height" to 4),
            op("setScissorRect", "width" to 4, "height" to 4),
            op("setBlendConstant", "color" to listOf(0, 0, 0, 1)),
            op("setStencilReference", "reference" to 1),
            op("draw", "vertexCount" to 3),
            op("drawIndexed", "indexCount" to 3),
            op("drawIndirect", "indirectBuffer" to 8),
            op("drawIndexedIndirect", "indirectBuffer" to 8),
            op("beginOcclusionQuery", "queryIndex" to 0),
            op("endOcclusionQuery"),
            op("executeBundles", "bundles" to listOf(14)),
            op("endPass"),
            op("resolveQuerySet", "querySet" to 12, "destination" to 8),
            op("beginComputePass"),
            op("setPipeline", "pipeline" to 5),
            op("setBindGroup", "index" to 0, "bindGroup" to 7),
            op("dispatchWorkgroups", "x" to 2),
            op("dispatchWorkgroupsIndirect", "indirectBuffer" to 8),
            op("endPass"),
            op("unmapBuffer", "buffer" to 6),
            op("popErrorScope"),
            op("destroy", "id" to 11),
        )
        // The stream names every op there is (`docs/COMMAND-STREAM.md` §4 — 51 of them).
        assertEquals(51, stream.map { it["op"] }.toSet().size)

        val result = all.execute(stream)

        assertEquals("unexpected errors: ${errors(result)}", true, result["ok"])
        assertEquals(listOf<Any?>(null), result["errorScopes"])
        assertEquals(emptyList<String>(), fake.usedAfterRelease)
        val verbs = listOf(
            "makeShaderModule", "makeRenderPipeline", "makeBindGroupLayout", "makePipelineLayout",
            "makeComputePipeline", "makeBuffer", "makeBindGroup", "makeTexture", "makeTextureView", "makeSampler",
            "makeQuerySet", "bindGroupLayout", "makeRenderBundle", "writeBuffer", "writeTexture",
            "configureSurface", "acquireFrameTexture", "pushDebugGroup", "insertDebugMarker", "copyBufferToBuffer",
            "clearBuffer", "copyTextureToBuffer", "copyBufferToTexture", "copyTextureToTexture", "beginRenderPass",
            "setRenderPipeline", "applyBindGroup", "applyVertexBuffer", "setViewport", "setScissorRect",
            "setBlendConstant", "setStencilReference", "draw", "drawIndexed", "drawIndirect", "drawIndexedIndirect",
            "beginOcclusionQuery", "endOcclusionQuery", "executeBundles", "endPass", "resolveQuerySet",
            "beginComputePass", "setComputePipeline", "dispatchWorkgroups", "dispatchWorkgroupsIndirect",
            "unmapBuffer", "submit",
        )
        assertEquals(emptyList<String>(), verbs.filter { fake.count(it) == 0 })
        // `copyExternalImageToTexture` converges on the texture upload verb.
        assertEquals(2, fake.count("writeTexture"))
        // The frame-region pop had pending work to attach to (the queue writes before it).
        assertEquals(1, fake.count("popDebugGroup"))
        // The sampler went at the end of the batch; the frame's surface texture went with the present.
        assertEquals(1, fake.created("sampler").single().releaseCount)
        assertEquals(1, fake.created("frameTexture").single().releaseCount)
    }

    @Test
    fun `only dirty bind groups and vertex buffers go down before a draw`() {
        setUpDrawState()

        assertOk(
            execute(
                pass(view = 8),
                op("setPipeline", "pipeline" to 2),
                op("setBindGroup", "index" to 0, "bindGroup" to 5),
                op("setVertexBuffer", "slot" to 0, "buffer" to 6),
                op("draw", "vertexCount" to 3),
                op("draw", "vertexCount" to 3),
                // A pipeline change can change the layout — groups go down again, vertex buffers do not.
                op("setPipeline", "pipeline" to 2),
                op("draw", "vertexCount" to 3),
                op("endPass"),
            )
        )

        assertEquals(3, fake.count("draw"))
        assertEquals(2, fake.count("applyBindGroup"))
        assertEquals(1, fake.count("applyVertexBuffer"))
    }

    @Test
    fun `pipeline metadata the backend supplies is enforced before a draw`() {
        fake.renderPipelineInfo = WGPURenderPipelineInfo(
            requiredGroups = setOf(0), layoutGroupCount = 1, requiredVertexSlots = setOf(0),
        )
        setUpDrawState()

        val result = execute(
            pass(view = 8),
            op("setPipeline", "pipeline" to 2),
            op("draw", "vertexCount" to 3),
            op("setBindGroup", "index" to 0, "bindGroup" to 5),
            // Beyond the layout's one group: the spec ignores it, and it is held back from the backend.
            op("setBindGroup", "index" to 1, "bindGroup" to 5),
            op("draw", "vertexCount" to 3),
            op("setVertexBuffer", "slot" to 0, "buffer" to 6),
            op("draw", "vertexCount" to 3),
            op("endPass"),
        )

        assertEquals(
            listOf(
                "@group(0) required by the pipeline layout is not bound",
                "vertex buffer slot 0 required by the pipeline is not bound",
            ),
            messages(result).map { it.substringBefore(" (") },
        )
        assertEquals(1, fake.count("draw"))
        assertEquals(1, fake.count("applyBindGroup"))
    }

    @Test
    fun `a pipeline that writes depth is refused in a pass that declared depth read-only`() {
        fake.renderPipelineInfo = WGPURenderPipelineInfo(writesDepth = true)
        setUpDrawState()
        assertOk(
            execute(
                op("createTexture", "id" to 20, "size" to listOf(4, 4), "format" to "depth24plus", "usage" to 0x10),
                view(21, texture = 20),
            )
        )

        val result = execute(
            op(
                "beginRenderPass", "colorAttachments" to listOf(mapOf("view" to 8)),
                "depthStencilAttachment" to mapOf("view" to 21, "depthReadOnly" to true),
            ),
            op("setPipeline", "pipeline" to 2),
            op("endPass"),
        )

        assertEquals(listOf("a depthReadOnly pass cannot use a pipeline with depthWriteEnabled: true"), messages(result))
        assertEquals(0, fake.count("setRenderPipeline"))
    }

    @Test
    fun `pass ops outside a pass, and draws missing their state, are named errors`() {
        setUpDrawState()

        val result = execute(
            op("setPipeline", "pipeline" to 2),
            op("setVertexBuffer", "slot" to 0, "buffer" to 6),
            op("dispatchWorkgroups"),
            op("endOcclusionQuery"),
            pass(view = 8),
            op("endOcclusionQuery"),
            op("drawIndexed", "indexCount" to 3),
            op("setPipeline", "pipeline" to 2),
            op("drawIndexed", "indexCount" to 3),
            op("drawIndexedIndirect", "indirectBuffer" to 6),
            op("executeBundles", "bundles" to listOf(99)),
            op("endPass"),
        )

        assertEquals(
            listOf(
                "setPipeline can only be used inside a pass",
                "no render pass has begun (call beginRenderPass first)",
                "no compute pass has begun (call beginComputePass first)",
                "no render pass has begun (call beginRenderPass first)",
                "endOcclusionQuery: no occlusion query is open",
                "setPipeline is required before drawIndexed",
                "setIndexBuffer is required before drawIndexed",
                "setIndexBuffer is required before drawIndexedIndirect",
                "GPURenderBundle #99 does not exist (already destroyed, or never created)",
            ),
            messages(result),
        )
    }

    @Test
    fun `copies fill in their defaults, skip empty ranges and refuse negatives`() {
        assertOk(execute(createBuffer(1, size = 64, usage = COPY_SRC or COPY_DST), createBuffer(2, size = 64, usage = COPY_DST)))
        fake.calls.clear()

        val result = execute(
            // Omitted size: the rest of the source / the rest of the buffer.
            op("copyBufferToBuffer", "source" to 1, "destination" to 2, "sourceOffset" to 16),
            op("clearBuffer", "buffer" to 2, "offset" to 60),
            // Nothing left from that offset — a no-op, not an error.
            op("copyBufferToBuffer", "source" to 1, "destination" to 2, "sourceOffset" to 64),
            op("clearBuffer", "buffer" to 2, "offset" to 64),
            op("copyBufferToBuffer", "source" to 1, "destination" to 2, "destinationOffset" to -4, "size" to 4),
        )

        assertEquals(1, fake.count("copyBufferToBuffer"))
        assertEquals(1, fake.count("clearBuffer"))
        assertEquals(1, errors(result).size)
        assertTrue(messages(result).single().startsWith("copyBufferToBuffer offsets and size cannot be negative"))
    }

    @Test
    fun `adapterInfo and shaderCompilationInfo pass through`() {
        assertEquals(fake.info, engine.adapterInfo())

        assertOk(execute(op("createShaderModule", "id" to 1, "code" to "fn main() {}")))
        assertEquals(mapOf("ok" to true, "messages" to emptyList<Any?>()), engine.shaderCompilationInfo(1))

        val missing = engine.shaderCompilationInfo(7)
        assertEquals(false, missing["ok"])
        assertEquals("GPUShaderModule #7 does not exist", ((missing["errors"] as List<*>)[0] as Map<*, *>)["message"])
    }

    // --- decodeImage -----------------------------------------------------------------------------

    private val direct = Executor { it.run() }

    private fun decoder(decode: (ByteArray) -> WGPUImageBitmapObject) = object : WGPUImageDecoding {
        override fun decode(data: ByteArray, options: WGPUImageDecodeOptions) = decode(data)
    }

    private fun bitmap(width: Int, height: Int, premultiplied: Boolean = false) = WGPUImageBitmapObject(
        width.toLong(), height.toLong(), ByteArray(width * height * 4) { (it + 1).toByte() }, width * 4L, premultiplied,
    )

    private fun textureDescriptor() = WGPUTextureDescriptor(
        WGPUValueReader(mapOf("size" to listOf(4, 4), "format" to "rgba8unorm", "usage" to 0x4))
    )

    /** An engine with this decoder (run inline), and what one `decodeImage` of handle 1 answered. */
    private fun decodeWith(
        decoding: WGPUImageDecoding?,
        options: WGPUImageDecodeOptions = WGPUImageDecodeOptions(),
    ): Pair<WGPUBackendEngine, List<Map<String, Any?>>> {
        val completions = ArrayList<Map<String, Any?>>()
        val decodingEngine = WGPUBackendEngine(fake, imageDecoder = decoding, backgroundExecutor = direct)
        decodingEngine.decodeImage(1, ByteArray(8), null, options, null) { completions += it }
        return decodingEngine to completions
    }

    private fun kindOf(completion: Map<String, Any?>): Any? = ((completion["errors"] as List<*>)[0] as Map<*, *>)["kind"]

    @Test
    fun `a decoded image is registered under the JS handle`() {
        val (decodingEngine, completions) = decodeWith(decoder { bitmap(3, 2) })

        assertEquals(listOf(mapOf("ok" to true, "width" to 3L, "height" to 2L)), completions)
        assertEquals(1, decodingEngine.liveObjectCount)
    }

    @Test
    fun `decodeImage answers exactly once whatever the decoder does`() {
        val (_, missing) = decodeWith(null)
        assertEquals(listOf("unsupported"), missing.map(::kindOf))

        val (_, rejected) = decodeWith(decoder { throw WGPUError.validation("not an image") })
        assertEquals(listOf("validation"), rejected.map(::kindOf))

        val (_, crashed) = decodeWith(decoder { throw IllegalArgumentException("bad header") })
        assertEquals(listOf("backend"), crashed.map(::kindOf))

        val (exhausted, tooLarge) = decodeWith(decoder { throw OutOfMemoryError("a 40000x40000 bitmap") })
        assertEquals(listOf("out-of-memory"), tooLarge.map(::kindOf))
        assertEquals(0, exhausted.liveObjectCount)

        val (_, oversized) = decodeWith(decoder { bitmap(1, 1) }, WGPUImageDecodeOptions(resizeWidth = 100_000, resizeHeight = 4))
        assertEquals(listOf("validation"), oversized.map(::kindOf))
    }

    @Test
    fun `decodeImage answers exactly once whatever the asset provider does`() {
        val decodingEngine = WGPUBackendEngine(fake, imageDecoder = decoder { bitmap(1, 1) }, backgroundExecutor = direct)
        fun load(provider: WGPUAssetProvider?): List<Map<String, Any?>> {
            val completions = ArrayList<Map<String, Any?>>()
            decodingEngine.decodeImage(1, null, "photo.png", WGPUImageDecodeOptions(), provider) { completions += it }
            return completions
        }
        fun provider(body: ((WGPUResult<ByteArray>) -> Unit) -> Unit) = object : WGPUAssetProvider {
            override fun loadAsset(name: String, completion: (WGPUResult<ByteArray>) -> Unit) = body(completion)
        }

        assertEquals(listOf(false), load(null).map { it["ok"] })
        val bytes = WGPUResult.Success(ByteArray(4))
        assertEquals(listOf(true), load(provider { it(bytes) }).map { it["ok"] })
        val missing = WGPUResult.Failure(WGPUError.validation("no such file"))
        assertEquals(listOf(false), load(provider { it(missing) }).map { it["ok"] })
        // Calls back twice.
        assertEquals(listOf(true), load(provider { it(bytes); it(bytes) }).map { it["ok"] })
        // Calls back, then throws.
        assertEquals(listOf(true), load(provider { it(bytes); throw IllegalStateException("late") }).map { it["ok"] })
        // Throws without calling back.
        assertEquals(listOf(false), load(provider { throw IllegalStateException("no storage permission") }).map { it["ok"] })

        val neither = ArrayList<Map<String, Any?>>()
        decodingEngine.decodeImage(1, null, null, WGPUImageDecodeOptions(), null) { neither += it }
        assertEquals(listOf(false), neither.map { it["ok"] })
    }

    @Test
    fun `copyExternalImageToTexture crops, flips and swaps into the destination's layout`() {
        // 2×2, pixels (1,2,3,4) (5,6,7,8) / (9,10,11,12) (13,14,15,16).
        val (decodingEngine, _) = decodeWith(decoder { bitmap(2, 2) })
        val destination = op("createTexture", "id" to 2, "size" to listOf(4, 4), "format" to "bgra8unorm", "usage" to 0x12)
        assertEquals(true, decodingEngine.execute(listOf(destination))["ok"])

        // The right-hand column, bottom row first, as BGRA.
        val result = decodingEngine.execute(
            listOf(
                op(
                    "copyExternalImageToTexture",
                    "source" to mapOf("source" to 1, "origin" to listOf(1, 0), "flipY" to true),
                    "destination" to mapOf("texture" to 2, "origin" to listOf(2, 1)),
                    "copySize" to listOf(1, 2),
                )
            )
        )

        assertEquals(true, result["ok"])
        val write = fake.textureWrites.single()
        assertArrayEquals(byteArrayOf(15, 14, 13, 16, 7, 6, 5, 8), write.data)
        assertEquals(0L, write.dataOffset)
        assertEquals(WGPUOrigin3D(2, 1, 0), write.origin)
        assertEquals(WGPUExtent3D(1, 2, 1), write.size)
        assertEquals(4L, write.bytesPerRow)
        assertEquals(2L, write.rowsPerImage)
    }

    @Test
    fun `copyExternalImageToTexture converts alpha only when the two sides differ, and guards its source`() {
        val straight = WGPUImageBitmapObject(1, 1, byteArrayOf(200.toByte(), 100, 50, 128.toByte()), 4, premultiplied = false)
        val (decodingEngine, _) = decodeWith(decoder { straight })
        val destination = op("createTexture", "id" to 2, "size" to listOf(4, 4), "format" to "rgba8unorm", "usage" to 0x12)
        decodingEngine.execute(listOf(destination))
        fun copy(vararg extra: Pair<String, Any?>, premultipliedAlpha: Boolean = false) = decodingEngine.execute(
            listOf(
                op(
                    "copyExternalImageToTexture",
                    "source" to mapOf("source" to 1, *extra),
                    "destination" to mapOf("texture" to 2, "premultipliedAlpha" to premultipliedAlpha),
                )
            )
        )

        assertEquals(true, copy()["ok"])
        assertArrayEquals(byteArrayOf(200.toByte(), 100, 50, 128.toByte()), fake.textureWrites.last().data)

        assertEquals(true, copy(premultipliedAlpha = true)["ok"])
        assertArrayEquals(byteArrayOf(100, 50, 25, 128.toByte()), fake.textureWrites.last().data)
        // The bitmap itself was not touched by the conversion.
        assertArrayEquals(byteArrayOf(200.toByte(), 100, 50, 128.toByte()), straight.pixels)

        val writes = fake.textureWrites.size
        assertTrue(messages(copy("origin" to listOf(-1, 0))).single().contains("must not be negative"))
        assertTrue(messages(copy("origin" to listOf(2, 0))).single().contains("exceeds the image"))
        assertEquals(writes, fake.textureWrites.size)
    }

    private companion object {
        const val MAP_READ = 0x1
        const val MAP_WRITE = 0x2
        const val COPY_SRC = 0x4
        const val COPY_DST = 0x8
        const val VERTEX = 0x20
        const val UNIFORM = 0x40
    }
}
