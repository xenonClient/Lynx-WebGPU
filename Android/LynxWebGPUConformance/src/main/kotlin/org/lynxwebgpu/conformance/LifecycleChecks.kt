package org.lynxwebgpu.conformance

import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.min
import org.lynxwebgpu.conformance.ConformanceHarness.Pixel
import org.lynxwebgpu.conformance.WebGPUConformance.Check
import org.lynxwebgpu.core.WGPUImageDecodeOptions

// Checks for frame lifetime, callback APIs and query contracts.
//
// Where `Checks.kt` asks "does drawing draw?", this file looks at **the boundaries** — when
// present closes a frame, what a callback API returns. Getting these wrong shows nothing in a simple
// scene and only blows up in code that splits a frame across several batches, such as Three.js-style
// lazy pipeline creation (`docs/COMMAND-STREAM.md` §2). So the suite drives the boundaries directly.
//
// Ported from `iOS/Sources/LynxWebGPUConformance/LifecycleChecks.swift` without changing a check —
// see the note at the top of `Checks.kt`.

// --- Frame lifetime --------------------------------------------------------------------------

/**
 * A `present: false` batch does not close the frame — frame-scoped handles survive.
 *
 * The point is that the middle batch **produces a command buffer from a single writeBuffer**: a
 * commit happens, yet present and handle expiry must still be deferred. Three.js's lazy pipeline
 * creation walked exactly this path (flush right after pop).
 */
val WebGPUConformance.presentFalsePreservesFrame: Check
    get() = Check("present-false-preserves-frame") { harness ->
        // Batch 1 (open the frame): obtain the drawable texture (10) and view (11).
        harness.executeExpectingSuccess(harness.canvasSetup, present = false)
        // Batch 2 (mid-frame): the dangerous path where a command buffer appears.
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createBuffer", "id" to 20L, "size" to 16L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.uniform)),
            mapOf("op" to "writeBuffer", "buffer" to 20L,
                  "data" to List<UByte>(16) { 7u }.conformanceBase64),
        ), present = false)
        // Batch 3 (the real frame submit): batch 1's view must still be valid.
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                "clearValue" to mapOf("r" to 1L, "g" to 0L, "b" to 0L, "a" to 1L),
            ))),
            mapOf("op" to "endPass"),
        ))
        harness.expectPixel(
            x = 32, y = 32, equals = Pixel(255, 0, 0, 255), note = "drawn with a handle that survived the mid-frame submit"
        )
    }

/** When present closes the frame, frame-scoped handles expire — reuse is a validation error. */
val WebGPUConformance.presentExpiresFrame: Check
    get() = Check("present-expires-frame") { harness ->
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 1L, "b" to 0L, "a" to 1L),
                ))),
                mapOf("op" to "endPass"),
            )
        )
        val errors = harness.executeExpectingFailure(listOf(
            mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
            ))),
        ))
        if (errors.none { (it["kind"] as? String) == "validation" }) {
            throw ConformanceFailure("reusing an expired handle was not a validation error — $errors")
        }
    }

/**
 * A present batch with **no** commands is a tick's closing batch — it must still close the frame
 * (handles expire, and what was drawn stays on screen).
 */
val WebGPUConformance.emptyPresentClosesFrame: Check
    get() = Check("empty-present-closes-frame") { harness ->
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0.25, "g" to 0.5, "b" to 0.75, "a" to 1.0),
                ))),
                mapOf("op" to "endPass"),
            ), present = false
        )
        // Tick close — closes the frame even with no commands.
        harness.executeExpectingSuccess(emptyList(), present = true)
        harness.executeExpectingFailure(listOf(
            mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
            ))),
        ))
        harness.expectPixel(
            x = 32, y = 32, equals = Pixel(64, 128, 191, 255), note = "the picture still there after the frame closed"
        )
    }

// --- Callback APIs ---------------------------------------------------------------------------

/**
 * `mapAsync(GPUMapMode.WRITE)` on a `MAP_WRITE` buffer — the mapping starts as the current
 * contents, and what `unmapBuffer` carries back (`offset` + `data`) lands in the buffer, whole or
 * partial. On a backend with real mapping (Dawn) this is a native write mapping, so the queue-write
 * shortcut (which needs COPY_DST) cannot pass by accident.
 */
val WebGPUConformance.mapWriteContract: Check
    get() = Check("map-write-contract") { harness ->
        val initial: List<UByte> = (0 until 16).map { it.toUByte() }
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createBuffer", "id" to 1L,
                  "usage" to (WebGPUUsage.mapWrite or WebGPUUsage.copySrc),
                  "data" to initial.conformanceBase64),
            mapOf("op" to "createBuffer", "id" to 2L, "size" to 16L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead)),
        ), present = false)

        /** Copies buffer 1 into the staging buffer 2 and reads it back. */
        fun contents(): List<UByte> {
            harness.executeExpectingSuccess(listOf(
                mapOf("op" to "copyBufferToBuffer", "source" to 1L, "destination" to 2L, "size" to 16L),
            ), present = false)
            val bytes = harness.readBufferSync(handle = 2).toUInt8List()
            harness.executeExpectingSuccess(listOf(mapOf("op" to "unmapBuffer", "buffer" to 2L)), present = false)
            return bytes
        }

        val mapped = harness.readBufferSync(handle = 1)
        if (mapped.toUInt8List() != initial) {
            throw ConformanceFailure("the write mapping did not start as the current contents — ${mapped.toUInt8List()}")
        }
        val upper = List<UByte>(8) { 0xa5u }
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "unmapBuffer", "buffer" to 1L, "offset" to 8L, "data" to upper.conformanceBase64),
        ), present = false)
        val afterWhole = contents()
        if (afterWhole != initial.subList(0, 8) + upper) {
            throw ConformanceFailure("the unmap write-back did not land — $afterWhole")
        }

        // A partial mapping: buffer offsets, written back at the mapping's start when offset is omitted.
        val part = harness.readBufferSync(handle = 1, offset = 8, size = 8)
        if (part.toUInt8List() != upper) {
            throw ConformanceFailure("the partial write mapping (offset 8) showed ${part.toUInt8List()}")
        }
        val lower = List<UByte>(8) { 0x3cu }
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "unmapBuffer", "buffer" to 1L, "data" to lower.conformanceBase64),
        ), present = false)
        val afterPart = contents()
        if (afterPart != initial.subList(0, 8) + lower) {
            throw ConformanceFailure("the partial write-back landed wrong — $afterPart")
        }
    }

/**
 * `readBuffer` (mapAsync + getMappedRange) — full and partial reads, refusing re-entry while
 * mapped, reuse after unmap, and a clean failure for a missing handle.
 */
val WebGPUConformance.readBufferContract: Check
    get() = Check("read-buffer-contract") { harness ->
        val bytes: List<UByte> = (0 until 32).map { it.toUByte() }
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createBuffer", "id" to 1L,
                  "usage" to (WebGPUUsage.mapRead or WebGPUUsage.copyDst),
                  "data" to bytes.conformanceBase64),
        ), present = false)

        val all = harness.readBufferSync(handle = 1)
        if (all.toUInt8List() != bytes) {
            throw ConformanceFailure("the full read differs from what was written — ${all.toUInt8List()}")
        }

        // The buffer is mapped while being read — re-entry must be refused (the spec's unavailable).
        val box = LifecycleResultBox()
        val semaphore = Semaphore(0)
        harness.runtime.readBuffer(1, 0, null) { result ->
            box.value = result
            semaphore.release()
        }
        harness.waitPumping(semaphore, timeout = 10.0) {
            ConformanceFailure("readBuffer did not answer while mapped")
        }
        if (box.value["ok"] != false) {
            throw ConformanceFailure("a re-read while mapped was not refused")
        }

        // After unmap it can be read again, and an offset/size partial read gives just that range.
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "unmapBuffer", "buffer" to 1L),
        ), present = false)
        val part = harness.readBufferSync(handle = 1, offset = 8, size = 4)
        if (part.toUInt8List() != bytes.subList(8, 12)) {
            throw ConformanceFailure("the partial read (offset 8, size 4) differs — ${part.toUInt8List()}")
        }

        // A missing handle is an error payload, not a crash.
        val missing = LifecycleResultBox()
        val missingSemaphore = Semaphore(0)
        harness.runtime.readBuffer(999, 0, null) { result ->
            missing.value = result
            missingSemaphore.release()
        }
        harness.waitPumping(missingSemaphore, timeout = 10.0) {
            ConformanceFailure("readBuffer with a missing handle did not answer")
        }
        if (missing.value["ok"] != false ||
            asDictionaries(missing.value["errors"])?.isEmpty() != false
        ) {
            throw ConformanceFailure("a missing handle did not answer with an error — ${missing.value}")
        }
    }

/** After `resizeCanvas`, `canvasInfo`, `getCurrentTexture` and pixel readback all see the new size. */
val WebGPUConformance.resizeCanvasReflects: Check
    get() = Check("resize-canvas") { harness ->
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "configureCanvas", "canvas" to harness.canvas, "format" to "rgba8unorm"),
        ))
        harness.runtime.resizeCanvas(harness.canvas, 32, 16)
        val info = harness.runtime.canvasInfo(harness.canvas)
        if (asInteger(info["width"]) != 32L || asInteger(info["height"]) != 16L) {
            throw ConformanceFailure(
                "after resize canvasInfo was ${info["width"] ?: "?"}×${info["height"] ?: "?"} — expected 32×16"
            )
        }
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "getCurrentTexture", "id" to 10L, "canvas" to harness.canvas),
            mapOf("op" to "createTextureView", "id" to 11L, "texture" to 10L),
            mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                "clearValue" to mapOf("r" to 1L, "g" to 0L, "b" to 0L, "a" to 1L),
            ))),
            mapOf("op" to "endPass"),
        ))
        val readback = harness.readback()
        if (readback.width != 32L || readback.height != 16L) {
            throw ConformanceFailure(
                "after resize the readback was ${readback.width}×${readback.height} — expected 32×16"
            )
        }
    }

/**
 * `shaderCompilationInfo` — broken WGSL is diagnosed as a `GPUCompilationMessage` with all six
 * keys, a healthy module gives an empty list, and a missing handle fails cleanly.
 */
val WebGPUConformance.shaderCompilationInfoShape: Check
    get() = Check("shader-compilation-info") { harness ->
        // Whether errors are reported immediately or deferred may vary per runtime — here we only look at the diagnostic channel.
        harness.execute(listOf(
            mapOf("op" to "createShaderModule", "id" to 1L, "code" to "fn broken( {"),
        ), present = false)
        val info = harness.runtime.shaderCompilationInfo(1)
        val messages = asDictionaries(info["messages"])
        if (info["ok"] != true || messages.isNullOrEmpty()) {
            throw ConformanceFailure("no diagnostic for a broken shader — $info")
        }
        // The six keys of the spec's `GPUCompilationMessage` — editors underline by these names.
        val required = listOf("message", "type", "lineNum", "linePos", "offset", "length")
        for (message in messages) {
            val missing = required.filter { message[it] == null }
            if (missing.isNotEmpty()) {
                throw ConformanceFailure(
                    "GPUCompilationMessage keys missing — ${missing.joinToString(separator = ", ")}"
                )
            }
        }

        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createShaderModule", "id" to 2L, "code" to WebGPUConformance.fullscreenShader),
        ), present = false)
        val clean = harness.runtime.shaderCompilationInfo(2)
        if (clean["ok"] != true ||
            asDictionaries(clean["messages"])?.isEmpty() != true
        ) {
            throw ConformanceFailure("a healthy module carries diagnostics — $clean")
        }

        if (harness.runtime.shaderCompilationInfo(999)["ok"] != false) {
            throw ConformanceFailure("asked about a missing module but got ok: true")
        }
    }

/**
 * `language: "msl"` is an **optional feature** — succeed if supported, otherwise refuse cleanly
 * with `unsupported` throughout (no crash, no validation — `docs/COMMAND-STREAM.md` §4-1).
 */
val WebGPUConformance.mslOptional: Check
    get() = Check("msl-optional") { harness ->
        val result = harness.execute(listOf(
            mapOf("op" to "createShaderModule", "id" to 1L, "language" to "msl", "code" to """
                #include <metal_stdlib>
                using namespace metal;
                vertex float4 vs_main() { return float4(0.0); }
            """.trimIndent()),
        ), present = false)
        if (result["ok"] == true) return@Check
        val errors = asDictionaries(result["errors"]) ?: emptyList()
        if (errors.isEmpty() ||
            !errors.all { (it["kind"] as? String) == "unsupported" }
        ) {
            throw ConformanceFailure(
                "unsupported msl must be refused as unsupported — ${ConformanceHarness.describeErrors(result)}"
            )
        }
    }

/**
 * `decodeImage` (createImageBitmap) → `copyExternalImageToTexture` — verifies the decode and
 * upload path down to the pixels using a built-in 2×2 PNG, with no assets.
 */
val WebGPUConformance.decodeImageUpload: Check
    get() = Check("decode-image-upload") { harness ->
        val pixels: List<UByte> = listOf(
            255u, 0u, 0u, 255u,    0u, 255u, 0u, 255u,     // row 1: red, green
            0u, 0u, 255u, 255u,    255u, 255u, 0u, 255u,   // row 2: blue, yellow
        )
        val box = LifecycleResultBox()
        val semaphore = Semaphore(0)
        harness.runtime.decodeImage(
            handle = 30,
            data = LifecyclePNG.encode(rgba = pixels, width = 2, height = 2),
            name = null,
            options = WGPUImageDecodeOptions(),
            provider = null,
        ) { result ->
            box.value = result
            semaphore.release()
        }
        harness.waitPumping(semaphore, timeout = 10.0) {
            ConformanceFailure("decodeImage did not return")
        }
        if (box.value["ok"] != true ||
            asInteger(box.value["width"]) != 2L || asInteger(box.value["height"]) != 2L
        ) {
            throw ConformanceFailure("decodeImage failed — ${box.value}")
        }

        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createTexture", "id" to 1L, "size" to mapOf("width" to 2L, "height" to 2L),
                  "format" to "rgba8unorm",
                  "usage" to (WebGPUUsage.textureCopyDst or WebGPUUsage.textureCopySrc)),
            mapOf("op" to "copyExternalImageToTexture",
                  "source" to mapOf("source" to 30L),
                  "destination" to mapOf("texture" to 1L),
                  "copySize" to mapOf("width" to 2L, "height" to 2L)),
            mapOf("op" to "createBuffer", "id" to 2L, "size" to 512L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead)),
            // bytesPerRow honours the spec's lower bound (a multiple of 256).
            mapOf("op" to "copyTextureToBuffer",
                  "source" to mapOf("texture" to 1L),
                  "destination" to mapOf("buffer" to 2L, "bytesPerRow" to 256L),
                  "copySize" to mapOf("width" to 2L, "height" to 2L)),
        ), present = false)

        val data = harness.readBufferSync(handle = 2).toUInt8List()
        val row0 = data.take(8)
        val row1 = data.drop(256).take(8)
        if (row0 != listOf<UByte>(255u, 0u, 0u, 255u, 0u, 255u, 0u, 255u) ||
            row1 != listOf<UByte>(0u, 0u, 255u, 255u, 255u, 255u, 0u, 255u)
        ) {
            throw ConformanceFailure("the uploaded pixels differ — row 1 $row0, row 2 $row1")
        }
    }

// --- Frame signals ---------------------------------------------------------------------------

/**
 * `execute` (JS thread) and `processEvents` (tick thread) **are contractually called
 * concurrently** (`docs/COMMAND-STREAM.md` §5-1). If the backend API is not thread-safe the
 * implementation must serialize them, and one that skipped it shows up here as an internal backend
 * assertion (process death) — the Dawn prototype really did die on a Metal encoder accounting
 * assertion here. The success criterion is **finishing**.
 */
val WebGPUConformance.pumpConcurrency: Check
    get() = Check("pump-concurrency") { harness ->
        class StopFlag {
            private val lock = Any()
            private var stopped = false
            val isStopped: Boolean
                get() = synchronized(lock) { stopped }

            fun stop() {
                synchronized(lock) { stopped = true }
            }
        }
        val flag = StopFlag()
        val runtime = harness.runtime
        // `processEvents` cannot throw on iOS. Here it can, and on another thread: left uncaught it
        // would end the pump quietly (so the batches below run uncontended and the check passes for
        // the wrong reason) or, on Android, take the process down. It is carried back to this thread.
        val pumpFailure = AtomicReference<Throwable?>(null)
        val pump = Thread({
            try {
                while (!flag.isStopped) runtime.processEvents()
            } catch (error: Throwable) {
                pumpFailure.set(error)
            }
        }, "conformance-pump")
        pump.isDaemon = true
        pump.start()
        try {
            // Hammer batches while the pump runs — creation, upload and destruction touch the backend every batch.
            for (index in 0 until 200) {
                harness.executeExpectingSuccess(listOf(
                    mapOf("op" to "createBuffer", "id" to 40L, "size" to 256L,
                          "usage" to (WebGPUUsage.copyDst or WebGPUUsage.copySrc)),
                    mapOf("op" to "writeBuffer", "buffer" to 40L,
                          "data" to List(4) { (index % 256).toUByte() }.conformanceBase64),
                    mapOf("op" to "destroy", "id" to 40L),
                ), present = false)
            }
            // The mapping path under contention too — this pokes an implementation whose completion callback comes from the pump.
            harness.executeExpectingSuccess(listOf(
                mapOf("op" to "createBuffer", "id" to 41L,
                      "usage" to (WebGPUUsage.mapRead or WebGPUUsage.copyDst),
                      "data" to listOf<UByte>(1u, 2u, 3u, 4u).conformanceBase64),
            ), present = false)
            val bytes = harness.readBufferSync(handle = 41)
            if (bytes.toUInt8List() != listOf<UByte>(1u, 2u, 3u, 4u)) {
                throw ConformanceFailure("the readback was corrupted under contention — ${bytes.toUInt8List()}")
            }
        } finally {
            // Stops and joins the pump on every way out, a failing check included (iOS: `defer`).
            flag.stop()
            pump.join(5_000)
        }
        when (val error = pumpFailure.get()) {
            null -> Unit
            is Exception -> throw ConformanceFailure("processEvents threw on the pump thread — $error")
            else -> throw error
        }
    }

/**
 * `isReadyForNextFrame` is true when idle and non-blocking. `processEvents` is safe to call at
 * any time (a no-op is allowed).
 */
val WebGPUConformance.frameReadiness: Check
    get() = Check("frame-readiness") { harness ->
        val start = System.nanoTime()
        val ready = harness.runtime.isReadyForNextFrame
        if (System.nanoTime() - start >= 100_000_000L) {
            throw ConformanceFailure("isReadyForNextFrame blocks")
        }
        if (!ready) {
            throw ConformanceFailure("isReadyForNextFrame is false while idle")
        }
        harness.runtime.processEvents()
    }

/** The callback can come from another thread, so the value lives in a reference type (the semaphore guarantees visibility). */
private class LifecycleResultBox {
    var value: Map<String, Any?> = emptyMap()
}

/**
 * A minimal PNG encoder for the image check to run without assets (RGBA8, uncompressed stored deflate).
 *
 * What is under test is not the encoding but **the runtime's decode path** — uncompressed is still a
 * valid PNG that any decoder can open, and the bytes are deterministic so the pixel assertions never
 * wobble.
 *
 * **It emits the same bytes as iOS's `LifecyclePNG`**, so both platforms' decoders are handed the
 * same file. `MutableList<UByte>` stands where iOS has `Data`: the arithmetic is unsigned throughout,
 * as it is there.
 */
private object LifecyclePNG {
    fun encode(rgba: List<UByte>, width: Int, height: Int): ByteArray {
        val raw = mutableListOf<UByte>()
        for (row in 0 until height) {
            raw.add(0u)   // filter: None
            raw.addAll(rgba.subList(row * width * 4, (row + 1) * width * 4))
        }
        val png = mutableListOf<UByte>(0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au)
        val header = mutableListOf<UByte>()
        header.addAll(bigEndian(width.toUInt()))
        header.addAll(bigEndian(height.toUInt()))
        header.addAll(listOf<UByte>(8u, 6u, 0u, 0u, 0u))   // 8bit RGBA, deflate, adaptive, no interlace
        png.addAll(chunk("IHDR", header))
        png.addAll(chunk("IDAT", zlibStored(raw)))
        png.addAll(chunk("IEND", emptyList()))
        return ByteArray(png.size) { png[it].toByte() }
    }

    private fun chunk(type: String, payload: List<UByte>): List<UByte> {
        val data = bigEndian(payload.size.toUInt()).toMutableList()
        val body = type.toByteArray(Charsets.UTF_8).toUInt8List() + payload
        data.addAll(body)
        data.addAll(bigEndian(crc32(body)))
        return data
    }

    private fun zlibStored(payload: List<UByte>): List<UByte> {
        val data = mutableListOf<UByte>(0x78u, 0x01u)
        var offset = 0
        while (offset < payload.size) {
            val length = min(65535, payload.size - offset)
            data.add((if (offset + length >= payload.size) 1 else 0).toUByte())
            data.add((length and 0xFF).toUByte())
            data.add(((length shr 8) and 0xFF).toUByte())
            data.add((length.inv() and 0xFF).toUByte())
            data.add(((length.inv() shr 8) and 0xFF).toUByte())
            data.addAll(payload.subList(offset, offset + length))
            offset += length
        }
        var a: UInt = 1u
        var b: UInt = 0u
        for (byte in payload) {
            a = (a + byte.toUInt()) % 65521u
            b = (b + a) % 65521u
        }
        data.addAll(bigEndian((b shl 16) or a))
        return data
    }

    private fun bigEndian(value: UInt): List<UByte> = listOf(
        ((value shr 24) and 0xFFu).toUByte(), ((value shr 16) and 0xFFu).toUByte(),
        ((value shr 8) and 0xFFu).toUByte(), (value and 0xFFu).toUByte(),
    )

    private val crcTable: List<UInt> = (0 until 256).map { index ->
        var c = index.toUInt()
        repeat(8) { c = if ((c and 1u) != 0u) (0xEDB8_8320u xor (c shr 1)) else (c shr 1) }
        c
    }

    private fun crc32(data: List<UByte>): UInt {
        var c: UInt = 0xFFFF_FFFFu
        for (byte in data) c = crcTable[((c xor byte.toUInt()) and 0xFFu).toInt()] xor (c shr 8)
        return c xor 0xFFFF_FFFFu
    }
}
