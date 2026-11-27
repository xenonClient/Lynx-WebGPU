package org.lynxwebgpu.conformance

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import org.lynxwebgpu.core.WGPUPixelReadback
import org.lynxwebgpu.core.WebGPURuntime

/** A conformance check failed — not a GPU error but a **contract violation**. */
class ConformanceFailure(override val message: String) : Exception(message)

/**
 * The `GPUBufferUsage` / `GPUTextureUsage` bit values JS uses.
 *
 * The command stream carries flags as integers (`docs/COMMAND-STREAM.md` §3-3). Writing those
 * numbers by hand in a check makes it unreadable which bit is which, so they get names.
 *
 * `Long`, like every integer the suite puts in a command — it is a JS number's seat.
 */
object WebGPUUsage {
    const val mapRead = 0x0001L
    const val mapWrite = 0x0002L
    const val copySrc = 0x0004L
    const val copyDst = 0x0008L
    const val index = 0x0010L
    const val vertex = 0x0020L
    const val uniform = 0x0040L
    const val storage = 0x0080L
    const val indirect = 0x0100L
    const val queryResolve = 0x0200L

    const val textureCopySrc = 0x01L
    const val textureCopyDst = 0x02L
    const val textureBinding = 0x04L
    const val renderAttachment = 0x10L
}

/**
 * The toolbox one check uses.
 *
 * **It sees `WebGPURuntime` only** — it knows nothing of a backend or the runtime's own classes.
 * That is what lets every check written here run on any runtime, and it is the reason this suite
 * exists.
 *
 * Building one gives clean state for a new check — so the previous check's objects and error scopes
 * do not carry over.
 *
 * The Kotlin counterpart of iOS's `ConformanceHarness`. iOS detaches the canvas in `deinit`; the JVM
 * has no such moment, so the harness is [AutoCloseable] and whoever built it closes it
 * (`WebGPUConformance.run` does, with `use`).
 */
class ConformanceHarness(
    val runtime: WebGPURuntime,
    val canvas: String = "conformance",
    val width: Long = 64,
    val height: Long = 64,
) : AutoCloseable {

    init {
        runtime.reset()
        try {
            runtime.attachOffscreenCanvas(canvas, width, height)
        } catch (error: Throwable) {
            // On iOS a throwing `init` still runs `deinit` (every stored property is set by then),
            // so the canvas is detached on this path too.
            runtime.detachCanvas(canvas)
            throw error
        }
    }

    /** iOS's `deinit`. */
    override fun close() {
        runtime.detachCanvas(canvas)
    }

    /**
     * A render result pixel (RGBA, 0...255) — the stand-in for iOS's `(r:g:b:a:)` tuple, printed the
     * way a Swift tuple prints so failure messages read the same on both platforms.
     */
    data class Pixel(val r: Int, val g: Int, val b: Int, val a: Int) {
        override fun toString(): String = "(r: $r, g: $g, b: $b, a: $a)"
    }

    // --- Execution ---------------------------------------------------------------------------

    fun execute(commands: List<Map<String, Any?>>, present: Boolean = true): Map<String, Any?> =
        runtime.execute(mapOf("commands" to commands, "present" to present))

    /**
     * Verifies it ran without errors. On failure the errors go straight into the message.
     * `present: false` is a **mid-frame** submit — the lifetime checks drive that boundary directly.
     */
    fun executeExpectingSuccess(
        commands: List<Map<String, Any?>>, present: Boolean = true,
    ): Map<String, Any?> {
        val result = execute(commands, present)
        if (result["ok"] != true) {
            throw ConformanceFailure("command execution failed — ${describeErrors(result)}")
        }
        return result
    }

    /** The case where an error **is** the correct outcome. Returns the error list. */
    fun executeExpectingFailure(commands: List<Map<String, Any?>>): List<Map<String, Any?>> {
        val result = execute(commands)
        if (result["ok"] != false) {
            throw ConformanceFailure("expected an error but it succeeded")
        }
        return asDictionaries(result["errors"]) ?: emptyList()
    }

    // --- Pixels ------------------------------------------------------------------------------

    fun readback(): WGPUPixelReadback = runtime.readCanvasPixels(canvas)

    /** A render result pixel (RGBA, 0...255). */
    fun pixel(x: Long, y: Long): Pixel {
        val color = readback().rgba(x, y)
        // Swift's `rounded()`: to nearest, ties away from zero. (`Math.round` alone sends a negative
        // tie toward zero, and `kotlin.math.round` sends every tie to the even neighbour.)
        val byte = { value: Float ->
            val scaled = value * 255f
            if (scaled < 0f) -Math.round(-scaled) else Math.round(scaled)
        }
        return Pixel(byte(color.x), byte(color.y), byte(color.z), byte(color.w))
    }

    /** Asserts a pixel within a tolerance (absorbing rasterization and sRGB conversion error). */
    fun expectPixel(
        x: Long,
        y: Long,
        equals: Pixel,
        tolerance: Int = 2,
        note: String = "",
    ) {
        val actual = pixel(x, y)
        val matches = abs(actual.r - equals.r) <= tolerance &&
            abs(actual.g - equals.g) <= tolerance &&
            abs(actual.b - equals.b) <= tolerance &&
            abs(actual.a - equals.a) <= tolerance
        if (!matches) {
            throw ConformanceFailure(
                "pixel ($x, $y) = $actual, expected $equals${if (note.isEmpty()) "" else " — $note"}"
            )
        }
    }

    /**
     * Captures the whole current frame as bytes — the baseline for an equivalence comparison.
     *
     * A copy: iOS's `Data` is a value, while a readback's array here is the runtime's own. A baseline
     * that aliased an array the runtime reuses would compare equal to whatever was drawn next.
     */
    fun frameBytes(): ByteArray = readback().data.copyOf()

    /**
     * Asserts the whole frame matches the baseline **byte for byte**.
     *
     * Point assertions are weak for comparing "two paths that must produce the same result" — two
     * chosen points can match by chance. Use this where **the contract itself is "the results are
     * equal"**: direct draw ↔ indirect draw, direct encoding ↔ render bundle.
     */
    fun expectFrameEquals(expected: ByteArray, note: String = "") {
        val suffix = if (note.isEmpty()) "" else " — $note"
        val actual = readback()
        if (actual.data.size != expected.size) {
            throw ConformanceFailure(
                "frame lengths differ — baseline ${expected.size}B, actual ${actual.data.size}B$suffix"
            )
        }
        val differences = expected.indices.filter { expected[it] != actual.data[it] }
        val first = differences.firstOrNull() ?: return
        val bytesPerPixel = max(actual.bytesPerRow / max(actual.width, 1), 1)
        val y = first / max(actual.bytesPerRow, 1)
        val x = (first % max(actual.bytesPerRow, 1)) / bytesPerPixel
        throw ConformanceFailure(
            "the frame differs from the baseline — ${differences.size}/${expected.size}B mismatched, " +
                "first divergence at ($x, $y): baseline ${expected[first].toUByte()} != " +
                "actual ${actual.data[first].toUByte()}$suffix"
        )
    }

    // --- Buffers -----------------------------------------------------------------------------

    /**
     * Reads a buffer **synchronously**. Readback must wait on GPU completion and is therefore
     * callback-based, so we wait here.
     *
     * @param timeout seconds.
     */
    fun readBufferSync(
        handle: Long, offset: Long = 0, size: Long? = null, timeout: Double = 10.0,
    ): ByteArray {
        val box = ResultBox()
        val semaphore = Semaphore(0)
        // For an already-completed command buffer the callback arrives **synchronously on this thread**
        // — release precedes acquire, but the semaphore counts, so there is no deadlock.
        runtime.readBuffer(handle, offset, size) { result ->
            box.value = result
            semaphore.release()
        }
        // Rather than waiting once, we split into short waits and pump in between — with no frame
        // ticker in this environment the harness is the only pump caller (`WebGPURuntime.processEvents`).
        // A runtime that needs no pump passes on the first wait, so behaviour is identical.
        waitPumping(semaphore, timeout) {
            ConformanceFailure("readBuffer did not return within ${timeout}s (handle $handle)")
        }
        val data = box.value["data"] as? ByteArray
        if (box.value["ok"] != true || data == null) {
            throw ConformanceFailure("readBuffer failed (handle $handle) — ${describeErrors(box.value)}")
        }
        return data
    }

    // iOS has one generic `readBufferSync(handle:as:size:)` that reinterprets the bytes in place.
    // The JVM cannot bind memory to a type, so there is one function per element type the checks
    // read. Buffer contents are **little-endian** (the JVM's own default is big-endian), and a
    // trailing partial element is dropped, as on iOS.

    /** `readBufferSync(handle:as: Float.self)`. */
    fun readBufferSyncAsFloat(handle: Long, size: Long? = null): List<Float> {
        val floats = littleEndian(readBufferSync(handle, size = size)).asFloatBuffer()
        return List(floats.remaining()) { floats.get(it) }
    }

    /** `readBufferSync(handle:as: UInt32.self)` — each `u32` comes out as a `Long` (0...2^32 − 1). */
    fun readBufferSyncAsUInt32(handle: Long, size: Long? = null): List<Long> {
        val words = littleEndian(readBufferSync(handle, size = size)).asIntBuffer()
        return List(words.remaining()) { words.get(it).toLong() and 0xFFFF_FFFFL }
    }

    /** `readBufferSync(handle:as: UInt8.self)`. */
    fun readBufferSyncAsUInt8(handle: Long, size: Long? = null): List<UByte> =
        readBufferSync(handle, size = size).toUInt8List()

    private fun littleEndian(data: ByteArray): ByteBuffer = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)

    /**
     * Waits on the semaphore in slices, running `processEvents()` in between.
     * Shared by checks waiting on callback-based APIs (`readBufferSync`, image decoding).
     *
     * @param timeout seconds.
     */
    fun waitPumping(
        semaphore: Semaphore,
        timeout: Double,
        onTimeout: () -> ConformanceFailure,
    ) {
        val deadline = System.nanoTime() + (timeout * 1_000_000_000.0).toLong()
        while (!semaphore.tryAcquire(10, TimeUnit.MILLISECONDS)) {
            if (System.nanoTime() >= deadline) throw onTimeout()
            runtime.processEvents()
        }
    }

    // --- Device features ---------------------------------------------------------------------

    /**
     * Optional features the adapter advertises — read **through the channel the spec defines**.
     * It never inspects backend internals, so it can be asked the same way on any runtime.
     */
    fun advertises(feature: String): Boolean {
        // Swift's `as? [String]`: a list with anything but strings in it is not a feature list.
        val features = (runtime.adapterInfo()["features"] as? List<*>)?.takeIf { list -> list.all { it is String } }
        return features?.contains(feature) ?: false
    }

    companion object {
        fun describeErrors(result: Map<String, Any?>): String {
            val errors = asDictionaries(result["errors"])
            if (errors.isNullOrEmpty()) {
                return "(no error information)"
            }
            return errors.joinToString(separator = " / ") { error ->
                val path = error["path"]?.let { " @$it" } ?: ""
                "[${error["kind"] ?: "?"}]$path ${error["message"] ?: ""}"
            }
        }
    }
}

/** The callback can come from another thread, so the value lives in a reference type (the semaphore guarantees visibility). */
private class ResultBox {
    var value: Map<String, Any?> = emptyMap()
}

// --- Reading a response ----------------------------------------------------------------------
//
// A response is `Map<String, Any?>` all the way down, and the JVM erases what Swift's conditional
// casts (`as? [String: Any]`, `as? [[String: Any]]`) check at run time. These two do that checking.

/** Swift's `value as? [String: Any]` — null unless it is a map whose every key is a string. */
internal fun asDictionary(value: Any?): Map<String, Any?>? {
    val map = value as? Map<*, *> ?: return null
    if (map.keys.any { it !is String }) return null
    @Suppress("UNCHECKED_CAST")
    return map as Map<String, Any?>
}

/** Swift's `value as? [[String: Any]]` — null unless it is a list whose every element is such a map. */
internal fun asDictionaries(value: Any?): List<Map<String, Any?>>? {
    val list = value as? List<*> ?: return null
    return list.map { asDictionary(it) ?: return null }
}

/**
 * A response number as an integer (Swift's `value as? Int`). A runtime may answer with `Int`, `Long`
 * or `Double` for the same field — `as? Long` alone would silently read an `Int` as absent.
 */
internal fun asInteger(value: Any?): Long? = (value as? Number)?.toLong()

/** Swift's `[UInt8](data)` — the bytes as unsigned values, so they compare and print as 0...255. */
internal fun ByteArray.toUInt8List(): List<UByte> = map { it.toUByte() }

// --- Bytes for a command ---------------------------------------------------------------------

/** The base64 byte string carried in the command stream. */
val List<Float>.conformanceBase64: String
    @JvmName("floatConformanceBase64")
    get() {
        val buffer = ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN)
        forEach { buffer.putFloat(it) }
        return Base64.getEncoder().encodeToString(buffer.array())
    }

val List<UShort>.conformanceBase64: String
    @JvmName("uint16ConformanceBase64")
    get() {
        val buffer = ByteBuffer.allocate(size * 2).order(ByteOrder.LITTLE_ENDIAN)
        forEach { buffer.putShort(it.toShort()) }
        return Base64.getEncoder().encodeToString(buffer.array())
    }

val List<UByte>.conformanceBase64: String
    @JvmName("uint8ConformanceBase64")
    get() = Base64.getEncoder().encodeToString(ByteArray(size) { this[it].toByte() })
