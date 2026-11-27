package org.lynxwebgpu.core

import java.nio.ByteBuffer
import java.util.Base64
import kotlin.math.abs
import kotlin.math.truncate

/**
 * Type-safe reader over the `Map<String, Any?>` a Lynx NativeModule handed us.
 *
 * It never goes through a JSON string — Lynx already converts to plain Java containers
 * (`HashMap`/`ArrayList`/boxed numbers/`String`/`byte[]`), and serializing once more would only add
 * per-frame cost. Instead a failure throws an **error carrying a path**, so JS learns immediately
 * where the command stream went wrong.
 *
 * The Kotlin counterpart of iOS's `WGPUValueReader`. Two things differ, both forced by the JVM:
 *
 * - **Every integer comes out as `Long`.** A JS number is a double and legitimately holds values up
 *   to 2^53 − 1 (buffer sizes, offsets); a Kotlin `Int` is 32 bits where Swift's is 64. Narrowing to
 *   the 32 bits a GPU call takes is the backend's job, with a range check that names the field
 *   (wrapping silently there is exactly the trap this reader exists to prevent).
 * - **`null` is "absent".** iOS has `NSNull`; here a JS `null`/`undefined` arrives as a Kotlin `null`
 *   value under the key, and it is treated the same as a missing key (`docs/COMMAND-STREAM.md` §3-3).
 */
class WGPUValueReader(private val dictionary: Map<String, Any?>, val path: String = "") {

    val keys: List<String> get() = dictionary.keys.toList()

    fun has(key: String): Boolean = dictionary[key] != null

    private fun childPath(key: String): String = if (path.isEmpty()) key else "$path.$key"

    /**
     * Path of one field under this reader (`commands[3].indirectOffset`).
     *
     * Used when validation belongs to **the side that knows the usage**, not the side reading the
     * value — unlike a type mismatch, a rule like "must be a multiple of 4" is known only to the caller.
     */
    fun fieldPath(key: String): String = childPath(key)

    private fun value(key: String): Any? = dictionary[key]

    private fun missing(key: String) = WGPUError.validation("required field missing", childPath(key))

    private fun mismatch(key: String, expected: String) = WGPUError.validation("$expected required", childPath(key))

    // --- Integers ----------------------------------------------------------------------------

    fun requiredInt(key: String): Long {
        val raw = value(key) ?: throw missing(key)
        val number = asNumber(raw) ?: throw mismatch(key, "an integer")
        return enforceRange(number, childPath(key))
    }

    /** A non-number value falls back like an absent one; a number that is not a usable integer throws. */
    fun int(key: String, default: Long): Long = optionalInt(key) ?: default

    /** A non-number value reads as null like an absent one; a number that is not a usable integer throws. */
    fun optionalInt(key: String): Long? {
        val number = asNumber(value(key)) ?: return null
        return enforceRange(number, childPath(key))
    }

    // --- Scalars -----------------------------------------------------------------------------

    fun requiredDouble(key: String): Double {
        val raw = value(key) ?: throw missing(key)
        val number = asNumber(raw) ?: throw mismatch(key, "a number")
        return number.toDouble()
    }

    fun double(key: String, default: Double): Double = asNumber(value(key))?.toDouble() ?: default

    fun bool(key: String, default: Boolean): Boolean = when (val raw = value(key)) {
        is Boolean -> raw
        is Number -> raw.toDouble() != 0.0
        else -> default
    }

    fun requiredString(key: String): String {
        val raw = value(key) ?: throw missing(key)
        return raw as? String ?: throw mismatch(key, "a string")
    }

    fun string(key: String, default: String): String = value(key) as? String ?: default

    fun optionalString(key: String): String? = value(key) as? String

    // --- Handles -----------------------------------------------------------------------------

    fun requiredHandle(key: String): WGPUHandle = WGPUHandle(requiredInt(key))

    fun optionalHandle(key: String): WGPUHandle? = optionalInt(key)?.let(::WGPUHandle)

    // --- Enums / flags -----------------------------------------------------------------------

    /** `values` is the enum's constants in declaration order — `enumValues<T>()` at the call site. */
    fun <T : WGPUWireEnum> requiredEnum(key: String, values: Array<T>): T {
        val raw = requiredString(key)
        return values.firstOrNull { it.rawValue == raw } ?: throw WGPUError.validation(
            "unknown value \"$raw\" (allowed: ${values.joinToString(", ") { it.rawValue }})", childPath(key)
        )
    }

    inline fun <reified T> requiredEnum(key: String): T where T : Enum<T>, T : WGPUWireEnum =
        requiredEnum(key, enumValues<T>())

    inline fun <reified T> enumValue(key: String, default: T): T where T : Enum<T>, T : WGPUWireEnum =
        if (has(key)) requiredEnum(key, enumValues<T>()) else default

    inline fun <reified T> optionalEnum(key: String): T? where T : Enum<T>, T : WGPUWireEnum =
        if (has(key)) requiredEnum(key, enumValues<T>()) else null

    /** A flag bitmask as its raw integer — wrap it at the call site (`WGPUBufferUsage(reader.requiredFlags("usage"))`). */
    fun requiredFlags(key: String): Long = requiredInt(key)

    fun flags(key: String, default: Long): Long = optionalInt(key) ?: default

    // --- Nested structures -------------------------------------------------------------------

    fun requiredObject(key: String): WGPUValueReader {
        val raw = value(key) ?: throw missing(key)
        val map = asMap(raw) ?: throw mismatch(key, "an object")
        return WGPUValueReader(map, childPath(key))
    }

    /** iOS spells this `object(_:)`; `object` is a Kotlin keyword, hence the name. */
    fun optionalObject(key: String): WGPUValueReader? {
        val map = asMap(value(key)) ?: return null
        return WGPUValueReader(map, childPath(key))
    }

    fun requiredObjects(key: String): List<WGPUValueReader> {
        val raw = value(key) ?: throw missing(key)
        val array = raw as? List<*> ?: throw mismatch(key, "an array")
        return array.mapIndexed { index, element ->
            val elementPath = "${childPath(key)}[$index]"
            val map = asMap(element) ?: throw WGPUError.validation("an object is required", elementPath)
            WGPUValueReader(map, elementPath)
        }
    }

    fun objects(key: String): List<WGPUValueReader> = if (has(key)) requiredObjects(key) else emptyList()

    fun numbers(key: String): List<Double> {
        val raw = value(key) ?: throw missing(key)
        val array = raw as? List<*> ?: throw mismatch(key, "a number array")
        return array.mapIndexed { index, element ->
            asNumber(element)?.toDouble()
                ?: throw WGPUError.validation("a number is required", "${childPath(key)}[$index]")
        }
    }

    fun integers(key: String): List<Long> {
        val raw = value(key) ?: throw missing(key)
        val array = raw as? List<*> ?: throw mismatch(key, "an integer array")
        return array.mapIndexed { index, element ->
            val elementPath = "${childPath(key)}[$index]"
            val number = asNumber(element) ?: throw WGPUError.validation("an integer is required", elementPath)
            enforceRange(number, elementPath)
        }
    }

    /** A numeric map of the form `{ "name": value }` (pipeline `constants`). */
    fun numberMap(key: String): Map<String, Double> {
        val raw = asMap(value(key)) ?: return emptyMap()
        val result = LinkedHashMap<String, Double>(raw.size)
        for ((name, element) in raw) {
            asNumber(element)?.let { result[name] = it.toDouble() }
        }
        return result
    }

    fun handles(key: String): List<WGPUHandle> = integers(key).map(::WGPUHandle)

    /**
     * String array. **`null` entries stay null** — places such as a render bundle's `colorFormats`
     * use null to mean "no attachment in this slot".
     */
    fun strings(key: String): List<String?> {
        val raw = value(key) ?: return emptyList()
        val array = raw as? List<*> ?: throw mismatch(key, "a string array")
        return array.mapIndexed { index, element ->
            when (element) {
                null -> null
                is String -> element
                else -> throw WGPUError.validation("a string is required", "${childPath(key)}[$index]")
            }
        }
    }

    // --- Binary ------------------------------------------------------------------------------

    /**
     * Reads a byte sequence. Every representation the host can hand over is accepted:
     *
     * - `ByteArray` — **the path the JS shim uses.** Lynx converted an `ArrayBuffer` into it. It is
     *   returned as it is, not copied (an upload can be megabytes): Lynx builds a fresh array for each
     *   call and does not touch it again, so there is nothing to protect it from. A host that feeds
     *   this reader arrays it reuses would have to copy them itself.
     * - `ByteBuffer` — the same bytes when the host hands over a buffer instead (copied out; the
     *   buffer's own position is left untouched).
     * - a base64 string — for hand-written command streams (test harnesses).
     * - a number array — for small debugging cases.
     */
    fun requiredData(key: String): ByteArray {
        val raw = value(key) ?: throw missing(key)
        return when (raw) {
            is ByteArray -> raw
            is ByteBuffer -> ByteArray(raw.remaining()).also { raw.duplicate().get(it) }
            is String -> try {
                // `java.util.Base64` accepts input with its padding left off; iOS's decoder does
                // not, and the same stream must not be valid on one platform and invalid on the other.
                if (raw.length % 4 != 0) throw IllegalArgumentException("unpadded")
                Base64.getDecoder().decode(raw)
            } catch (_: IllegalArgumentException) {
                throw WGPUError.validation("base64 decoding failed", childPath(key))
            }
            is List<*> -> ByteArray(raw.size) { index ->
                val elementPath = "${childPath(key)}[$index]"
                val number = asNumber(raw[index])
                    ?: throw WGPUError.validation("a byte (0...255) is required", elementPath)
                // Wraps like a JS `Uint8Array` store once the value is a real integer.
                enforceRange(number, elementPath).toByte()
            }
            else -> throw mismatch(key, "an ArrayBuffer, base64 string or byte array")
        }
    }

    /** Same as `requiredData` but null when absent or unreadable. */
    fun data(key: String): ByteArray? {
        if (value(key) == null) return null
        return try {
            requiredData(key)
        } catch (_: WGPUError) {
            null
        }
    }

    fun optionalData(key: String): ByteArray? = if (has(key)) requiredData(key) else null

    // --- Composite values --------------------------------------------------------------------

    /** Accepts both `{r,g,b,a}` and `[r,g,b,a]` (WebGPU `GPUColor`). */
    fun color(key: String, default: WGPUColor): WGPUColor {
        val raw = value(key) ?: return default
        asMap(raw)?.let { map ->
            val reader = WGPUValueReader(map, childPath(key))
            return WGPUColor(
                red = reader.double("r", 0.0),
                green = reader.double("g", 0.0),
                blue = reader.double("b", 0.0),
                alpha = reader.double("a", 1.0),
            )
        }
        if (raw is List<*>) {
            val components = raw.mapNotNull { asNumber(it)?.toDouble() }
            if (components.size < 3) {
                throw WGPUError.validation("a color needs at least 3 components", childPath(key))
            }
            return WGPUColor(components[0], components[1], components[2], components.getOrElse(3) { 1.0 })
        }
        throw mismatch(key, "a color ({r,g,b,a} or [r,g,b,a])")
    }

    /** `{width,height,depthOrArrayLayers}` or `[w,h,d]` (WebGPU `GPUExtent3D`). */
    fun requiredExtent(key: String): WGPUExtent3D {
        val raw = value(key) ?: throw missing(key)
        asMap(raw)?.let { map ->
            val reader = WGPUValueReader(map, childPath(key))
            return WGPUExtent3D(
                width = reader.requiredInt("width"),
                height = reader.int("height", 1),
                depthOrArrayLayers = reader.int("depthOrArrayLayers", 1),
            )
        }
        if (raw is List<*>) {
            val components = integerComponents(raw, key)
            val width = components.firstOrNull()
                ?: throw WGPUError.validation("a size needs at least 1 component", childPath(key))
            return WGPUExtent3D(width, components.getOrElse(1) { 1 }, components.getOrElse(2) { 1 })
        }
        throw mismatch(key, "a size ({width,height,…} or [w,h,d])")
    }

    /**
     * Same as `requiredExtent` but null when absent — for callers that default to the source size.
     * A present but unreadable size is an error, not "absent": falling back to the source size would
     * silently copy more than was asked for.
     */
    fun extent(key: String): WGPUExtent3D? = if (value(key) == null) null else requiredExtent(key)

    /** `{x,y,z}` or `[x,y,z]` (WebGPU `GPUOrigin3D`). Absent means the origin. */
    fun origin(key: String): WGPUOrigin3D {
        val raw = value(key) ?: return WGPUOrigin3D()
        asMap(raw)?.let { map ->
            val reader = WGPUValueReader(map, childPath(key))
            return WGPUOrigin3D(reader.int("x", 0), reader.int("y", 0), reader.int("z", 0))
        }
        if (raw is List<*>) {
            val components = integerComponents(raw, key)
            return WGPUOrigin3D(
                components.getOrElse(0) { 0 }, components.getOrElse(1) { 0 }, components.getOrElse(2) { 0 }
            )
        }
        throw mismatch(key, "an origin ({x,y,z} or [x,y,z])")
    }

    /**
     * The numbers of a `[w,h,d]` / `[x,y,z]` array form. Non-numbers are skipped; numbers go through
     * `enforceRange` with their index in the path.
     */
    private fun integerComponents(array: List<*>, key: String): List<Long> {
        val result = ArrayList<Long>(array.size)
        array.forEachIndexed { index, element ->
            asNumber(element)?.let { result.add(enforceRange(it, "${childPath(key)}[$index]")) }
        }
        return result
    }

    companion object {
        /** Largest integer a JS number holds exactly (`Number.MAX_SAFE_INTEGER`, 2^53 − 1). */
        const val maxSafeInteger: Long = 9_007_199_254_740_991L

        /**
         * The **single** conversion from a payload number to an integer — every integer accessor goes
         * through it.
         *
         * JS numbers are doubles, so NaN, ±Infinity and 1e20 all arrive here, and `Double.toLong()`
         * silently saturates each of them into a plausible-looking integer. This follows WebIDL
         * `[EnforceRange]` instead: non-finite → error, otherwise truncate toward zero, then outside
         * ±`maxSafeInteger` → error. The per-type range (`unsigned long`, …) stays with the caller that
         * knows the usage; this only guarantees the value is a real integer.
         */
        internal fun enforceRange(number: Number, path: String): Long {
            val double = number.toDouble()
            if (!double.isFinite()) {
                throw WGPUError.validation("an integer is required (got ${describe(double)})", path)
            }
            val truncated = truncate(double)
            if (abs(truncated) > maxSafeInteger.toDouble()) {
                throw WGPUError.validation(
                    "${describe(double)} is outside the safe integer range ±(2^53 - 1)", path
                )
            }
            return truncated.toLong()
        }

        /**
         * A double spelled the way Swift's `description` spells it (`nan`, `inf`, `1e+20`,
         * `9007199254740992.0`) rather than the JVM's (`NaN`, `Infinity`, `1.0E20`,
         * `9.007199254740992E15`).
         *
         * These numbers end up inside error messages, and an error message is part of what a bundle
         * author sees and what the conformance checks compare — so the same bad value has to read the
         * same on both platforms. Swift switches to exponent form from 1e16 up and below 1e-4; in
         * between it prints positionally with at least one fractional digit.
         */
        internal fun describe(value: Double): String {
            if (value.isNaN()) return "nan"
            if (value.isInfinite()) return if (value > 0) "inf" else "-inf"
            if (value == 0.0) return if (1.0 / value < 0) "-0.0" else "0.0"
            val magnitude = abs(value)
            // The digits are the JVM's own. They are the shortest that round-trip except at the very
            // bottom of the subnormal range (the JVM prints 4.9E-324 where Swift prints 5e-324).
            val decimal = java.math.BigDecimal(java.lang.Double.toString(magnitude)).stripTrailingZeros()
            val digits = decimal.unscaledValue().toString()
            // `decimal == 0.d1d2… × 10^exponent10`, so `exponent10 - 1` is the scientific exponent.
            val exponent10 = digits.length - decimal.scale()
            val sign = if (value < 0) "-" else ""
            val positional = magnitude < 1e16 && magnitude >= 1e-4
            if (positional) {
                val plain = when {
                    exponent10 <= 0 -> "0." + "0".repeat(-exponent10) + digits
                    exponent10 >= digits.length -> digits + "0".repeat(exponent10 - digits.length) + ".0"
                    else -> digits.substring(0, exponent10) + "." + digits.substring(exponent10)
                }
                return sign + plain
            }
            val exponent = exponent10 - 1
            val mantissa = if (digits.length == 1) digits else digits[0] + "." + digits.substring(1)
            val exponentSign = if (exponent < 0) "-" else "+"
            return sign + mantissa + "e" + exponentSign + abs(exponent).toString().padStart(2, '0')
        }

        /**
         * A payload value as a number. A JS boolean counts as 1/0 — on iOS both arrive as `NSNumber`
         * and read interchangeably, so the same stream must not decode differently here.
         */
        internal fun asNumber(value: Any?): Number? = when (value) {
            is Number -> value
            is Boolean -> if (value) 1 else 0
            else -> null
        }

        /** A payload value as a string-keyed map, or null when it is not an object. */
        @Suppress("UNCHECKED_CAST")
        internal fun asMap(value: Any?): Map<String, Any?>? = value as? Map<String, Any?>
    }
}

/** WebGPU `GPUColor`. */
data class WGPUColor(
    val red: Double = 0.0,
    val green: Double = 0.0,
    val blue: Double = 0.0,
    val alpha: Double = 1.0,
) {
    companion object {
        val transparent = WGPUColor(0.0, 0.0, 0.0, 0.0)
        val black = WGPUColor(0.0, 0.0, 0.0, 1.0)
    }
}

/** WebGPU `GPUExtent3D`. */
data class WGPUExtent3D(val width: Long, val height: Long = 1, val depthOrArrayLayers: Long = 1)

/** WebGPU `GPUOrigin3D`. */
data class WGPUOrigin3D(val x: Long = 0, val y: Long = 0, val z: Long = 0)
