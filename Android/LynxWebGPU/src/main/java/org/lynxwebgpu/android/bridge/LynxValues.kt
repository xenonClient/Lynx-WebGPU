package org.lynxwebgpu.android.bridge

import com.lynx.react.bridge.JavaOnlyArray
import com.lynx.react.bridge.JavaOnlyMap
import com.lynx.react.bridge.ReadableMap

/**
 * Conversions at the Lynx boundary.
 *
 * The contract side (`LynxWebGPUCore`) speaks plain Kotlin containers — `Map<String, Any?>`,
 * `List<Any?>`, boxed numbers, `String`, `ByteArray` — so that it never sees a Lynx type. This is
 * the one place the two vocabularies meet.
 */
internal object LynxValues {

    /**
     * Lynx → contract. `JavaOnlyMap`, what Lynx hands a module method, **is** a `HashMap<String,
     * Object>` with `JavaOnlyMap`/`JavaOnlyArray` nested inside, so it is read in place — no copy
     * and no per-field bridging. Any other `ReadableMap` implementation is copied out once.
     *
     * Unlike iOS there is nothing to materialize first (`WGPUPayload` there): these are Java
     * containers Lynx built for this call and does not reuse.
     */
    @Suppress("UNCHECKED_CAST")
    fun toMap(map: ReadableMap?): Map<String, Any?> = when (map) {
        null -> emptyMap()
        is Map<*, *> -> map as Map<String, Any?>
        else -> map.asHashMap()
    }

    /**
     * Contract → Lynx, deep.
     *
     * **A `Long` goes out as an `Int` when it fits and as a `Double` otherwise.** Lynx carries a
     * Java `long` to JS as a 64-bit integer object, not a JS number, and the shim does arithmetic
     * on these values (`width`, `byteLength`, `objects`). Everything the contract reports is within
     * ±2^53, where a `Double` is exact.
     */
    fun toLynx(value: Any?): Any? = when (value) {
        null -> null
        is Map<*, *> -> JavaOnlyMap().also { out ->
            for ((key, element) in value) out[key as String] = toLynx(element)
        }
        is List<*> -> JavaOnlyArray().also { out ->
            for (element in value) out.add(toLynx(element))
        }
        is Long -> if (value in Int.MIN_VALUE..Int.MAX_VALUE) value.toInt() else value.toDouble()
        is Float -> value.toDouble()
        is Short -> value.toInt()
        is Byte -> value.toInt()
        // String, Boolean, Int, Double, ByteArray (→ ArrayBuffer) go as they are.
        else -> value
    }

    fun toLynxMap(map: Map<String, Any?>): JavaOnlyMap = toLynx(map) as JavaOnlyMap
}
