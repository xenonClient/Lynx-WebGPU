package org.lynxwebgpu.core

import java.nio.ByteBuffer
import java.util.Base64
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Command stream decoding — verified by reproducing exactly what JS sends.
 *
 * The Kotlin counterpart of iOS's `WGPUValueReaderTests`. The inputs are what the host hands over on
 * this side: boxed `Int`/`Long`/`Double`/`Boolean` where iOS has `NSNumber`, a `null` value where it
 * has `NSNull`, and a `ByteArray` where it has `Data`.
 */
class WGPUValueReaderTests {
    @Test
    fun test_scalarReadsAndDefaults() {
        val reader = WGPUValueReader(mapOf("size" to 128, "label" to "vertices", "flag" to true))

        assertEquals(128L, reader.requiredInt("size"))
        assertEquals(7L, reader.int("missing", 7))
        assertEquals("vertices", reader.requiredString("label"))
        assertTrue(reader.bool("flag", false))
        assertFalse(reader.bool("missing", false))
    }

    @Test
    fun test_aMissingRequiredFieldIsAnErrorWithAPath() {
        val reader = WGPUValueReader(mapOf("a" to 1), path = "commands[3]")

        val error = assertThrows(WGPUError::class.java) { reader.requiredInt("size") }
        assertEquals(WGPUError.Kind.Validation, error.kind)
        assertEquals("commands[3].size", error.path)
    }

    @Test
    fun test_nullIsTreatedAsAbsent() {
        // JS's `undefined` arrives as a null value under the key after crossing Lynx.
        val reader = WGPUValueReader(mapOf("label" to null))
        assertFalse(reader.has("label"))
        assertNull(reader.optionalString("label"))
    }

    @Test
    fun test_enumsParseBySpecSpellingAndListCandidatesWhenUnknown() {
        val reader = WGPUValueReader(mapOf("format" to "bgra8unorm", "topology" to "triangle-strip"))

        assertEquals(WGPUTextureFormat.Bgra8unorm, reader.requiredEnum<WGPUTextureFormat>("format"))
        assertEquals(WGPUPrimitiveTopology.TriangleStrip, reader.requiredEnum<WGPUPrimitiveTopology>("topology"))

        val bad = WGPUValueReader(mapOf("format" to "rgba8"))
        val error = assertThrows(WGPUError::class.java) { bad.requiredEnum<WGPUTextureFormat>("format") }
        assertTrue("no list of possible values: ${error.message}", error.message.contains("rgba8unorm"))
    }

    @Test
    fun test_readsBitmaskFlags() {
        val reader = WGPUValueReader(mapOf("usage" to (0x0020 or 0x0008)))
        // The reader hands back the raw mask on this side; wrapping it is the call site's job.
        val usage = WGPUBufferUsage(reader.requiredFlags("usage"))

        assertTrue(usage.contains(WGPUBufferUsage.Vertex))
        assertTrue(usage.contains(WGPUBufferUsage.CopyDst))
        assertFalse(usage.contains(WGPUBufferUsage.Uniform))
    }

    @Test
    fun test_colorAcceptsBothObjectAndArrayForms() {
        val objectForm = WGPUValueReader(mapOf("clearValue" to mapOf("r" to 1.0, "g" to 0.5, "b" to 0.0, "a" to 1.0)))
        assertEquals(
            WGPUColor(red = 1.0, green = 0.5, blue = 0.0, alpha = 1.0),
            objectForm.color("clearValue", WGPUColor.black),
        )

        val arrayForm = WGPUValueReader(mapOf("clearValue" to listOf(1.0, 0.5, 0.0)))
        assertEquals(
            WGPUColor(red = 1.0, green = 0.5, blue = 0.0, alpha = 1.0),
            arrayForm.color("clearValue", WGPUColor.black),
        )

        val missing = WGPUValueReader(emptyMap())
        assertEquals(WGPUColor.black, missing.color("clearValue", WGPUColor.black))
    }

    @Test
    fun test_extentAcceptsBothObjectAndArrayForms() {
        val objectForm = WGPUValueReader(mapOf("size" to mapOf("width" to 64, "height" to 32)))
        assertEquals(WGPUExtent3D(width = 64, height = 32), objectForm.requiredExtent("size"))

        val arrayForm = WGPUValueReader(mapOf("size" to listOf(64, 32, 6)))
        assertEquals(
            WGPUExtent3D(width = 64, height = 32, depthOrArrayLayers = 6),
            arrayForm.requiredExtent("size"),
        )
    }

    @Test
    fun test_binaryAcceptsDataBase64AndByteArrays() {
        val bytes = byteArrayOf(0xDE.toByte(), 0xAD.toByte(), 0xBE.toByte(), 0xEF.toByte())

        // The path the JS shim uses — what Lynx turned from an ArrayBuffer into a byte array arrives as-is.
        val native = WGPUValueReader(mapOf("data" to bytes))
        assertArrayEquals(bytes, native.requiredData("data"))

        // The same bytes in the other binary form a host can hand over (iOS checks `NSData` beside `Data` here).
        val bridged = WGPUValueReader(mapOf("data" to ByteBuffer.wrap(bytes)))
        assertArrayEquals(bytes, bridged.requiredData("data"))

        val base64 = WGPUValueReader(mapOf("data" to Base64.getEncoder().encodeToString(bytes)))
        assertArrayEquals(bytes, base64.requiredData("data"))

        val array = WGPUValueReader(mapOf("data" to listOf(0xDE, 0xAD, 0xBE, 0xEF)))
        assertArrayEquals(bytes, array.requiredData("data"))

        val broken = WGPUValueReader(mapOf("data" to "!!not base64!!"))
        assertThrows(WGPUError::class.java) { broken.requiredData("data") }
    }

    @Test
    fun test_aNestedArrayPathKeepsTheIndex() {
        val reader = WGPUValueReader(
            mapOf("entries" to listOf(mapOf("binding" to 0), mapOf("nope" to 1))), path = "cmd",
        )
        val entries = reader.requiredObjects("entries")

        assertEquals(2, entries.size)
        val error = assertThrows(WGPUError::class.java) { entries[1].requiredInt("binding") }
        assertEquals("cmd.entries[1].binding", error.path)
    }

    // --- Integer range (WebIDL [EnforceRange]) -----------------------------------------------

    /** What a JS number can be that `Double.toLong()` silently saturates into a plausible integer. */
    private val unusableIntegers =
        listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 1e20, -1e20)

    /** Fails when nothing is thrown, and when what is thrown is not a `WGPUError`. */
    private fun assertValidation(path: String, expression: () -> Any?) {
        val error = assertThrows(path, WGPUError::class.java) { expression() }
        assertEquals(WGPUError.Kind.Validation, error.kind)
        assertEquals(path, error.path)
    }

    @Test
    fun test_integersRejectNonFiniteAndUnsafeValuesWithTheElementPath() {
        for (bad in unusableIntegers) {
            val reader = WGPUValueReader(mapOf("offsets" to listOf(256, bad)), path = "commands[2]")
            assertValidation("commands[2].offsets[1]") { reader.integers("offsets") }
            assertValidation("commands[2].offsets[1]") { reader.handles("offsets") }
        }
    }

    @Test
    fun test_everyIntegerAccessorRejectsNonFiniteAndUnsafeValues() {
        for (bad in unusableIntegers) {
            val scalar = WGPUValueReader(mapOf("v" to bad), path = "cmd")
            assertValidation("cmd.v") { scalar.requiredInt("v") }
            assertValidation("cmd.v") { scalar.int("v", 0) }
            assertValidation("cmd.v") { scalar.optionalInt("v") }
            assertValidation("cmd.v") { scalar.requiredHandle("v") }
            assertValidation("cmd.v") { scalar.optionalHandle("v") }
            assertValidation("cmd.v") { scalar.flags("v", 0) }
            assertValidation("cmd.v") { scalar.requiredFlags("v") }

            val objectForms = WGPUValueReader(
                mapOf("size" to mapOf("width" to 4, "height" to bad), "origin" to mapOf("z" to bad)),
                path = "cmd",
            )
            assertValidation("cmd.size.height") { objectForms.requiredExtent("size") }
            assertValidation("cmd.size.height") { objectForms.extent("size") }
            assertValidation("cmd.origin.z") { objectForms.origin("origin") }

            val arrayForms = WGPUValueReader(
                mapOf("size" to listOf(4, 4, bad), "origin" to listOf(bad), "data" to listOf(1, bad)),
                path = "cmd",
            )
            assertValidation("cmd.size[2]") { arrayForms.requiredExtent("size") }
            assertValidation("cmd.size[2]") { arrayForms.extent("size") }
            assertValidation("cmd.origin[0]") { arrayForms.origin("origin") }
            assertValidation("cmd.data[1]") { arrayForms.requiredData("data") }
        }
    }

    @Test
    fun test_integerReadsTruncateWithinTheSafeIntegerRange() {
        val max = WGPUValueReader.maxSafeInteger.toDouble()
        val reader = WGPUValueReader(
            mapOf(
                "max" to max, "min" to -max, "over" to max + 1, "under" to -max - 1,
                "fraction" to 1.9, "negativeFraction" to -1.9, "flag" to true,
                "int64" to Long.MAX_VALUE, "text" to "12",
            )
        )

        assertEquals(WGPUValueReader.maxSafeInteger, reader.requiredInt("max"))
        assertEquals(-WGPUValueReader.maxSafeInteger, reader.requiredInt("min"))
        assertValidation("over") { reader.requiredInt("over") }
        assertValidation("under") { reader.requiredInt("under") }
        assertValidation("int64") { reader.requiredInt("int64") }
        // [EnforceRange] truncates toward zero.
        assertEquals(1L, reader.requiredInt("fraction"))
        assertEquals(-1L, reader.requiredInt("negativeFraction"))
        assertEquals(1L, reader.requiredInt("flag"))
        // A non-number is still "absent" for the defaulted accessors (unchanged tolerance).
        assertEquals(7L, reader.int("text", 7))
        assertNull(reader.optionalInt("text"))
        assertNull(reader.extent("missing"))
    }
}
