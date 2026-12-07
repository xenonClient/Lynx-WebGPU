package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

/**
 * Where this reader has to behave like iOS's **against the JVM's defaults** — places a straight port
 * compiles and passes the ported tests, yet answers differently for the same payload.
 */
class WGPUValueReaderParityTests {

    /** The spellings are Swift's `Double.description`, checked against the Swift toolchain's output. */
    @Test
    fun test_doublesInMessagesAreSpelledTheWaySwiftSpellsThem() {
        assertEquals("nan", WGPUValueReader.describe(Double.NaN))
        assertEquals("inf", WGPUValueReader.describe(Double.POSITIVE_INFINITY))
        assertEquals("-inf", WGPUValueReader.describe(Double.NEGATIVE_INFINITY))
        assertEquals("1e+20", WGPUValueReader.describe(1e20))
        assertEquals("-1.5e+20", WGPUValueReader.describe(-1.5e20))
        assertEquals("9007199254740992.0", WGPUValueReader.describe(9007199254740992.0))
        assertEquals("1e+16", WGPUValueReader.describe(1e16))
        assertEquals("1.5", WGPUValueReader.describe(1.5))
        assertEquals("0.0001", WGPUValueReader.describe(0.0001))
        assertEquals("1e-05", WGPUValueReader.describe(0.00001))
        assertEquals("123456789.0", WGPUValueReader.describe(123456789.0))
        assertEquals("0.1", WGPUValueReader.describe(0.1))
        assertEquals("9007199254740991.0", WGPUValueReader.describe(9007199254740991.0))
        assertEquals("1000000000000000.0", WGPUValueReader.describe(1e15))
        assertEquals("0.000123", WGPUValueReader.describe(0.000123))
        assertEquals("1.2345e-07", WGPUValueReader.describe(1.2345e-7))
        assertEquals("1.7976931348623157e+308", WGPUValueReader.describe(Double.MAX_VALUE))
        assertEquals("-0.0", WGPUValueReader.describe(-0.0))
        assertEquals("100.0", WGPUValueReader.describe(100.0))
        assertEquals("65536.25", WGPUValueReader.describe(65536.25))
    }

    @Test
    fun test_aNonFiniteIntegerIsReportedInTheSameWordsAsOnIOS() {
        val reader = WGPUValueReader(mapOf("a" to Double.NaN, "b" to 1e20))
        val notANumber = assertThrows(WGPUError::class.java) { reader.requiredInt("a") }
        assertEquals("an integer is required (got nan)", notANumber.message)
        val tooLarge = assertThrows(WGPUError::class.java) { reader.requiredInt("b") }
        assertEquals("1e+20 is outside the safe integer range ±(2^53 - 1)", tooLarge.message)
    }

    /** `java.util.Base64` would decode this; iOS's `Data(base64Encoded:)` does not. */
    @Test
    fun test_base64WithItsPaddingLeftOffIsRejected() {
        val reader = WGPUValueReader(mapOf("padded" to "3q2+7w==", "unpadded" to "3q2+7w"))
        assertEquals(4, reader.requiredData("padded").size)
        val failure = assertThrows(WGPUError::class.java) { reader.requiredData("unpadded") }
        assertEquals("base64 decoding failed", failure.message)
        assertEquals("unpadded", failure.path)
    }
}
