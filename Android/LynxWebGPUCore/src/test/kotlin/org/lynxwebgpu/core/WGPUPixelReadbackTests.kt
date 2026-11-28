package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Interpreting a readback pixel block — verified purely, with no GPU.
 *
 * What this catches is the situation where reading with the wrong format yields plausible values and no error.
 *
 * The Kotlin counterpart of iOS's `WGPUPixelReadbackTests`.
 */
class WGPUPixelReadbackTests {
    /** A byte array from 0...255 values — `byteArrayOf` would need a `.toByte()` on everything above 127. */
    private fun bytesOf(vararg values: Int): ByteArray = ByteArray(values.size) { values[it].toByte() }

    /** 16-bit values laid out little-endian, the way a GPU readback stores them. */
    private fun littleEndian16(vararg values: Int): ByteArray = ByteArray(values.size * 2) { index ->
        val value = values[index / 2]
        (if (index % 2 == 0) value else value shr 8).toByte()
    }

    // --- half → float ------------------------------------------------------------------------

    @Test
    fun test_halfBitsExpandExactlyIntoFloat() {
        assertEquals(0f, WGPUPixelReadback.float(fromHalf = 0x0000), 0f)
        assertEquals(-0.0f, WGPUPixelReadback.float(fromHalf = 0x8000), 0f)
        // A zero delta treats +0 and -0 as equal (as `==` does on iOS) — the sign has to be read off the bits.
        assertEquals((-0.0f).toRawBits(), WGPUPixelReadback.float(fromHalf = 0x8000).toRawBits())
        assertEquals(1f, WGPUPixelReadback.float(fromHalf = 0x3C00), 0f)
        assertEquals(-1f, WGPUPixelReadback.float(fromHalf = 0xBC00), 0f)
        assertEquals(2.5f, WGPUPixelReadback.float(fromHalf = 0x4100), 0f)
        // The largest normal a half can hold — far beyond the SDR range.
        assertEquals(65504f, WGPUPixelReadback.float(fromHalf = 0x7BFF), 0f)
        assertEquals(Math.scalb(1f, -14), WGPUPixelReadback.float(fromHalf = 0x0400), 1e-12f)
    }

    @Test
    fun test_halfSubnormalsAndInfinitySurvive() {
        // The smallest subnormal = 2^-24. It is normal in float, so the exponent must be shifted up.
        assertEquals(Math.scalb(1f, -24), WGPUPixelReadback.float(fromHalf = 0x0001), 1e-30f)
        // The largest subnormal = 1023 * 2^-24.
        assertEquals(1023 * Math.scalb(1f, -24), WGPUPixelReadback.float(fromHalf = 0x03FF), 1e-30f)
        assertEquals(Float.POSITIVE_INFINITY, WGPUPixelReadback.float(fromHalf = 0x7C00), 0f)
        assertEquals(Float.NEGATIVE_INFINITY, WGPUPixelReadback.float(fromHalf = 0xFC00), 0f)
        assertTrue(WGPUPixelReadback.float(fromHalf = 0x7E00).isNaN())
    }

    // --- Channel interpretation --------------------------------------------------------------

    @Test
    fun test_rgba16floatReturnsValuesOutsideSDRUnchanged() {
        // (2.5, 0.5, -1.0, 1.0) — the first and third channels are why HDR readback exists.
        val readback = WGPUPixelReadback(
            data = littleEndian16(0x4100, 0x3800, 0xBC00, 0x3C00),
            format = WGPUTextureFormat.Rgba16float, width = 1, height = 1, bytesPerRow = 8,
        )

        val color = readback.rgba(x = 0, y = 0)
        assertEquals(2.5f, color.x, 0f)
        assertEquals(0.5f, color.y, 0f)
        assertEquals(-1f, color.z, 0f)
        assertEquals(1f, color.w, 0f)
    }

    @Test
    fun test_sameBytesReadDifferentlyPerFormat() {
        // Reading one rgba16float pixel (8B) as rgba8unorm makes it look like two pixels —
        // exactly the confusion the old readPixels used to commit silently.
        val bytes = bytesOf(0x00, 0x41, 0x00, 0x38, 0x00, 0xBC, 0x00, 0x3C)

        val asHalf = WGPUPixelReadback(
            data = bytes, format = WGPUTextureFormat.Rgba16float, width = 1, height = 1, bytesPerRow = 8,
        )
        assertEquals(2.5f, asHalf.rgba(x = 0, y = 0).x, 0f)

        val asBytes = WGPUPixelReadback(
            data = bytes, format = WGPUTextureFormat.Rgba8unorm, width = 2, height = 1, bytesPerRow = 8,
        )
        assertEquals(0f, asBytes.rgba(x = 0, y = 0).x, 1e-6f)
        assertEquals(0f, asBytes.rgba(x = 1, y = 0).x, 1e-6f)
    }

    @Test
    fun test_bgraComesBackReorderedIntoRGBA() {
        val readback = WGPUPixelReadback(
            data = bytesOf(10, 20, 30, 255),
            format = WGPUTextureFormat.Bgra8unorm, width = 1, height = 1, bytesPerRow = 4,
        )
        val color = readback.rgba(x = 0, y = 0)
        assertEquals(30f / 255, color.x, 1e-6f)
        assertEquals(20f / 255, color.y, 1e-6f)
        assertEquals(10f / 255, color.z, 1e-6f)
        assertEquals(1f, color.w, 1e-6f)
    }

    @Test
    fun test_missingChannelsFillRGBWith0AndAlphaWith1() {
        val readback = WGPUPixelReadback(
            data = bytesOf(128, 64),
            format = WGPUTextureFormat.Rg8unorm, width = 1, height = 1, bytesPerRow = 2,
        )
        val color = readback.rgba(x = 0, y = 0)
        assertEquals(128f / 255, color.x, 1e-6f)
        assertEquals(64f / 255, color.y, 1e-6f)
        assertEquals(0f, color.z, 0f)
        assertEquals(1f, color.w, 0f)
    }

    @Test
    fun test_rowPaddingIsSkippedUsingBytesPerRow() {
        // 2×2 at 4B per pixel, but a 12B row stride (4B of padding per row).
        var data = ByteArray(0)
        for (row in 0 until 2) {
            for (column in 0 until 2) {
                data += bytesOf(row * 10 + column, 0, 0, 255)
            }
            data += bytesOf(0xFF, 0xFF, 0xFF, 0xFF)
        }
        val readback = WGPUPixelReadback(
            data = data, format = WGPUTextureFormat.Rgba8unorm, width = 2, height = 2, bytesPerRow = 12,
        )
        assertEquals(11f / 255, readback.rgba(x = 1, y = 1).x, 1e-6f)
    }

    // --- Errors ------------------------------------------------------------------------------

    @Test
    fun test_anOutOfRangeCoordinateIsAnError() {
        val readback = WGPUPixelReadback(
            data = ByteArray(16), format = WGPUTextureFormat.Rgba8unorm, width = 2, height = 2, bytesPerRow = 8,
        )
        val error = assertThrows(WGPUError::class.java) { readback.rgba(x = 2, y = 0) }
        assertEquals(WGPUError.Kind.Validation, error.kind)
        assertThrows(WGPUError::class.java) { readback.rgba(x = 0, y = -1) }
    }

    @Test
    fun test_aFormatThatCannotExpandIntoChannelsDoesNotPassSilently() {
        // Packed and integer formats distort when expanded into normalized floats → throw, telling the caller to read data directly.
        val formats = listOf(
            WGPUTextureFormat.Rgb10a2unorm, WGPUTextureFormat.Rgb10a2uint, WGPUTextureFormat.Rg11b10ufloat,
            WGPUTextureFormat.Rgb9e5ufloat, WGPUTextureFormat.Rgba8uint, WGPUTextureFormat.Rgba16uint,
        )
        for (format in formats) {
            val readback = WGPUPixelReadback(
                data = ByteArray(format.bytesPerPixel.toInt()),
                format = format, width = 1, height = 1, bytesPerRow = format.bytesPerPixel,
            )
            val error = assertThrows(format.rawValue, WGPUError::class.java) { readback.rgba(x = 0, y = 0) }
            assertEquals(format.rawValue, WGPUError.Kind.Validation, error.kind)
        }
    }

    @Test
    fun test_tooFewBytesIsAnErrorRatherThanAWrongValue() {
        val readback = WGPUPixelReadback(
            data = ByteArray(4), format = WGPUTextureFormat.Rgba8unorm, width = 2, height = 2, bytesPerRow = 8,
        )
        assertThrows(WGPUError::class.java) { readback.rgba(x = 0, y = 1) }
    }
}
