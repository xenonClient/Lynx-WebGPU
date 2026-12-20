package org.lynxwebgpu.android

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.ByteArrayOutputStream
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUExtent3D
import org.lynxwebgpu.core.WGPUImageDecodeOptions

/**
 * The platform decoder's two decodes: `createImageBitmap`'s ([WGPUAndroidImageDecoder.decode]) and
 * `importSharedTexture`'s ([WGPUAndroidImageDecoder.decodeAtSize]), which reduces while decoding.
 */
@RunWith(AndroidJUnit4::class)
class WGPUAndroidImageDecoderTest {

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

    private fun assertClose(expected: List<Int>, pixels: ByteArray, at: Int, note: String) {
        val actual = (0 until 4).map { pixels[at + it].toInt() and 0xFF }
        assertTrue("$note — expected $expected, got $actual", expected.indices.all { abs(expected[it] - actual[it]) <= 2 })
    }

    @Test
    fun pixelSizeReadsTheHeader() {
        assertEquals(WGPUExtent3D(300, 120), WGPUAndroidImageDecoder.pixelSize(png(300, 120) { _, _ -> -1 }))
    }

    /** Whatever the ratio — a whole power of two, an odd one, none, an enlargement — the size is the one asked for. */
    @Test
    fun decodeAtSizeProducesExactlyTheSizeAskedFor() {
        // Left half one colour, right half another, so a reduced image can be told from a cropped one.
        val source = png(1000, 600) { x, _ -> if (x < 500) 0xFF204060.toInt() else 0xFFC0A080.toInt() }

        for ((width, height) in listOf(125L to 75L, 100L to 60L, 333L to 77L, 501L to 301L, 1000L to 600L, 1200L to 720L)) {
            val image = WGPUAndroidImageDecoder.decodeAtSize(source, width, height)

            assertEquals("${width}x$height", width to height, image.width to image.height)
            assertEquals(width * 4, image.bytesPerRow)
            assertEquals((width * height * 4).toInt(), image.pixels.size)
            assertTrue(image.premultiplied)
            val row = (height / 2 * image.bytesPerRow).toInt()
            assertClose(listOf(0x20, 0x40, 0x60, 255), image.pixels, row + (width / 4 * 4).toInt(), "${width}x$height left half")
            assertClose(listOf(0xC0, 0xA0, 0x80, 255), image.pixels, row + (width * 3 / 4 * 4).toInt(), "${width}x$height right half")
        }
    }

    @Test
    fun decodeAtSizeKeepsAlphaPremultipliedAndTheFirstRowFirst() {
        // Top row translucent blue, bottom rows opaque green.
        val source = png(64, 64) { _, y -> if (y < 32) 0x800000FF.toInt() else 0xFF00FF00.toInt() }

        val image = WGPUAndroidImageDecoder.decodeAtSize(source, 16, 16)

        assertClose(listOf(0, 0, 128, 128), image.pixels, 0, "the top-left pixel, premultiplied")
        assertClose(listOf(0, 255, 0, 255), image.pixels, image.pixels.size - 4, "the bottom-right pixel")
    }

    /** `createImageBitmap`'s decode is untouched by the reduced path: straight alpha unless asked otherwise. */
    @Test
    fun decodeStillAnswersWithStraightAlpha() {
        val source = png(8, 8) { _, _ -> 0x800000FF.toInt() }

        val straight = WGPUAndroidImageDecoder.decode(source, WGPUImageDecodeOptions())
        val premultiplied = WGPUAndroidImageDecoder.decode(source, WGPUImageDecodeOptions(premultiplyAlpha = true))
        val resized = WGPUAndroidImageDecoder.decode(source, WGPUImageDecodeOptions(resizeWidth = 4, resizeHeight = 2))

        assertClose(listOf(0, 0, 255, 128), straight.pixels, 0, "straight")
        assertEquals(false, straight.premultiplied)
        assertClose(listOf(0, 0, 128, 128), premultiplied.pixels, 0, "premultiplied")
        assertEquals(4L to 2L, resized.width to resized.height)
    }

    @Test
    fun bytesThatAreNotAnImageAreAValidationError() {
        val broken = byteArrayOf(1, 2, 3, 4)
        for (attempt in listOf<() -> Unit>(
            { WGPUAndroidImageDecoder.pixelSize(broken) },
            { WGPUAndroidImageDecoder.decodeAtSize(broken, 4, 4) },
            { WGPUAndroidImageDecoder.pixelSize(ByteArray(0)) },
        )) {
            val error = assertThrows(WGPUError::class.java) { attempt() }
            assertEquals(WGPUError.Kind.Validation, error.kind)
        }
    }
}
