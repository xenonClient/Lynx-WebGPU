package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Test

/**
 * The **size arithmetic** of block-compressed formats. No GPU needed.
 *
 * Every place that is easy to get wrong with compressed formats is gathered here: misreading the
 * block size from the name, guessing 8/16 bytes per block wrongly, counting rows in pixels. All
 * three upload misaligned pixels **with no error**, so the arithmetic is pinned down as values.
 */
class WGPUCompressedFormatTests {
    /**
     * Every compressed format must be `isCompressed` and every uncompressed one must not —
     * that one distinction decides the `bytesPerRow`/`blockRows` path.
     */
    @Test
    fun test_compressionFlagMatchesTheName() {
        for (format in WGPUTextureFormat.entries) {
            val looksCompressed = format.rawValue.startsWith("bc") ||
                format.rawValue.startsWith("etc2-") ||
                format.rawValue.startsWith("eac-") ||
                format.rawValue.startsWith("astc-")
            assertEquals(format.rawValue, looksCompressed, format.isCompressed)
        }
    }

    @Test
    fun test_uncompressedBlocksAre1x1AndBlockSizeEqualsPixelSize() {
        for (format in WGPUTextureFormat.entries.filter { !it.isCompressed }) {
            assertEquals(format.rawValue, 1L, format.blockWidth)
            assertEquals(format.rawValue, 1L, format.blockHeight)
            assertEquals(format.rawValue, format.bytesPerPixel, format.bytesPerBlock)
            // With a 1×1 block the row calculation must match the old formula (the existing path is unchanged).
            assertEquals(format.rawValue, 7 * format.bytesPerPixel, format.bytesPerRow(width = 7))
            assertEquals(format.rawValue, 7L, format.blockRows(height = 7))
        }
    }

    @Test
    fun test_bcAndETC2AreAll4x4Blocks() {
        val formats = WGPUTextureFormat.entries.filter {
            it.rawValue.startsWith("bc") || it.rawValue.startsWith("etc2-") || it.rawValue.startsWith("eac-")
        }
        for (format in formats) {
            assertEquals(format.rawValue, 4L, format.blockSize.width)
            assertEquals(format.rawValue, 4L, format.blockSize.height)
        }
    }

    /**
     * ASTC carries its block size **inside the name**. A parsing mistake silently falls back to (1,1)
     * and computes a compressed texture as if it were uncompressed — so we check all of them.
     */
    @Test
    fun test_astcBlockSizesAreReadFromTheName() {
        val expected = listOf(
            Triple("astc-4x4", 4L, 4L), Triple("astc-5x4", 5L, 4L), Triple("astc-5x5", 5L, 5L),
            Triple("astc-6x5", 6L, 5L), Triple("astc-6x6", 6L, 6L), Triple("astc-8x5", 8L, 5L),
            Triple("astc-8x6", 8L, 6L), Triple("astc-8x8", 8L, 8L), Triple("astc-10x5", 10L, 5L),
            Triple("astc-10x6", 10L, 6L), Triple("astc-10x8", 10L, 8L), Triple("astc-10x10", 10L, 10L),
            Triple("astc-12x10", 12L, 10L), Triple("astc-12x12", 12L, 12L),
        )
        var covered = 0
        for (format in WGPUTextureFormat.entries.filter { it.rawValue.startsWith("astc-") }) {
            val want = expected.firstOrNull { format.rawValue.startsWith(it.first + "-") }
            if (want == null) {
                fail("the block size of the new ASTC format '${format.rawValue}' is not in this table")
                continue
            }
            assertEquals(format.rawValue, want.second, format.blockSize.width)
            assertEquals(format.rawValue, want.third, format.blockSize.height)
            // ASTC is 16 bytes per block regardless of block size — which is why a larger block compresses more.
            assertEquals(format.rawValue, 16L, format.bytesPerBlock)
            covered += 1
        }
        assertEquals("every unorm/srgb pair must be present", expected.size * 2, covered)
    }

    /** Bytes per block is either 8 or 16. Guessing one wrong shifts the data by half. */
    @Test
    fun test_bytesPerBlockAreCorrectPerFamily() {
        val eightByte = setOf(
            "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm",
            "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb",
            "eac-r11unorm", "eac-r11snorm",
        )
        for (format in WGPUTextureFormat.entries.filter { it.isCompressed }) {
            val want = if (format.rawValue in eightByte) 8L else 16L
            assertEquals(format.rawValue, want, format.bytesPerBlock)
        }
    }

    /**
     * One row of a compressed texture counts **rounded up in blocks**. Rounding down drops the edge
     * block entirely and shifts the data — a common mistake, so it is pinned down as values.
     */
    @Test
    fun test_rowBytesAndBlockRowsRoundUp() {
        val bc1 = WGPUTextureFormat.Bc1RGBAUnorm // 4x4 blocks, 8 bytes
        assertEquals(4L * 8, bc1.bytesPerRow(width = 16))
        assertEquals("17 pixels need 5 blocks", 5L * 8, bc1.bytesPerRow(width = 17))
        assertEquals("even 1 pixel uses a whole block", 8L, bc1.bytesPerRow(width = 1))
        assertEquals(4L, bc1.blockRows(height = 16))
        assertEquals(5L, bc1.blockRows(height = 17))

        val astc = WGPUTextureFormat.Astc6x5Unorm // 6x5 blocks, 16 bytes — not square
        assertEquals(2L * 16, astc.bytesPerRow(width = 12))
        assertEquals(3L * 16, astc.bytesPerRow(width = 13))
        assertEquals(2L, astc.blockRows(height = 10))
        assertEquals("the height divides by 5 — not 6", 3L, astc.blockRows(height = 11))
    }

    /**
     * One 4×4 BC1 texture is exactly one block (8B). Shift this value and `writeTexture` either
     * rejects it as "not enough data" or uploads short data to the GPU.
     */
    @Test
    fun test_aTinyTextureIsOneWholeBlock() {
        val bc1 = WGPUTextureFormat.Bc1RGBAUnorm
        assertEquals(8L, bc1.bytesPerRow(width = 4) * bc1.blockRows(height = 4))
        // The mip chain's tail (2x2, 1x1) is one block each too — the size must never become 0.
        assertEquals(8L, bc1.bytesPerRow(width = 2) * bc1.blockRows(height = 2))
        assertEquals(8L, bc1.bytesPerRow(width = 1) * bc1.blockRows(height = 1))
    }
}
