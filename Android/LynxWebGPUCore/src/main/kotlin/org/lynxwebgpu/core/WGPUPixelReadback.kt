package org.lynxwebgpu.core

/**
 * Four floats — what `WGPUPixelReadback.rgba` returns.
 *
 * iOS returns a `SIMD4<Float>` there; this is its stand-in, with the same component names
 * (`x`/`y`/`z`/`w` = red/green/blue/alpha) and the same index access (`color[0]`...`color[3]`).
 *
 * Equality is the JVM's `Float.equals`, not IEEE `==`: two NaNs compare equal and `0f` differs from
 * `-0f`. Compare components yourself where that matters.
 */
data class WGPUFloat4(val x: Float, val y: Float, val z: Float, val w: Float) {
    operator fun get(index: Int): Float = when (index) {
        0 -> x
        1 -> y
        2 -> z
        3 -> w
        else -> throw IndexOutOfBoundsException("component $index is outside 0...3")
    }
}

/**
 * A 2D block of pixels read back from the GPU.
 *
 * **It does not hand back bare bytes.** Returning a readback as a plain `ByteArray` makes the caller
 * implicitly assume "this is RGBA8", and on an `rgba16float` surface it then reads silently wrong
 * values with no error. So format, size and row stride travel with the values — everything needed
 * to interpret them is here.
 *
 * Use `rgba(x, y)` when you want channel values. To handle the format yourself, read `data`
 * directly but **take the row stride from `bytesPerRow`** (it may differ from
 * `width * bytesPerPixel`).
 *
 * The Kotlin counterpart of iOS's `WGPUPixelReadback`. One thing differs: iOS's `Data` is a value,
 * while [data] here is **the array that was passed in, not a copy** (a readback can be tens of
 * megabytes). Whoever builds one hands the array over and must not write to it afterwards.
 */
class WGPUPixelReadback(
    /** Pixel bytes. One row is `bytesPerRow` bytes, and there are `height` rows. */
    val data: ByteArray,
    /** What format `data` is in. Never interpret the bytes without consulting this. */
    val format: WGPUTextureFormat,
    val width: Long,
    val height: Long,
    /** Row stride. With padding it exceeds `width * format.bytesPerPixel`. */
    val bytesPerRow: Long,
) {
    /** Bytes per pixel. */
    val bytesPerPixel: Long get() = format.bytesPerPixel

    /**
     * Expands one pixel into RGBA floats.
     *
     * Missing channels are filled with 0 for RGB and 1 for A (the same rule WebGPU uses when a
     * shader reads a texture). `bgra8unorm` and friends are reordered into RGBA.
     *
     * **No color-space conversion happens.** Even a `-srgb` format is merely normalized to 0...1
     * as stored, so a caller who needs linear values converts them. Float formats are not
     * normalized at all, so **values above 1.0 and negative values survive intact** — that is what
     * makes verifying HDR results possible.
     *
     * @throws WGPUError `validation` if the coordinate is out of range, or if the format cannot
     *   be expanded into channels (packed or integer formats). Interpret `data` directly for those.
     */
    fun rgba(x: Long, y: Long): WGPUFloat4 {
        if (x < 0 || y < 0 || x >= width || y >= height) {
            throw WGPUError.validation("pixel ($x, $y) is outside the $width×$height bounds")
        }
        val layout = channelLayout(of = format) ?: throw WGPUError.validation(
            "${format.rawValue} cannot be expanded by rgba(x:y:) — interpret data directly"
        )
        val stride = bytesPerPixel
        // Exact arithmetic: a product that overflows 64 bits would otherwise wrap around into a
        // plausible offset and read some other pixel. Past 64 bits it is certainly outside the array.
        val offset = try {
            Math.addExact(Math.multiplyExact(y, bytesPerRow), Math.multiplyExact(x, stride))
        } catch (_: ArithmeticException) {
            -1L
        }
        if (offset < 0 || offset > data.size - stride) {
            throw WGPUError.validation(
                "bytes for pixel ($x, $y) fall outside the buffer (${data.size}B) — check bytesPerRow ($bytesPerRow)"
            )
        }

        // In bounds of a ByteArray from here on, so the offset fits an Int.
        val base = offset.toInt()
        val result = floatArrayOf(0f, 0f, 0f, 1f)
        for (channel in 0 until layout.count) {
            result[channel] = when (layout.kind) {
                // `Byte` is signed — an unorm channel has to be widened without the sign.
                ChannelKind.Unorm8 -> (data[base + channel].toInt() and 0xFF).toFloat() / 255f
                // In snorm both -128 and -127 are -1.0 (the spec's clamping rule).
                ChannelKind.Snorm8 -> maxOf(data[base + channel].toFloat() / 127f, -1f)
                ChannelKind.Float16 -> float(fromHalf = littleEndian16(base + channel * 2))
                ChannelKind.Float32 -> Float.fromBits(littleEndian32(base + channel * 4))
            }
        }
        return if (layout.isBGRA) {
            WGPUFloat4(result[2], result[1], result[0], result[3])
        } else {
            WGPUFloat4(result[0], result[1], result[2], result[3])
        }
    }

    // GPU readbacks are little-endian on every platform this runs on (iOS reads them in native
    // order, which is little-endian there too). Assembled by hand so the JVM's byte order and the
    // sign of `Byte` are both out of the picture.

    private fun littleEndian16(offset: Int): Int =
        (data[offset].toInt() and 0xFF) or ((data[offset + 1].toInt() and 0xFF) shl 8)

    private fun littleEndian32(offset: Int): Int =
        littleEndian16(offset) or (littleEndian16(offset + 2) shl 16)

    // Value equality, as on iOS (`Equatable`). Written out rather than a `data class` because an
    // array field would compare by identity there.
    override fun equals(other: Any?): Boolean =
        other is WGPUPixelReadback && format == other.format && width == other.width &&
            height == other.height && bytesPerRow == other.bytesPerRow && data.contentEquals(other.data)

    override fun hashCode(): Int {
        var result = data.contentHashCode()
        result = 31 * result + format.hashCode()
        result = 31 * result + width.hashCode()
        result = 31 * result + height.hashCode()
        result = 31 * result + bytesPerRow.hashCode()
        return result
    }

    override fun toString(): String =
        "WGPUPixelReadback(format=${format.rawValue}, width=$width, height=$height, " +
            "bytesPerRow=$bytesPerRow, data=${data.size}B)"

    // --- Channel layout ----------------------------------------------------------------------

    private enum class ChannelKind { Unorm8, Snorm8, Float16, Float32 }

    private class ChannelLayout(val kind: ChannelKind, val count: Int, val isBGRA: Boolean = false)

    companion object {
        /**
         * Handles only formats whose channels sit in uniform-width slots.
         * Formats that pack bits across channel boundaries (`rgb10a2unorm`, `rgb10a2uint`,
         * `rg11b10ufloat`, `rgb9e5ufloat`) and integer formats return null — expanding those into
         * normalized floats would distort the values, so we leave them to the caller.
         */
        private fun channelLayout(of: WGPUTextureFormat): ChannelLayout? = when (of) {
            WGPUTextureFormat.R8unorm -> ChannelLayout(ChannelKind.Unorm8, 1)
            WGPUTextureFormat.Rg8unorm -> ChannelLayout(ChannelKind.Unorm8, 2)
            WGPUTextureFormat.Rgba8unorm, WGPUTextureFormat.Rgba8unormSRGB -> ChannelLayout(ChannelKind.Unorm8, 4)
            WGPUTextureFormat.Bgra8unorm, WGPUTextureFormat.Bgra8unormSRGB ->
                ChannelLayout(ChannelKind.Unorm8, 4, isBGRA = true)
            WGPUTextureFormat.R8snorm -> ChannelLayout(ChannelKind.Snorm8, 1)
            WGPUTextureFormat.Rg8snorm -> ChannelLayout(ChannelKind.Snorm8, 2)
            WGPUTextureFormat.Rgba8snorm -> ChannelLayout(ChannelKind.Snorm8, 4)
            WGPUTextureFormat.R16float -> ChannelLayout(ChannelKind.Float16, 1)
            WGPUTextureFormat.Rg16float -> ChannelLayout(ChannelKind.Float16, 2)
            WGPUTextureFormat.Rgba16float -> ChannelLayout(ChannelKind.Float16, 4)
            WGPUTextureFormat.R32float -> ChannelLayout(ChannelKind.Float32, 1)
            WGPUTextureFormat.Rg32float -> ChannelLayout(ChannelKind.Float32, 2)
            WGPUTextureFormat.Rgba32float -> ChannelLayout(ChannelKind.Float32, 4)
            else -> null
        }

        // --- half → float --------------------------------------------------------------------

        /**
         * Expands IEEE 754 binary16 bits into a `Float`. Only the low 16 bits of [fromHalf] are read.
         *
         * Expanded by hand with bit manipulation: the JDK's own conversion
         * (`Float.float16ToFloat`) arrived in Java 20, and this module targets 11. (iOS does the
         * same for its own reason — `Float16` is unavailable on x86_64 macOS.)
         */
        internal fun float(fromHalf: Int): Float {
            val bits = fromHalf and 0xFFFF
            val sign = (bits and 0x8000) shl 16
            val exponent = (bits shr 10) and 0x1F
            val mantissa = bits and 0x03FF

            // half's exponent bias is 15; float's is 127.
            val bias = 127 - 15

            if (exponent == 0x1F) {
                // Inf / NaN — fill the exponent with ones and carry the mantissa across.
                return Float.fromBits(sign or 0x7F80_0000 or (mantissa shl 13))
            }
            if (exponent == 0) {
                if (mantissa == 0) return Float.fromBits(sign)   // ±0
                // Subnormal — normal in float, so shift up until the implicit 1 lands in place.
                var shiftedExponent = 0
                var shiftedMantissa = mantissa
                while ((shiftedMantissa and 0x0400) == 0) {
                    shiftedMantissa = shiftedMantissa shl 1
                    shiftedExponent -= 1
                }
                shiftedMantissa = shiftedMantissa and 0x03FF
                val biased = shiftedExponent + 1 + bias
                return Float.fromBits(sign or (biased shl 23) or (shiftedMantissa shl 13))
            }
            return Float.fromBits(sign or ((exponent + bias) shl 23) or (mantissa shl 13))
        }
    }
}
