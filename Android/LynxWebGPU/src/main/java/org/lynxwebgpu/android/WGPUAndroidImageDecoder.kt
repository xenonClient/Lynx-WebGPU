package org.lynxwebgpu.android

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import java.nio.ByteBuffer
import org.lynxwebgpu.core.WGPUAlphaConversion
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUExtent3D
import org.lynxwebgpu.core.WGPUImageBitmapObject
import org.lynxwebgpu.core.WGPUImageDecodeOptions
import org.lynxwebgpu.core.WGPUImageDecoding

/**
 * Expands encoded image bytes (PNG, JPEG, WebP, HEIF, …) into RGBA8 pixels with the platform decoder
 * — the Android counterpart of iOS's ImageIO-backed `WGPUImageDecoder`.
 *
 * The output contract is the same on both platforms: R,G,B,A byte order, the image's first row first
 * in memory (top-left origin, as on the web), alpha straight unless `premultiplyAlpha` is set. No
 * EXIF orientation is applied, as `createImageBitmap` applies none.
 *
 * [decode] is `createImageBitmap`'s decode; [decodeAtSize] is `importSharedTexture`'s, which reduces
 * the image while decoding it.
 */
object WGPUAndroidImageDecoder : WGPUImageDecoding {

    override fun decode(data: ByteArray, options: WGPUImageDecodeOptions): WGPUImageBitmapObject {
        // Read the header first — the size checks below must happen **before** any pixel allocation.
        val bounds = header(data)

        val width = options.resizeWidth ?: bounds.outWidth.toLong()
        val height = options.resizeHeight ?: bounds.outHeight.toLong()
        if (width <= 0 || height <= 0) {
            throw WGPUError.validation("image size is zero (${width}x$height)")
        }
        // A decoder bomb's header or a resize to 2^31 would otherwise go straight to an allocation
        // that cannot succeed. A texture that large could not be created anyway.
        val limit = options.maxDimension
        val sourceTooLarge = limit != null && (bounds.outWidth > limit || bounds.outHeight > limit)
        if (limit != null && (width > limit || height > limit || sourceTooLarge)) {
            throw WGPUError.validation(
                "the image is larger than the device can hold in a texture " +
                    "(${maxOf(width, bounds.outWidth.toLong())}x${maxOf(height, bounds.outHeight.toLong())}, " +
                    "limit ${limit}x$limit)"
            )
        }

        return rasterize(
            data, bounds, width.toInt(), height.toInt(),
            sampleSize = 1, flipY = options.flipY, premultiplyAlpha = options.premultiplyAlpha,
        )
    }

    override fun pixelSize(data: ByteArray): WGPUExtent3D {
        val bounds = header(data)
        return WGPUExtent3D(bounds.outWidth.toLong(), bounds.outHeight.toLong())
    }

    /**
     * `importSharedTexture`'s decode — the counterpart of iOS's thumbnail decode
     * (`WGPUSharedTextureUpload`): the image comes out of the decoder already reduced, so a large
     * source asked for at a fraction of its size never exists at full size in memory.
     *
     * The decoder reduces by powers of two only (`inSampleSize`), so the reduction stops at the
     * largest one that still covers the target on **both** axes — one step further and the fit below
     * would upscale — and a filtered scale takes it the rest of the way to the exact size. The peak is
     * therefore under four times the target's pixels, whatever the source's size; iOS's decoder lands
     * on the target directly.
     *
     * Unlike [decode] there is no cap on the source's size here: it is never allocated. The caller
     * has checked the target against the texture limit.
     */
    override fun decodeAtSize(data: ByteArray, width: Long, height: Long): WGPUImageBitmapObject {
        val bounds = header(data)
        if (width <= 0 || height <= 0 || width > Int.MAX_VALUE || height > Int.MAX_VALUE) {
            throw WGPUError.validation("image size is out of range (${width}x$height)")
        }

        var sampleSize = 1
        // Whole-number division on purpose: whichever way the decoder rounds a reduced side, it is
        // not below this.
        while (sampleSize <= Int.MAX_VALUE / 2 &&
            bounds.outWidth / (sampleSize * 2) >= width && bounds.outHeight / (sampleSize * 2) >= height
        ) {
            sampleSize *= 2
        }
        return rasterize(
            data, bounds, width.toInt(), height.toInt(),
            sampleSize = sampleSize, flipY = false, premultiplyAlpha = true,
        )
    }

    /**
     * Decodes (reduced by `sampleSize`), fits to exactly `targetWidth`×`targetHeight`, and copies the
     * pixels out in texture order.
     */
    private fun rasterize(
        data: ByteArray, bounds: BitmapFactory.Options, targetWidth: Int, targetHeight: Int,
        sampleSize: Int, flipY: Boolean, premultiplyAlpha: Boolean,
    ): WGPUImageBitmapObject {
        val decodeOptions = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            // Android bitmaps are premultiplied by default, and scaling one is only defined in that
            // form — so decode premultiplied and undo it at the end when straight alpha was asked for
            // (the same route iOS takes through CoreGraphics).
            inPremultiplied = true
            inSampleSize = sampleSize
        }
        var bitmap = try {
            BitmapFactory.decodeByteArray(data, 0, data.size, decodeOptions)
        } catch (_: OutOfMemoryError) {
            throw WGPUError.outOfMemory("could not decode the image (${bounds.outWidth}x${bounds.outHeight})")
        } ?: throw undecodable(data)

        try {
            // A hardware or wide-gamut config cannot be copied out as RGBA8 bytes.
            if (bitmap.config != Bitmap.Config.ARGB_8888) {
                val converted = bitmap.copy(Bitmap.Config.ARGB_8888, false)
                    ?: throw WGPUError.outOfMemory("could not convert the image to RGBA8")
                bitmap.recycle()
                bitmap = converted
            }

            if (targetWidth != bitmap.width || targetHeight != bitmap.height || flipY) {
                val matrix = Matrix()
                matrix.setScale(
                    targetWidth.toFloat() / bitmap.width,
                    (if (flipY) -1f else 1f) * targetHeight.toFloat() / bitmap.height,
                )
                val transformed = try {
                    Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                } catch (_: OutOfMemoryError) {
                    throw WGPUError.outOfMemory("could not create the image bitmap (${targetWidth}x$targetHeight)")
                }
                if (transformed !== bitmap) {
                    bitmap.recycle()
                    bitmap = transformed
                }
            }

            val bytesPerRow = bitmap.width.toLong() * 4
            val pixels = try {
                ByteArray(Math.toIntExact(bytesPerRow * bitmap.height))
            } catch (_: ArithmeticException) {
                throw WGPUError.outOfMemory("the image does not fit in memory (${targetWidth}x$targetHeight)")
            } catch (_: OutOfMemoryError) {
                throw WGPUError.outOfMemory("the image does not fit in memory (${targetWidth}x$targetHeight)")
            }
            // ARGB_8888 is stored R,G,B,A in memory, so the bytes come out in texture order.
            bitmap.copyPixelsToBuffer(ByteBuffer.wrap(pixels))
            if (!premultiplyAlpha) WGPUAlphaConversion.Unpremultiply.apply(pixels)

            return WGPUImageBitmapObject(
                width = bitmap.width.toLong(),
                height = bitmap.height.toLong(),
                pixels = pixels,
                bytesPerRow = bytesPerRow,
                premultiplied = premultiplyAlpha,
            )
        } finally {
            bitmap.recycle()
        }
    }

    /** The image's header — its size, with nothing decoded. */
    private fun header(data: ByteArray): BitmapFactory.Options {
        if (data.isEmpty()) throw WGPUError.validation("image data is empty")
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(data, 0, data.size, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) throw undecodable(data)
        return bounds
    }

    private fun undecodable(data: ByteArray) = WGPUError.validation(
        "could not decode the image (${data.size}B — unsupported format or corrupt data)"
    )
}
