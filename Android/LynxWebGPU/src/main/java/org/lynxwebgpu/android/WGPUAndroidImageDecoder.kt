package org.lynxwebgpu.android

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import java.nio.ByteBuffer
import org.lynxwebgpu.core.WGPUAlphaConversion
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUImageBitmapObject
import org.lynxwebgpu.core.WGPUImageDecodeOptions
import org.lynxwebgpu.core.WGPUImageDecoding

/**
 * Expands encoded image bytes (PNG, JPEG, WebP, HEIF, …) into RGBA8 pixels with the platform decoder
 * — the Android counterpart of iOS's ImageIO-backed `WGPUImageDecoder`.
 *
 * The output contract is the same on both platforms: R,G,B,A byte order, the image's first row first
 * in memory (top-left origin, as on the web), alpha straight unless `premultiplyAlpha` is set.
 */
object WGPUAndroidImageDecoder : WGPUImageDecoding {

    override fun decode(data: ByteArray, options: WGPUImageDecodeOptions): WGPUImageBitmapObject {
        if (data.isEmpty()) throw WGPUError.validation("image data is empty")

        // Read the header first — the size checks below must happen **before** any pixel allocation.
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(data, 0, data.size, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) throw undecodable(data)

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

        val decodeOptions = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            // Android bitmaps are premultiplied by default, and scaling one is only defined in that
            // form — so decode premultiplied and undo it at the end when straight alpha was asked for
            // (the same route iOS takes through CoreGraphics).
            inPremultiplied = true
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

            val targetWidth = width.toInt()
            val targetHeight = height.toInt()
            if (targetWidth != bitmap.width || targetHeight != bitmap.height || options.flipY) {
                val matrix = Matrix()
                matrix.setScale(
                    targetWidth.toFloat() / bitmap.width,
                    (if (options.flipY) -1f else 1f) * targetHeight.toFloat() / bitmap.height,
                )
                val transformed = try {
                    Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                } catch (_: OutOfMemoryError) {
                    throw WGPUError.outOfMemory("could not create the image bitmap (${width}x$height)")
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
                throw WGPUError.outOfMemory("the image does not fit in memory (${width}x$height)")
            } catch (_: OutOfMemoryError) {
                throw WGPUError.outOfMemory("the image does not fit in memory (${width}x$height)")
            }
            // ARGB_8888 is stored R,G,B,A in memory, so the bytes come out in texture order.
            bitmap.copyPixelsToBuffer(ByteBuffer.wrap(pixels))
            if (!options.premultiplyAlpha) WGPUAlphaConversion.Unpremultiply.apply(pixels)

            return WGPUImageBitmapObject(
                width = bitmap.width.toLong(),
                height = bitmap.height.toLong(),
                pixels = pixels,
                bytesPerRow = bytesPerRow,
                premultiplied = options.premultiplyAlpha,
            )
        } finally {
            bitmap.recycle()
        }
    }

    private fun undecodable(data: ByteArray) = WGPUError.validation(
        "could not decode the image (${data.size}B — unsupported format or corrupt data)"
    )
}
