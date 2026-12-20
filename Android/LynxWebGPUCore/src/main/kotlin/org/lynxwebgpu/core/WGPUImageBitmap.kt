package org.lynxwebgpu.core

/**
 * `createImageBitmap()` decode options (a subset of the spec's `ImageBitmapOptions`).
 *
 * It holds values only, so it is backend- and platform-independent.
 */
class WGPUImageDecodeOptions(
    /**
     * Flips top to bottom. Web images have a top-left origin, and depending on the texture coordinate
     * system a flip is sometimes needed (`copyExternalImageToTexture`'s `flipY`).
     */
    val flipY: Boolean = false,
    /**
     * Whether to premultiply alpha into the color. The spec's `premultiplyAlpha`
     * `'premultiply'`/`'none'`. `'default'` is source-defined; unpremultiplied is the baseline here.
     */
    val premultiplyAlpha: Boolean = false,
    /** Target size (`resizeWidth`/`resizeHeight`). Null keeps the original size. */
    val resizeWidth: Long? = null,
    val resizeHeight: Long? = null,
    /**
     * The largest width or height the decoded image may have — the runtime sets it to the device's
     * `maxTextureDimension2D`. A larger image (a decoder bomb's header, a resize to 2^31) is rejected
     * as a validation error instead of attempting the allocation.
     */
    val maxDimension: Long? = null,
) {
    fun withMaxDimension(limit: Long?): WGPUImageDecodeOptions =
        WGPUImageDecodeOptions(flipY, premultiplyAlpha, resizeWidth, resizeHeight, limit)
}

/**
 * A decoded image — this is the spec's `ImageBitmap`.
 *
 * It plays the same role as what the web's `createImageBitmap()` returns, and for the same reason it
 * is **not a texture**: it is not on the GPU yet, and at this stage only the size matters. JS creates
 * a texture of that size and uploads it with `copyExternalImageToTexture`.
 */
class WGPUImageBitmapObject(
    val width: Long,
    val height: Long,
    /** RGBA8 pixels (row stride = `bytesPerRow`). */
    val pixels: ByteArray,
    val bytesPerRow: Long,
    /** Whether the color has alpha premultiplied in (`createImageBitmap`'s `premultiplyAlpha`). */
    val premultiplied: Boolean,
)

/**
 * Expands encoded image bytes (PNG, JPEG, WebP, HEIF, …) into RGBA8 pixels.
 *
 * On the web the browser does this. Lynx has neither `ImageBitmap` nor `<img>`, so the platform's
 * decoder stands in — far faster than an app decoding PNG by hand in JS. iOS calls ImageIO from Core
 * directly; here the decoder is an interface because this module cannot see `android.graphics`
 * (the Android library supplies `WGPUAndroidImageDecoder`).
 */
interface WGPUImageDecoding {
    /** Returns an RGBA8 image. Throws `WGPUError.validation` when the bytes cannot be decoded. */
    fun decode(data: ByteArray, options: WGPUImageDecodeOptions): WGPUImageBitmapObject

    /**
     * The image's pixel size (`width`, `height`) — what `importSharedTexture` derives its target size
     * from, **before** anything is decoded at a size nobody asked for. Throws `WGPUError.validation`
     * when the bytes are not an image.
     *
     * A decoder should read it from the header. This default decodes the whole image to find out —
     * correct, and as expensive as that sounds.
     */
    fun pixelSize(data: ByteArray): WGPUExtent3D {
        val decoded = decode(data, WGPUImageDecodeOptions())
        return WGPUExtent3D(decoded.width, decoded.height)
    }

    /**
     * Decodes for `importSharedTexture`: an RGBA8 image of exactly `width`×`height`, alpha
     * **premultiplied**, the first row first, no EXIF orientation applied.
     *
     * A decoder should decode **straight to (about) the target size**, so a large source asked for at
     * a fraction of its size never exists at full size in memory — unlike [decode], this path has no
     * cap on the source's size, only on the target's (the caller checks it). This default goes
     * through [decode] and pays for the full-size image.
     */
    fun decodeAtSize(data: ByteArray, width: Long, height: Long): WGPUImageBitmapObject =
        decode(data, WGPUImageDecodeOptions(premultiplyAlpha = true, resizeWidth = width, resizeHeight = height))
}

/**
 * Converts RGBA8 pixels between premultiplied and straight alpha, in place.
 *
 * Shared by the decoder (`premultiplyAlpha: 'none'` undoes a premultiplied decode) and by
 * `copyExternalImageToTexture` (the destination's `premultipliedAlpha` differs from the bitmap's).
 */
enum class WGPUAlphaConversion {
    /** Straight → premultiplied: each color channel times alpha, rounded. */
    Premultiply,

    /**
     * Premultiplied → straight. The lower the alpha the less information survives, so it is **not
     * fully recoverable** — when exact values matter, keep the data premultiplied end to end, or
     * upload the straight original with `writeTexture` in the first place.
     */
    Unpremultiply;

    /** @param pixels RGBA8 (or BGRA8 — only the alpha position matters), 4 bytes per pixel. */
    fun apply(pixels: ByteArray, offset: Int = 0, length: Int = pixels.size - offset) {
        var index = offset
        val end = offset + length - (length % 4)
        while (index < end) {
            val alpha = pixels[index + 3].toInt() and 0xFF
            if (alpha < 255) {
                for (channel in 0 until 3) {
                    val value = pixels[index + channel].toInt() and 0xFF
                    when (this) {
                        Premultiply -> pixels[index + channel] = ((value * alpha + 127) / 255).toByte()
                        // Fully transparent has no color to recover — it stays as it is.
                        Unpremultiply -> if (alpha > 0) {
                            pixels[index + channel] = minOf(255, (value * 255 + alpha / 2) / alpha).toByte()
                        }
                    }
                }
            }
            index += 4
        }
    }
}
