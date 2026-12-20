package org.lynxwebgpu.core

import kotlin.math.ceil

/**
 * What JS's `importSharedTexture(device, {key, url, resizeWidth?, resizeHeight?, label?})` asks for.
 *
 * A shared texture is decoded and uploaded **once per (device, key)** and handed to every request on
 * that device that asks for the key. Handles are issued per JS runtime and mean nothing across views,
 * so the key is a string the caller chooses.
 *
 * **The key is the caller's promise about the pixels.** The same key must always mean the same image
 * at the same size — a second request under a key already in use gets the first request's texture,
 * whatever its `name` and size say. Put everything that changes the pixels (the source's identity and
 * version, the resize) into the key.
 *
 * The Kotlin counterpart of iOS's `WGPUSharedTextureRequest`
 * (`iOS/Sources/LynxWebGPUCore/WGPUSharedTexture.swift`). How far "per device" reaches differs by
 * platform — see `WGPUBackendEngine.importSharedTexture`.
 */
class WGPUSharedTextureRequest {
    /** The cache key — see the type's documentation for the contract. */
    val key: String

    /**
     * The image, resolved through the runtime's `WGPUAssetProvider` like `loadAsset` (a registered
     * name, a file path or `file://` URL, or an asset path). JS sends it as `url`.
     */
    val name: String

    /**
     * The requested size. Both given: exactly that size. One given: the other follows the source's
     * aspect ratio, rounded up. Neither: the source's size. See [targetSize].
     */
    val resizeWidth: Long?
    val resizeHeight: Long?

    /** The texture's label, for GPU captures — the first request's label wins. */
    val label: String?

    constructor(
        key: String, name: String, resizeWidth: Long? = null, resizeHeight: Long? = null, label: String? = null,
    ) {
        this.key = key
        this.name = name
        this.resizeWidth = resizeWidth
        this.resizeHeight = resizeHeight
        this.label = label
    }

    /** Reads the JS payload's `{key, url, resizeWidth?, resizeHeight?, label?}`. */
    constructor(reader: WGPUValueReader) {
        key = reader.requiredString("key")
        if (key.isEmpty()) {
            throw WGPUError.validation("importSharedTexture needs a non-empty key", reader.fieldPath("key"))
        }
        name = reader.requiredString("url")
        if (name.isEmpty()) {
            throw WGPUError.validation("importSharedTexture needs a non-empty url", reader.fieldPath("url"))
        }
        resizeWidth = reader.optionalInt("resizeWidth")
        resizeHeight = reader.optionalInt("resizeHeight")
        for ((field, value) in listOf("resizeWidth" to resizeWidth, "resizeHeight" to resizeHeight)) {
            if (value != null && value < 1) {
                throw WGPUError.validation(
                    "importSharedTexture $field must be at least 1 (got $value)", reader.fieldPath(field)
                )
            }
        }
        label = reader.optionalString("label")
    }

    /**
     * Whether `other` asks for the same pixels — the same source at the same requested size. Two
     * requests under one key that differ here break the key contract (the engine logs a warning).
     */
    fun describesSamePixels(other: WGPUSharedTextureRequest): Boolean =
        name == other.name && resizeWidth == other.resizeWidth && resizeHeight == other.resizeHeight

    /**
     * The pixel size to produce from a source of `sourceWidth`×`sourceHeight`.
     *
     * Both sizes given: that size, aspect ratio or not (keeping the ratio is the caller's call). One
     * given: the other is derived from the source's aspect ratio and **rounded up** — the HTML
     * `createImageBitmap` rule ("cropped to the source rectangle with formatting"), so a browser
     * running the same request gets the same size. Neither: the source's size.
     *
     * The caller bounds a requested axis by its texture limit **before** calling, which keeps a
     * derived axis (at most the source's side × that limit) inside `Long`, and checks the result
     * against the same limit after — `WGPUBackendEngine.importSharedTexture` does both.
     */
    fun targetSize(sourceWidth: Long, sourceHeight: Long): WGPUExtent3D {
        val width = resizeWidth
        val height = resizeHeight
        return when {
            width != null && height != null -> WGPUExtent3D(width, height)
            width != null -> {
                val derived = ceil(sourceHeight.toDouble() * width.toDouble() / maxOf(sourceWidth, 1).toDouble())
                WGPUExtent3D(width, maxOf(derived.toLong(), 1))
            }
            height != null -> {
                val derived = ceil(sourceWidth.toDouble() * height.toDouble() / maxOf(sourceHeight, 1).toDouble())
                WGPUExtent3D(maxOf(derived.toLong(), 1), height)
            }
            else -> WGPUExtent3D(sourceWidth, sourceHeight)
        }
    }

    override fun equals(other: Any?): Boolean =
        other is WGPUSharedTextureRequest && key == other.key && name == other.name &&
            resizeWidth == other.resizeWidth && resizeHeight == other.resizeHeight && label == other.label

    override fun hashCode(): Int {
        var result = key.hashCode()
        result = 31 * result + name.hashCode()
        result = 31 * result + (resizeWidth?.hashCode() ?: 0)
        result = 31 * result + (resizeHeight?.hashCode() ?: 0)
        result = 31 * result + (label?.hashCode() ?: 0)
        return result
    }

    override fun toString(): String =
        "WGPUSharedTextureRequest(key=$key, name=$name, resizeWidth=$resizeWidth, resizeHeight=$resizeHeight, label=$label)"
}

/**
 * Hands the bridge's `importSharedTexture` request to the runtime and guarantees **exactly one**
 * callback for a payload that cannot be read — a JS promise left unsettled stops the page without an
 * error. (From there on the one callback is the runtime's to make.)
 *
 * It lives here, free of Lynx, for the same reason as `WGPUAssetLoading`: the bridge needs Lynx and
 * a device to run, so the payload parsing is verified on the host JVM.
 */
object WGPUSharedTextureImport {
    /**
     * @param params `{"id": Int, "key": String, "url": String, "resizeWidth"?: Int,
     *   "resizeHeight"?: Int, "label"?: String}` — exactly what the shim sent.
     * @param callback `{"ok": true, "width": Int, "height": Int, "format": String}` or
     *   `{"ok": false, "errors": [...]}`.
     */
    fun start(
        params: Map<String, Any?>,
        runtime: WebGPURuntime,
        provider: WGPUAssetProvider?,
        callback: (Map<String, Any?>) -> Unit,
    ) {
        val reader = WGPUValueReader(params)
        val handle: Long
        val request: WGPUSharedTextureRequest
        try {
            handle = reader.requiredInt("id")
            request = WGPUSharedTextureRequest(reader)
        } catch (error: WGPUError) {
            callback(WGPUAssetLoading.failure(error))
            return
        } catch (error: Exception) {
            callback(WGPUAssetLoading.failure(WGPUError.validation("$error")))
            return
        }
        runtime.importSharedTexture(handle, request, provider, callback)
    }
}
