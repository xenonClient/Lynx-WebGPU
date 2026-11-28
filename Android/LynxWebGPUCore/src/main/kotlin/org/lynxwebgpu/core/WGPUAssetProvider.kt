package org.lynxwebgpu.core

/**
 * Success or a `WGPUError` — the result type of the asynchronous seams (asset loads, buffer reads).
 *
 * `kotlin.Result` would carry any `Throwable`; the callers here turn a failure straight into the
 * wire's error payload, so the failure is typed.
 */
sealed class WGPUResult<out T> {
    class Success<T>(val value: T) : WGPUResult<T>()

    class Failure(val error: WGPUError) : WGPUResult<Nothing>()
}

/**
 * Where an asset requested by JS's `loadAsset(name)` is turned into bytes.
 *
 * Just as Lynx hands bundle loading to the host through a template provider, asset resolution is
 * swappable too — put another implementation in the host's `assetProvider` and the app decides the
 * name-resolution rules and the access scope (a narrower directory, a handle-based registry, and so
 * on).
 *
 * The Android library's default (`WGPUAndroidAssetProvider`) **allows any path**. An app that cannot
 * trust its bundle (one downloaded from a server, say) must narrow its allowed roots or swap in its
 * own implementation. Bytes JS has read belong to JS — it can send them anywhere.
 */
interface WGPUAssetProvider {
    /**
     * Turns `name` into bytes.
     *
     * Called on the JS thread — a slow source such as a file must **move to a background thread
     * itself**. The completion callback may come from any thread (Lynx returns it to JS).
     */
    fun loadAsset(name: String, completion: (WGPUResult<ByteArray>) -> Unit)
}

/**
 * Delegates the bridge's `loadAsset` request to the provider and shapes the result as a JS payload.
 *
 * It lives here, free of any Lynx or Android dependency, so the contract "swapping the provider
 * changes the scope" is verifiable on the host JVM.
 */
object WGPUAssetLoading {
    /**
     * @param params `{"name": String}` — exactly what JS's `loadAsset(name)` sent.
     * @param callback `{"ok": true, "data": ByteArray, "byteLength": Int}` or
     *   `{"ok": false, "errors": [...]}`. Lynx converts the `ByteArray` into an `ArrayBuffer`.
     */
    fun load(params: Map<String, Any?>, provider: WGPUAssetProvider, callback: (Map<String, Any?>) -> Unit) {
        val name = params["name"] as? String
        if (name == null) {
            callback(failure(WGPUError.validation("asset name is required")))
            return
        }
        provider.loadAsset(name) { result ->
            when (result) {
                // Same convention as `readBuffer` — the bytes go straight through and Lynx turns them
                // into an `ArrayBuffer`.
                is WGPUResult.Success -> callback(
                    mapOf("ok" to true, "data" to result.value, "byteLength" to result.value.size.toLong())
                )
                is WGPUResult.Failure -> callback(failure(result.error))
            }
        }
    }

    /** `{"ok": false, "errors": [error]}` — the failure shape every NativeModule callback shares. */
    fun failure(error: WGPUError): Map<String, Any?> = mapOf("ok" to false, "errors" to listOf(error.payload))
}
