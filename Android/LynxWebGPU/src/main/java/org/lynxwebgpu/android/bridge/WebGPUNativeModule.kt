package org.lynxwebgpu.android.bridge

import android.content.Context
import com.lynx.jsbridge.LynxMethod
import com.lynx.jsbridge.LynxModule
import com.lynx.react.bridge.Callback
import com.lynx.react.bridge.ReadableMap
import com.lynx.react.bridge.WritableMap
import org.lynxwebgpu.android.LynxWebGPUHost
import org.lynxwebgpu.core.WGPUAssetLoading
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUImageDecodeOptions
import org.lynxwebgpu.core.WGPULog
import org.lynxwebgpu.core.WGPUSharedTextureImport
import org.lynxwebgpu.core.WGPUValueReader

/**
 * JS's `NativeModules.WebGPU` — the entrance to the WebGPU command stream.
 *
 * **Its methods must match** `JS/lynx-env.d.ts` and iOS's `WebGPUNativeModule.methodLookup` — the
 * same bundle calls all three by name, and fixing one side only breaks quietly at runtime.
 *
 * **Threading** — Lynx calls module methods on a JS background thread. A batch is **not run there**:
 * `executeAsync` hands it to the host's GPU thread and returns, so the JS thread never waits for
 * decoding, encoding or the GPU (`LynxWebGPUHost.gpuThread`). GPU encoding does not need the main
 * thread either — hopping there would only contend with UI work and delay frames.
 *
 * Whatever else touches the runtime and **depends on the batches recorded before it** goes through the
 * same queue, so it lands in order: `readBuffer`, `shaderCompilationInfo`, `reset`.
 *
 * **Nothing thrown may leave a method.** An exception escaping into Lynx's JNI takes the JS runtime
 * down with it, so each entry point turns a failure into the wire's error payload — the same contract
 * the command stream itself keeps (`docs/COMMAND-STREAM.md` §2-1).
 */
class WebGPUNativeModule(context: Context, param: Any?) : LynxModule(context, param) {
    /** The host handed to `LynxViewBuilder.registerModule` by `LynxWebGPU.register`. */
    private val host: LynxWebGPUHost? = param as? LynxWebGPUHost

    constructor(context: Context) : this(context, null)

    // --- Command execution -------------------------------------------------------------------

    /**
     * Queues batches of the command stream and **returns at once, with nothing**.
     *
     * One call carries every batch of a frame tick; they run in array order, each on its own. What a
     * batch has to report comes back in the `webgpu:batchresult` global event
     * (`LynxWebGPUHost.reportBatch`) — one event per batch, only when there is something to report.
     *
     * **It returns nothing on purpose**, rather than a status. Lynx converts a declared `WritableMap`
     * return value without a null check (returning `null` aborts the process in
     * `JavaOnlyMap.getKeys()`), and a returned map is converted to a JS value on the JS thread — the
     * cost this method exists to take off it.
     *
     * @param payload `{"batches": [{"commands": [{op: …}, …], "present": Boolean, "batch": Int,
     *   "recorder": Int, "reply": Boolean}, …]}` — `batch` and `recorder` come back as the event's
     *   tags, `reply` asks for the event even when the batch has nothing to report.
     */
    @LynxMethod
    fun executeAsync(payload: ReadableMap?) {
        val host = this.host
        if (host == null) {
            // No host means no view to send a result to either — the log is the only channel left.
            WGPULog.bridge.error(
                "NativeModules.WebGPU.executeAsync: the WebGPU host is not connected — check " +
                    "LynxWebGPU.register(builder, host) and host.attach(lynxView)"
            )
            return
        }
        try {
            host.executeQueued(LynxValues.toMap(payload))
        } catch (error: Throwable) {
            WGPULog.bridge.error("NativeModules.WebGPU.executeAsync: $error")
        }
    }

    /** The device info and limits `navigator.gpu.requestAdapter()` uses. */
    @LynxMethod
    fun adapterInfo(): WritableMap = guarded { host -> host.runtime.adapterInfo() }

    /** `GPUShaderModule.getCompilationInfo()` — that module's compilation diagnostics. */
    @LynxMethod
    fun shaderCompilationInfo(params: ReadableMap?): WritableMap = guarded { host ->
        val handle = WGPUValueReader(LynxValues.toMap(params)).optionalInt("module")
            ?: return@guarded WGPUAssetLoading.failure(WGPUError.validation("a module handle is required"))
        // After the batches already queued — the module this asks about may still be in one of them.
        host.afterQueued { host.runtime.shaderCompilationInfo(handle) }
    }

    /** The canvas's current pixel size. Used to compute viewport and projection matrices. */
    @LynxMethod
    fun canvasInfo(params: ReadableMap?): WritableMap = guarded { host ->
        val identifier = LynxValues.toMap(params)["canvas"] as? String
            ?: return@guarded WGPUAssetLoading.failure(WGPUError.validation("a canvas name is required"))
        // Not in queue order: the size is the surface's, which no batch changes — and the host has
        // already applied a resize before it tells the shim to ask (`webgpu:canvaschange`).
        host.runtime.canvasInfo(identifier)
    }

    /** Reads buffer contents (`GPUBuffer.mapAsync`). It waits on GPU completion, hence the callback form. */
    @LynxMethod
    fun readBuffer(params: ReadableMap?, callback: Callback?) = guardedAsync(callback) { host, reply ->
        val reader = WGPUValueReader(LynxValues.toMap(params))
        val handle = reader.optionalInt("buffer")
        if (handle == null) {
            reply(WGPUAssetLoading.failure(WGPUError.validation("a buffer handle is required")))
            return@guardedAsync
        }
        val offset = reader.int("offset", 0)
        val size = reader.optionalInt("size")
        // In queue order: the shim flushes what it has recorded and then asks to read, and the read
        // must see the buffer as those batches leave it.
        host.enqueue {
            try {
                host.runtime.readBuffer(handle, offset, size, reply)
            } catch (error: WGPUError) {
                reply(WGPUAssetLoading.failure(error))
            } catch (error: Throwable) {
                // The reply is what settles JS's `mapAsync()` Promise — it must go out whatever happened.
                WGPULog.bridge.error("NativeModules.WebGPU.readBuffer: $error")
                reply(WGPUAssetLoading.failure(WGPUError.backend("the WebGPU bridge failed: $error")))
            }
        }
    }

    // --- Assets ------------------------------------------------------------------------------

    /**
     * Reads an asset as an `ArrayBuffer`. A minimal stand-in for what the browser's `fetch()` did.
     * Name resolution is left entirely to `host.assetProvider`.
     *
     * @param params `{"name": String}`
     * @return through the callback, `{"ok": true, "data": ArrayBuffer, "byteLength": Int}`.
     */
    @LynxMethod
    fun loadAsset(params: ReadableMap?, callback: Callback?) = guardedAsync(callback) { host, reply ->
        WGPUAssetLoading.load(LynxValues.toMap(params), host.assetProvider, reply)
    }

    /**
     * Decodes an encoded image and registers it as the object standing in for `ImageBitmap` (JS
     * `createImageBitmap`). The pixels stay native, **never crossing the bridge at all.**
     *
     * @param params `{"id": Int, "data"?: ArrayBuffer, "name"?: String, "flipY"?: Boolean,
     *   "premultiplyAlpha"?: Boolean, "resizeWidth"?: Int, "resizeHeight"?: Int}`
     * @return through the callback, `{"ok": true, "width": Int, "height": Int}`.
     */
    @LynxMethod
    fun decodeImage(params: ReadableMap?, callback: Callback?) = guardedAsync(callback) { host, reply ->
        val reader = WGPUValueReader(LynxValues.toMap(params))
        val handle = reader.optionalInt("id")
        if (handle == null) {
            reply(WGPUAssetLoading.failure(WGPUError.validation("createImageBitmap requires an id")))
            return@guardedAsync
        }
        val resizeWidth = reader.optionalInt("resizeWidth")
        val resizeHeight = reader.optionalInt("resizeHeight")
        // A resize applies only when both axes are given, as on iOS.
        val resize = resizeWidth != null && resizeHeight != null
        host.runtime.decodeImage(
            handle = handle,
            data = reader.data("data"),
            name = reader.optionalString("name"),
            options = WGPUImageDecodeOptions(
                flipY = reader.bool("flipY", false),
                premultiplyAlpha = reader.bool("premultiplyAlpha", false),
                resizeWidth = if (resize) resizeWidth else null,
                resizeHeight = if (resize) resizeHeight else null,
            ),
            provider = host.assetProvider,
            completion = reply,
        )
    }

    /**
     * `importSharedTexture()` — a shared texture, decoded and uploaded once for its key and registered
     * read-only under the JS handle. A runtime without shared textures answers `unsupported` through
     * the callback.
     *
     * Not queued behind the batches: nothing recorded so far can name the handle (the shim hands the
     * texture to the bundle only when the callback arrives), and the runtime serializes the
     * registration itself.
     *
     * @param params `{"id": Int, "key": String, "url": String, "resizeWidth"?: Int,
     *   "resizeHeight"?: Int, "label"?: String}` — `url` is resolved by `host.assetProvider`.
     * @return through the callback, `{"ok": true, "width": Int, "height": Int, "format": String}`.
     */
    @LynxMethod
    fun importSharedTexture(params: ReadableMap?, callback: Callback?) = guardedAsync(callback) { host, reply ->
        WGPUSharedTextureImport.start(LynxValues.toMap(params), host.runtime, host.assetProvider, reply)
    }

    // --- Frame loop --------------------------------------------------------------------------

    /** Starts sending the `webgpu:frame` global event in step with the display refresh. */
    @LynxMethod
    fun startFrameLoop(params: ReadableMap?): WritableMap = guarded { host ->
        val fps = WGPUValueReader(LynxValues.toMap(params)).int("fps", 60)
        host.startFrameLoop(fps.coerceIn(0, 1000).toInt())
        OK
    }

    @LynxMethod
    fun stopFrameLoop(): WritableMap = guarded { host ->
        host.stopFrameLoop()
        OK
    }

    /**
     * The end of one frame callback on the JS side (rAF-style backpressure) — the ticker may send
     * the next `webgpu:frame` only after this ack. The shim calls it automatically at the end of every
     * tick, so a bundle never calls it by hand.
     */
    @LynxMethod
    fun frameHandled(): WritableMap = guarded { host ->
        host.frameTickHandled()
        OK
    }

    /** Discards every GPU object (page exit, hot reload). */
    @LynxMethod
    fun reset(): WritableMap = guarded { host ->
        // After the batches already queued, so none of them runs against the emptied runtime.
        host.afterQueued { host.runtime.reset() }
        OK
    }

    // --- Guards ------------------------------------------------------------------------------

    private inline fun guarded(body: (LynxWebGPUHost) -> Map<String, Any?>): WritableMap {
        val result = try {
            val host = this.host
            if (host == null) UNAVAILABLE else body(host)
        } catch (error: WGPUError) {
            WGPUAssetLoading.failure(error)
        } catch (error: Throwable) {
            WGPULog.bridge.error("NativeModules.WebGPU: $error")
            WGPUAssetLoading.failure(WGPUError.backend("the WebGPU bridge failed: $error"))
        }
        return LynxValues.toLynxMap(result)
    }

    private inline fun guardedAsync(
        callback: Callback?,
        body: (LynxWebGPUHost, (Map<String, Any?>) -> Unit) -> Unit,
    ) {
        // The reply may arrive on any thread, and synchronously (`WebGPURuntime`'s contract).
        val reply: (Map<String, Any?>) -> Unit = { result -> callback?.invoke(LynxValues.toLynxMap(result)) }
        try {
            val host = this.host
            if (host == null) reply(UNAVAILABLE) else body(host, reply)
        } catch (error: WGPUError) {
            reply(WGPUAssetLoading.failure(error))
        } catch (error: Throwable) {
            WGPULog.bridge.error("NativeModules.WebGPU: $error")
            reply(WGPUAssetLoading.failure(WGPUError.backend("the WebGPU bridge failed: $error")))
        }
    }

    private companion object {
        val OK: Map<String, Any?> = mapOf("ok" to true)

        val UNAVAILABLE: Map<String, Any?> = WGPUAssetLoading.failure(
            WGPUError.backend(
                "the WebGPU host is not connected — check LynxWebGPU.register(builder, host) and host.attach(lynxView)"
            )
        )
    }
}
