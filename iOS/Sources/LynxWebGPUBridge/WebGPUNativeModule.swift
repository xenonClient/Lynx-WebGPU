#if canImport(Lynx)
import Foundation
import Lynx
import LynxWebGPUCore

/// JS's `NativeModules.WebGPU` — the entrance to the WebGPU command stream.
///
/// **Threading** — Lynx calls module methods on a JS background thread. A batch is **not run
/// there**: `executeAsync` hands it to the host's GPU queue and returns, so the JS thread never
/// waits for decoding, encoding or the GPU (`LynxWebGPUHost.gpuQueue`). Metal encoding does not
/// require the main thread either — hopping there would only contend with UI work and delay frames.
///
/// Whatever else touches the runtime and **depends on the batches recorded before it** goes through
/// the same queue, so it lands in order: `readBuffer`, `shaderCompilationInfo`, `reset`.
@objcMembers
public final class WebGPUNativeModule: NSObject, LynxModule {
    public static var name: String { "WebGPU" }

    public static var methodLookup: [String: String] {
        [
            "executeAsync": NSStringFromSelector(#selector(executeAsync(_:))),
            "adapterInfo": NSStringFromSelector(#selector(adapterInfo)),
            "shaderCompilationInfo": NSStringFromSelector(#selector(shaderCompilationInfo(_:))),
            "canvasInfo": NSStringFromSelector(#selector(canvasInfo(_:))),
            "readBuffer": NSStringFromSelector(#selector(readBuffer(_:callback:))),
            "loadAsset": NSStringFromSelector(#selector(loadAsset(_:callback:))),
            "decodeImage": NSStringFromSelector(#selector(decodeImage(_:callback:))),
            "importSharedTexture": NSStringFromSelector(#selector(importSharedTexture(_:callback:))),
            "startFrameLoop": NSStringFromSelector(#selector(startFrameLoop(_:))),
            "stopFrameLoop": NSStringFromSelector(#selector(stopFrameLoop)),
            "frameHandled": NSStringFromSelector(#selector(frameHandled)),
            "reset": NSStringFromSelector(#selector(reset)),
        ]
    }

    /// The host injected through `LynxConfig.register(_:param:)`.
    private weak var host: LynxWebGPUHost?

    public init(param: Any) {
        host = param as? LynxWebGPUHost
        super.init()
    }

    public override init() {
        super.init()
    }

    // MARK: - Command execution

    /// Queues batches of the command stream and **returns at once, with nothing**.
    ///
    /// One call carries every batch of a frame tick; they run in array order, each on its own. What a
    /// batch has to report comes back in the `webgpu:batchresult` global event
    /// (`LynxWebGPUHost.reportBatch`) — one event per batch, only when there is something to report.
    /// It returns nothing rather than a status: a returned dictionary is converted to a JS value on
    /// the JS thread, the cost this method exists to take off it.
    ///
    /// - Parameter payload: `{"batches": [{"commands": [{op: …}, …], "present": Bool, "batch": Int,
    ///   "recorder": Int, "reply": Bool}, …]}` — `batch` and `recorder` come back as the event's tags,
    ///   `reply` asks for the event even when the batch has nothing to report.
    public func executeAsync(_ payload: [String: Any]) {
        guard let host else {
            // No host means no view to send a result to either — the log is the only channel left.
            WGPULog.bridge.error(
                "NativeModules.WebGPU.executeAsync: the WebGPU host is not connected — check LynxWebGPU.register(in:host:) and host.attach(to:)"
            )
            return
        }
        host.executeQueued(payload)
    }

    /// The device info and limits `navigator.gpu.requestAdapter()` uses.
    public func adapterInfo() -> [String: Any] {
        guard let host else { return Self.unavailable }
        return host.runtime.adapterInfo()
    }

    /// `GPUShaderModule.getCompilationInfo()` — that module's compilation diagnostics.
    public func shaderCompilationInfo(_ params: [String: Any]) -> [String: Any] {
        guard let host else { return Self.unavailable }
        guard let handle = params["module"] as? Int else {
            return ["ok": false, "errors": [WGPUError.validation("a module handle is required").payload]]
        }
        // After the batches already queued — the module this asks about may still be in one of them.
        return host.afterQueued { host.runtime.shaderCompilationInfo(handle: handle) }
    }

    /// The canvas's current pixel size. Used to compute viewport and projection matrices.
    public func canvasInfo(_ params: [String: Any]) -> [String: Any] {
        guard let host else { return Self.unavailable }
        guard let identifier = params["canvas"] as? String else {
            return ["ok": false, "errors": [WGPUError.validation("a canvas name is required").payload]]
        }
        // Not in queue order: the size is the surface's, which no batch changes — and the host has
        // already applied a resize before it tells the shim to ask (`webgpu:canvaschange`).
        return host.runtime.canvasInfo(identifier: identifier)
    }

    /// Reads buffer contents (corresponding to `GPUBuffer.mapAsync`). It waits on GPU completion, hence the callback form.
    public func readBuffer(_ params: [String: Any], callback: @escaping LynxCallbackBlock) {
        guard let host else {
            callback(Self.unavailable)
            return
        }
        guard let handle = (params["buffer"] as? NSNumber)?.intValue else {
            callback(["ok": false, "errors": [WGPUError.validation("a buffer handle is required").payload]])
            return
        }
        let offset = (params["offset"] as? NSNumber)?.intValue ?? 0
        let size = (params["size"] as? NSNumber)?.intValue
        let runtime = host.runtime
        // In queue order: the shim flushes what it has recorded and then asks to read, and the read
        // must see the buffer as those batches leave it.
        host.enqueue {
            runtime.readBuffer(handle: handle, offset: offset, size: size, completion: callback)
        }
    }

    // MARK: - Assets

    /// Reads an asset as an `ArrayBuffer`. A minimal stand-in for what the browser's `fetch()` did.
    ///
    /// Name resolution is left entirely to `host.assetProvider` — the default provider accepts
    /// registered in-memory data, file paths and bundle-relative names, and an app can swap the
    /// provider to decide the rules and the access scope (see `WGPUAssetProvider`).
    ///
    /// - Parameter params: `{"name": String}`
    /// - Returns: through the callback, `{"ok": true, "data": ArrayBuffer, "byteLength": Int}`.
    public func loadAsset(_ params: [String: Any], callback: @escaping LynxCallbackBlock) {
        guard let host else {
            callback(Self.unavailable)
            return
        }
        WGPUAssetLoading.load(params, provider: host.assetProvider, callback: callback)
    }

    /// Decodes an encoded image and registers it as the object standing in for `ImageBitmap` (JS `createImageBitmap`).
    ///
    /// This is what the browser's `createImageBitmap()` did. Lynx has neither `<img>` nor
    /// `ImageBitmap`, so ImageIO stands in — far faster than unpacking PNG/JPEG/HEIC by hand in JS,
    /// and the pixels stay native, **never crossing the bridge at all.**
    ///
    /// - Parameter params: `{"id": Int, "data"?: ArrayBuffer, "name"?: String,
    ///   "flipY"?: Bool, "premultiplyAlpha"?: Bool, "resizeWidth"?: Int, "resizeHeight"?: Int}`
    /// - Returns: through the callback, `{"ok": true, "width": Int, "height": Int}`.
    public func decodeImage(_ params: [String: Any], callback: @escaping LynxCallbackBlock) {
        guard let host else {
            callback(Self.unavailable)
            return
        }
        guard let handle = (params["id"] as? NSNumber)?.intValue else {
            callback(["ok": false, "errors": [WGPUError.validation("createImageBitmap requires an id").payload]])
            return
        }
        var resize: (width: Int, height: Int)?
        if let width = (params["resizeWidth"] as? NSNumber)?.intValue,
           let height = (params["resizeHeight"] as? NSNumber)?.intValue {
            resize = (width, height)
        }
        host.runtime.decodeImage(
            handle: handle,
            data: WGPUValueReader(params).data("data"),
            name: params["name"] as? String,
            options: WGPUImageDecodeOptions(
                flipY: (params["flipY"] as? NSNumber)?.boolValue ?? false,
                premultiplyAlpha: (params["premultiplyAlpha"] as? NSNumber)?.boolValue ?? false,
                resize: resize
            ),
            provider: host.assetProvider,
            completion: callback
        )
    }

    /// `importSharedTexture()` — a process-wide shared texture, registered read-only under the JS handle.
    ///
    /// The image is decoded and uploaded once per (device, key) and handed to every view on that device
    /// that asks for the key (`WebGPURuntime.importSharedTexture`). The url resolves through the same
    /// `assetProvider` as `loadAsset`, on every call. Parsing lives in Core (`WGPUSharedTextureImport`)
    /// so macOS tests cover it.
    ///
    /// - Parameter params: `{"id": Int, "key": String, "url": String, "resizeWidth"?: Int,
    ///   "resizeHeight"?: Int, "label"?: String}`
    /// - Returns: through the callback, `{"ok": true, "width": Int, "height": Int, "format": String}`.
    public func importSharedTexture(_ params: [String: Any], callback: @escaping LynxCallbackBlock) {
        guard let host else {
            callback(Self.unavailable)
            return
        }
        WGPUSharedTextureImport.start(params, runtime: host.runtime, provider: host.assetProvider, callback: callback)
    }

    // MARK: - Frame loop

    /// Starts sending the `webgpu:frame` global event in step with the display refresh.
    public func startFrameLoop(_ params: [String: Any]) -> [String: Any] {
        guard let host else { return Self.unavailable }
        host.startFrameLoop(preferredFramesPerSecond: (params["fps"] as? NSNumber)?.intValue ?? 60)
        return ["ok": true]
    }

    public func stopFrameLoop() -> [String: Any] {
        guard let host else { return Self.unavailable }
        host.stopFrameLoop()
        return ["ok": true]
    }

    /// The end of one frame callback on the JS side (rAF-style backpressure) — the ticker may
    /// send the next `webgpu:frame` only after this ack. The shim calls it automatically at the
    /// end of every tick, so a bundle never calls it by hand.
    public func frameHandled() -> [String: Any] {
        guard let host else { return Self.unavailable }
        host.frameTickHandled()
        return ["ok": true]
    }

    /// Discards every GPU object (page exit, hot reload).
    public func reset() -> [String: Any] {
        guard let host else { return Self.unavailable }
        // After the batches already queued, so none of them runs against the emptied runtime.
        host.afterQueued { host.runtime.reset() }
        return ["ok": true]
    }

    private static let unavailable: [String: Any] = [
        "ok": false,
        "errors": [WGPUError.backend(
            "the WebGPU host is not connected — check LynxWebGPU.register(in:host:) and host.attach(to:)"
        ).payload],
    ]
}
#endif
