#if canImport(Lynx)
import Foundation
import UIKit
import QuartzCore
import Lynx
import LynxWebGPUCore

/// The WebGPU runtime attached to one LynxView.
///
/// It is the shared seam between the native module (`NativeModules.WebGPU`) and the
/// `<webgpu-canvas>` element. Lynx builds custom UI with `[[cls alloc] init]` directly, so
/// constructor injection is impossible — instead the host registers itself on the LynxView (the UI
/// tree's rootView) and the element retrieves it (`LynxUIContext.rootView`, weak on both sides).
///
/// **The app supplies the runtime.** This bridge knows only the `WebGPURuntime` protocol and does not
/// import the Metal engine (`LynxWebGPU`) — the same reason this package does not pull in the Lynx
/// SDK (`docs/LYNX-INTEGRATION.md` §1). So swapping to another backend such as Dawn leaves **both the
/// bridge and the JS bundle untouched.**
///
/// ```swift
/// import LynxWebGPU                                            // only when using the default engine
/// let host = LynxWebGPUHost(runtime: try LynxWebGPUContext())
/// ```
public final class LynxWebGPUHost: NSObject {
    public let runtime: WebGPURuntime
    private weak var lynxView: LynxView?
    private let ticker = WebGPUFrameTicker()
    /// JS-side tick backpressure — the next `webgpu:frame` goes out only after the shim's ack
    /// (`frameHandled`). The GPU gate below cannot see the JS thread falling behind; without this
    /// one, frame events pile up in the JS queue and touch handlers wait behind them for seconds.
    private let tickGate = WGPUFrameTickGate()
    /// When a canvas resize is applied — at once, or at the next frame boundary while a frame loop is
    /// running, so a frame JS is in the middle of building never has the canvas resized under it
    /// (see `WGPUCanvasResizeGate`).
    private let resizeGate = WGPUCanvasResizeGate()
    /// How far JS may record ahead of `gpuQueue` — one frame (see `WGPUFrameQueueGate`). It decides
    /// when the shim's ack reaches `tickGate`, now that "JS finished the frame" and "the frame has
    /// run" are two different moments.
    private let queueGate = WGPUFrameQueueGate()

    /// The queue that executes batches — **the JS thread only hands them over** (`executeAsync`).
    ///
    /// Decoding, validation, encoding and the GPU submission all happen in `runtime.execute`. Run on
    /// the JS thread they held it for the whole of every batch, which is time the page's own JS could
    /// not use (measured on Android: 18 of 53 ms a frame on a multi-pass scene). Here they run beside it.
    ///
    /// **Serial, in arrival order** — that is what keeps the command stream's ordering contract (a
    /// batch = its queue writes + one submit, batches in sequence: `docs/COMMAND-STREAM.md` §3-5)
    /// without the stream knowing anything changed. Everything else that must land after the batches
    /// recorded before it goes through the same queue (`enqueue`, `afterQueued`).
    private let gpuQueue = DispatchQueue(label: "org.lynxwebgpu.gpu", qos: .userInteractive)

    /// The size of each canvas as last reported to JS in a batch result. Touched on `gpuQueue` only.
    private var reportedCanvasSizes: [String: [Int]] = [:]

    /// The global event that tells the shim what it cached about a canvas (its size, its current
    /// texture) is stale. Payload: `{canvas}`.
    private static let canvasChangeEvent = "webgpu:canvaschange"

    /// The global event that carries what a queued batch had to report (`docs/COMMAND-STREAM.md` §2).
    private static let batchResultEvent = "webgpu:batchresult"

    /// How long `detach()` waits for the batches still queued before resetting anyway.
    private static let detachDrainTimeout: DispatchTimeInterval = .milliseconds(500)

    /// Where the name from JS's `loadAsset(name)` is resolved into bytes. Swap it and the app decides
    /// the resolution rules and the access scope (see `WGPUAssetProvider`).
    ///
    /// The default allows any path — **narrow it whenever the bundle (JS) cannot be trusted**:
    /// ```swift
    /// host.assetProvider = WGPUFileAssetProvider(
    ///     allowedRoots: [FileManager.default.temporaryDirectory]
    /// )
    /// ```
    public var assetProvider: WGPUAssetProvider = WGPUFileAssetProvider()

    public init(runtime: WebGPURuntime) {
        self.runtime = runtime
        super.init()
    }

    /// Call once after the LynxView is created. Needed for frame events and `<webgpu-canvas>` wiring.
    public func attach(to lynxView: LynxView) {
        self.lynxView = lynxView
        LynxWebGPUHostRegistry.register(self, for: lynxView)
        // `deltaSeconds` counts from the last tick that went out to JS — the ticker moves its origin only
        // when this returns true, so the ticks skipped below are inside the next delta.
        ticker.onFrame = { [weak self] timestamp, deltaSeconds in
            guard let self else { return false }
            // The pump goes **before** the readiness gate — on a runtime whose completion notices come
            // from the pump (Dawn's processEvents), putting it after the gate means saturation never clears.
            self.runtime.processEvents()
            // When the GPU is behind by the in-flight limit, skip this tick. Sending the event here
            // would have JS build a frame and stall **the entire JS thread** at nextDrawable() —
            // dropping the frame is better. Once a completion returns it resumes from the next tick.
            guard self.runtime.isReadyForNextFrame else { return false }
            // A resize is waiting for this frame boundary, but JS may be a frame ahead of the GPU
            // queue (see `queueGate`): the frame it last recorded can still be executing. Resizing now
            // would change the canvas under that frame — the failure the resize gate exists to
            // prevent — so the boundary waits until everything recorded has run. JS holds no frame
            // event while it waits, so nothing new is recorded; this costs a resize a tick or two.
            if self.resizeGate.deferredCount > 0 && self.queueGate.queuedFrameCount > 0 { return false }
            // When the JS thread is the slow side, skip the tick until the previous frame event
            // is acknowledged (rAF semantics) — at most one frame event waits in the JS queue,
            // and input events interleave between frames instead of queuing behind stale ticks.
            guard self.tickGate.shouldSend(at: timestamp) else { return false }
            // The frame boundary: JS has acknowledged the previous frame and has not started this
            // one (and, when a resize is waiting, the GPU queue has finished it — see above). The resizes layout reported since go in here, and JS hears of them **before** the
            // frame event, so this frame is built for the size the surface now has.
            self.applyResizes(self.resizeGate.takeDeferred())
            self.lynxView?.sendGlobalEvent("webgpu:frame", withParams: [[
                "timestamp": timestamp * 1000,
                "delta": deltaSeconds * 1000,
            ]])
            return true
        }
    }

    /// Call when leaving the page — stops the display link and discards GPU objects.
    public func detach() {
        stopFrameLoop()
        // The batches still queued run first, so the reset does not land in the middle of the page's
        // last frame. Bounded: a GPU queue that is stuck must not hold the main thread. Past the bound
        // the reset goes ahead (the runtime serializes it against the running batch) and what is left
        // in the queue fails on its missing handles, reported to a page that is gone.
        let drained = DispatchSemaphore(value: 0)
        gpuQueue.async { [weak self] in
            self?.reportedCanvasSizes.removeAll()
            drained.signal()
        }
        _ = drained.wait(timeout: .now() + Self.detachDrainTimeout)
        runtime.reset()
        resizeGate.reset()
        lynxView = nil
    }

    // MARK: - Frame loop

    /// Sends the `webgpu:frame` global event in step with the display refresh.
    ///
    /// Driving frames from JS's `setInterval` drifts out of step with refresh and frames bunch up or
    /// get dropped. A CADisplayLink drives them far more evenly (`docs/JS-AUTHORING.md` §4).
    ///
    /// **The normal path is JS** — when a bundle calls `startFrameLoop(handler)`, the shim routes
    /// through `NativeModules.WebGPU.startFrameLoop` to here. `attach(to:)` only wires the tick
    /// callback and **does not start the loop** (so the display link does not spin on a page that
    /// never draws frames — `docs/LYNX-INTEGRATION.md` §3).
    ///
    /// It is left open for the host to call directly to support **driving frames from outside JS**
    /// (native code building the command stream itself, or diagnosing the JS path). Using both paths
    /// does not double the ticks — there is one link, and `start` replaces the existing one.
    public func startFrameLoop(preferredFramesPerSecond: Int = 60) {
        // The debtor of a previous loop's tick may be gone (its listener was removed) — carrying
        // the old debt over would stall the new loop's first tick by a full timeout.
        tickGate.reset()
        queueGate.reset()
        // Also resets the delta's origin (the last tick sent to JS) — the new link's first delta is 0.
        ticker.start(preferredFramesPerSecond: preferredFramesPerSecond)
        // On the main thread, like the ticker's own start — in order with the layout callbacks there.
        onMain { [weak self] in self?.resizeGate.frameLoopStarted() }
    }

    /// Stops the frame loop. `detach()` already calls it, so leaving a page needs no separate call.
    /// The delta's origin is reset with it.
    public func stopFrameLoop() {
        ticker.stop()
        tickGate.reset()
        queueGate.reset()
        // No frame boundary is coming any more — a resize held for one is applied now.
        onMain { [weak self] in
            guard let self else { return }
            self.applyResizes(self.resizeGate.frameLoopStopped())
        }
    }

    /// The shim's ack at the end of one frame callback (`NativeModules.WebGPU.frameHandled`) —
    /// presents included, idle ticks included.
    ///
    /// JS has finished **recording** the frame; its batches may still be waiting on `gpuQueue`. The
    /// tick gate is cleared now if JS is within its allowance (`queueGate` — one frame ahead), and
    /// otherwise when the GPU queue has caught up: the task queued here runs after the frame's last
    /// batch, which is what "this frame has executed" means.
    public func frameTickHandled() {
        let queueGate = self.queueGate
        let tickGate = self.tickGate
        if queueGate.frameRecorded() { tickGate.acknowledge() }
        gpuQueue.async {
            if queueGate.frameExecuted() { tickGate.acknowledge() }
        }
    }

    // MARK: - The batch queue

    /// Runs `task` on `gpuQueue`, after everything queued before it. Returns at once.
    func enqueue(_ task: @escaping () -> Void) {
        gpuQueue.async(execute: task)
    }

    /// Runs `task` on `gpuQueue` after everything queued before it **and waits for its result** — for
    /// a synchronous query whose answer depends on what JS has already recorded (a shader module's
    /// diagnostics). The caller is held for as long as the queue takes to drain, so this is not for
    /// anything a frame does routinely.
    ///
    /// Call it from the JS thread only — never from the main thread (a stuck queue would freeze the
    /// UI) and never from `gpuQueue` itself (it would wait on itself).
    func afterQueued<T>(_ task: () -> T) -> T {
        gpuQueue.sync(execute: task)
    }

    /// Queues the batches of one bridge call (`NativeModules.WebGPU.executeAsync`) — as **one task**,
    /// run in array order. The shim sends a whole frame tick's batches in one call, so the GPU queue is
    /// woken once a frame rather than once a batch; each batch is still executed and reported on its
    /// own, exactly as if it had crossed alone.
    ///
    /// The request is **detached on the calling (JS) thread** before the hand-over: the dictionary
    /// Lynx passed is a window onto objects it owns and may reuse once this call returns, bytes
    /// included (`WGPUPayload.detach`).
    func executeQueued(_ request: [String: Any]) {
        let owned = WGPUPayload.detach(request)
        guard let batches = owned["batches"] as? [Any] else {
            // No batch means no batch number to answer under — the log is the only channel.
            WGPULog.bridge.error("NativeModules.WebGPU.executeAsync: `batches` (an array of batches) is required")
            return
        }
        let runtime = self.runtime
        gpuQueue.async { [weak self] in
            for entry in batches {
                guard let batch = entry as? [String: Any] else { continue }
                // The batch runs even if the host is gone by now — its `destroy` commands still count.
                let result = runtime.execute(batch)
                self?.reportBatch(payload: batch, result: result)
            }
        }
    }

    /// Sends what a batch has to say back to JS — the `webgpu:batchresult` global event.
    /// **A batch with nothing to say sends nothing**: no error, no popped error scope, no canvas whose
    /// size differs from the last one reported, and no `reply` asked for. That is the steady state of
    /// a frame loop, and it is what keeps the result channel off the bridge.
    ///
    /// Runs on `gpuQueue`.
    private func reportBatch(payload: [String: Any], result: [String: Any]) {
        let errors = result["errors"]
        let scopes = result["errorScopes"]
        var changedCanvases: [String: Any] = [:]
        if let canvases = result["canvases"] as? [String: [String: Any]] {
            for (canvas, size) in canvases {
                let measured = [(size["width"] as? Int) ?? 0, (size["height"] as? Int) ?? 0]
                if reportedCanvasSizes[canvas] != measured {
                    reportedCanvasSizes[canvas] = measured
                    changedCanvases[canvas] = size
                }
            }
        }
        let asked = (payload["reply"] as? Bool) ?? false
        guard asked || errors != nil || scopes != nil || !changedCanvases.isEmpty else { return }

        var report: [String: Any] = [:]
        if let batch = payload["batch"] { report["batch"] = batch }
        if let recorder = payload["recorder"] { report["recorder"] = recorder }
        if let errors { report["errors"] = errors }
        if let scopes { report["errorScopes"] = scopes }
        if !changedCanvases.isEmpty { report["canvases"] = changedCanvases }
        // The live object count rides along whenever a result is sent — never a reason to send one.
        if let objects = result["objects"] { report["objects"] = objects }
        DispatchQueue.main.async { [weak self] in
            self?.lynxView?.sendGlobalEvent(LynxWebGPUHost.batchResultEvent, withParams: [report])
        }
    }

    // MARK: - Canvas registration

    /// `<webgpu-canvas>` hands over **only the layer** — the runtime picks the surface type.
    /// That is what leaves the element code unchanged when the backend is swapped.
    ///
    /// The canvas calls come through the host rather than going straight to the runtime for two
    /// things the runtime cannot do: tell JS (it has no channel to JS outside a batch result), and
    /// choose the moment a resize is applied (only the frame ticker knows where a frame boundary is).
    func attachCanvas(identifier: String, layer: CAMetalLayer) {
        // A new surface — whatever size the old one had says nothing about this one.
        resizeGate.forget(identifier: identifier)
        runtime.attachCanvas(identifier: identifier, layer: layer)
        notifyCanvasChanged(identifier: identifier)
    }

    /// Layout changed the drawable size. Called on the main thread; a size the canvas already has is
    /// dropped here, so calling it on every layout pass costs nothing.
    func resizeCanvas(identifier: String, drawableSize: CGSize) {
        switch resizeGate.resize(identifier: identifier, drawableSize: drawableSize) {
        case .applyNow:
            applyResizes([.init(identifier: identifier, drawableSize: drawableSize)])
        case .deferred, .unchanged:
            break
        }
    }

    /// Can come from any thread (the element's deinit) — it tells JS nothing, the element is gone.
    func detachCanvas(identifier: String) {
        resizeGate.forget(identifier: identifier)
        runtime.detachCanvas(identifier: identifier)
    }

    private func applyResizes(_ resizes: [WGPUCanvasResizeGate.Resize]) {
        for resize in resizes {
            runtime.resizeCanvas(identifier: resize.identifier, drawableSize: resize.drawableSize)
            let width = Int(resize.drawableSize.width), height = Int(resize.drawableSize.height)
            WGPULog.canvas.info(
                "<webgpu-canvas> resized — \(resize.identifier, privacy: .public) \(width)x\(height)"
            )
            notifyCanvasChanged(identifier: resize.identifier)
        }
    }

    /// Sends `webgpu:canvaschange` — the shim drops its cached size and asks again on its next use.
    ///
    /// Always sent **after** the runtime has the change, so the answer the shim reads back is the
    /// new one; and global events reach JS in the order they were sent, so one sent ahead of a frame
    /// event is handled ahead of that frame.
    private func notifyCanvasChanged(identifier: String) {
        lynxView?.sendGlobalEvent(Self.canvasChangeEvent, withParams: [["canvas": identifier]])
    }

    private func onMain(_ block: @escaping () -> Void) {
        if Thread.isMainThread { block() } else { DispatchQueue.main.async(execute: block) }
    }
}

/// rootView → host mapping. The entry disappears with the view.
enum LynxWebGPUHostRegistry {
    private static let table = NSMapTable<UIView, LynxWebGPUHost>.weakToWeakObjects()
    private static let lock = NSLock()

    static func register(_ host: LynxWebGPUHost, for rootView: UIView) {
        lock.lock()
        table.setObject(host, forKey: rootView)
        lock.unlock()
    }

    static func host(for rootView: UIView?) -> LynxWebGPUHost? {
        guard let rootView else { return nil }
        lock.lock()
        defer { lock.unlock() }
        return table.object(forKey: rootView)
    }
}

/// What this package registers with Lynx.
public enum LynxWebGPU {
    /// Registers the native module and the custom element with LynxConfig.
    ///
    /// ```swift
    /// let host = LynxWebGPUHost(runtime: try LynxWebGPUContext())   // the app picks the runtime
    /// let lynxView = LynxView { builder in
    ///     let config = LynxConfig(provider: provider)
    ///     LynxWebGPU.register(in: config, host: host)
    ///     builder.config = config
    /// }
    /// host.attach(to: lynxView)   // needed for global events and canvas wiring
    /// ```
    public static func register(in config: LynxConfig, host: LynxWebGPUHost) {
        config.register(WebGPUNativeModule.self, param: host)
        config.registerUI(WebGPUCanvasUI.self, withName: elementName)
    }

    /// The tag name used from JS.
    public static let elementName = "webgpu-canvas"
    /// The module name used from JS (`NativeModules.WebGPU`).
    public static let moduleName = WebGPUNativeModule.name
}
#endif
