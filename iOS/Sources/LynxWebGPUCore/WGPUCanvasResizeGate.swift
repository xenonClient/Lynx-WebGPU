import Foundation
import CoreGraphics

/// Holds a canvas resize back to a frame boundary while a frame loop is running.
///
/// ## Why it is needed
///
/// A canvas's drawable size is set by native layout (a rotation, a window moved to the other display
/// of a foldable, split screen), on the main thread, at any moment. JS builds a frame on its own
/// thread from the size it last knew: it sizes its depth texture by it, then asks for the canvas
/// texture. If the resize lands **between** those — while a frame callback is running — the canvas
/// texture comes back in the new size beside attachments of the old one, the backend rejects the
/// render pass, and that frame is not drawn. A browser never sees this because there the page itself
/// sets `canvas.width`/`height`; here native does.
///
/// So while a frame loop is running, a resize is **not applied when layout reports it**. It waits
/// for the next frame event to go out — a point where JS has acknowledged the previous frame
/// (`WGPUFrameTickGate`) and has not started the next — and is applied there, right before the
/// bridge tells JS the canvas changed (`webgpu:canvaschange`) and sends the frame event. The frame
/// that follows is built for the size the surface really has.
///
/// With no frame loop there is no boundary to wait for (and nothing mid-frame to tear), so a resize
/// is applied at once.
///
/// This type only decides **when**; the bridge applies the size to the runtime and notifies JS.
/// It also swallows a report of the size a canvas already has, so layout passes that change nothing
/// cost JS nothing.
///
/// ## Threading
///
/// Resizes and frame boundaries come from the main thread; the frame loop is started and stopped
/// from the JS thread, and an element can go away on any thread. Everything is wrapped in the lock.
public final class WGPUCanvasResizeGate {
    /// A size to apply to a canvas.
    public struct Resize: Equatable {
        public let identifier: String
        public let drawableSize: CGSize

        public init(identifier: String, drawableSize: CGSize) {
            self.identifier = identifier
            self.drawableSize = drawableSize
        }
    }

    /// What to do with a size layout just reported.
    public enum Decision: Equatable {
        /// Apply it to the runtime now and tell JS the canvas changed.
        case applyNow
        /// Held — it comes back from `takeDeferred()` at the next frame boundary.
        case deferred
        /// The canvas already has (or is already waiting for) this size — nothing to do.
        case unchanged
    }

    private var isFrameLoopRunning = false
    /// The size each canvas was last given.
    private var applied: [String: CGSize] = [:]
    /// The sizes held back, in the order their canvases first asked.
    private var deferred: [Resize] = []
    private let lock = NSLock()

    public init() {}

    /// A frame loop started — from here resizes wait for a frame boundary.
    public func frameLoopStarted() {
        lock.lock()
        defer { lock.unlock() }
        isFrameLoopRunning = true
    }

    /// The frame loop stopped — no more boundaries are coming, so what was held is handed back to be
    /// applied now.
    public func frameLoopStopped() -> [Resize] {
        lock.lock()
        defer { lock.unlock() }
        isFrameLoopRunning = false
        return drain()
    }

    /// Layout reported a drawable size for a canvas.
    public func resize(identifier: String, drawableSize: CGSize) -> Decision {
        lock.lock()
        defer { lock.unlock() }
        if let index = deferred.firstIndex(where: { $0.identifier == identifier }) {
            if deferred[index].drawableSize == drawableSize { return .unchanged }
            if applied[identifier] == drawableSize {
                // Back to the size the surface still has (A → B → A inside one frame).
                deferred.remove(at: index)
                return .unchanged
            }
            deferred[index] = Resize(identifier: identifier, drawableSize: drawableSize)
            return .deferred
        }
        if applied[identifier] == drawableSize { return .unchanged }
        if isFrameLoopRunning {
            deferred.append(Resize(identifier: identifier, drawableSize: drawableSize))
            return .deferred
        }
        applied[identifier] = drawableSize
        return .applyNow
    }

    /// A frame boundary — the frame event is about to go out. Returns the resizes to apply first.
    public func takeDeferred() -> [Resize] {
        lock.lock()
        defer { lock.unlock() }
        return drain()
    }

    /// A new surface arrived under a canvas **with its own size** (Android: every time the app comes
    /// back). That size is now the canvas's, and a resize still waiting for the old surface is moot.
    public func surfaceAttached(identifier: String, drawableSize: CGSize) {
        lock.lock()
        defer { lock.unlock() }
        deferred.removeAll { $0.identifier == identifier }
        applied[identifier] = drawableSize
    }

    /// The canvas has no surface any more, or is gone — nothing is known about its size, so the next
    /// report is applied whatever it says.
    public func forget(identifier: String) {
        lock.lock()
        defer { lock.unlock() }
        deferred.removeAll { $0.identifier == identifier }
        applied[identifier] = nil
    }

    /// Forgets every canvas (the page is leaving). The frame loop state is left alone.
    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        deferred.removeAll()
        applied.removeAll()
    }

    /// How many resizes are waiting for a frame boundary (diagnostics, tests).
    public var deferredCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return deferred.count
    }

    private func drain() -> [Resize] {
        let resizes = deferred
        deferred.removeAll()
        for resize in resizes { applied[resize.identifier] = resize.drawableSize }
        return resizes
    }
}
