import XCTest
import CoreGraphics
import LynxWebGPUCore

/// When a canvas resize is applied — verified with no view, no display link and no JS thread.
///
/// The contract under test: while a frame loop is running a resize waits for a frame boundary, so no
/// frame is ever built for one size and drawn into a canvas of another; with no loop it is applied
/// at once; and a report that changes nothing costs nothing.
final class WGPUCanvasResizeGateTests: XCTestCase {
    private let inner = CGSize(width: 2208, height: 1840)
    private let outer = CGSize(width: 1080, height: 2092)

    func test_withNoFrameLoopAResizeIsAppliedAtOnce() {
        let gate = WGPUCanvasResizeGate()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
        XCTAssertEqual(gate.deferredCount, 0)
        XCTAssertTrue(gate.takeDeferred().isEmpty)
    }

    func test_whileAFrameLoopRunsAResizeWaitsForTheFrameBoundary() {
        let gate = WGPUCanvasResizeGate()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
        gate.frameLoopStarted()

        XCTAssertEqual(
            gate.resize(identifier: "main", drawableSize: outer), .deferred,
            "a frame callback may be running — the surface must keep the size JS built that frame for"
        )
        XCTAssertEqual(gate.deferredCount, 1)
        XCTAssertEqual(gate.takeDeferred(), [.init(identifier: "main", drawableSize: outer)])
        XCTAssertTrue(gate.takeDeferred().isEmpty, "a boundary hands each resize back once")
    }

    func test_theSameSizeAgainIsNotAChange() {
        let gate = WGPUCanvasResizeGate()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .unchanged)

        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .unchanged)
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .deferred)
        XCTAssertEqual(
            gate.resize(identifier: "main", drawableSize: outer), .unchanged,
            "already waiting for exactly this size"
        )
        XCTAssertEqual(gate.deferredCount, 1)
    }

    func test_onlyTheLastSizeBeforeTheBoundaryIsApplied() {
        let gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        let middle = CGSize(width: 1500, height: 1900)
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: middle), .deferred)
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .deferred)
        XCTAssertEqual(gate.takeDeferred(), [.init(identifier: "main", drawableSize: outer)])
    }

    func test_goingBackToTheAppliedSizeCancelsTheWait() {
        let gate = WGPUCanvasResizeGate()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .deferred)
        XCTAssertEqual(
            gate.resize(identifier: "main", drawableSize: inner), .unchanged,
            "the surface still has this size — there is nothing to apply and nothing to tell JS"
        )
        XCTAssertTrue(gate.takeDeferred().isEmpty)
    }

    func test_afterABoundaryTheAppliedSizeIsTheDeferredOne() {
        let gate = WGPUCanvasResizeGate()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .deferred)
        _ = gate.takeDeferred()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .unchanged)
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .deferred)
    }

    func test_stoppingTheFrameLoopHandsBackWhatWasHeld() {
        let gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .deferred)

        XCTAssertEqual(
            gate.frameLoopStopped(), [.init(identifier: "main", drawableSize: outer)],
            "no boundary is coming any more — a held resize would otherwise never be applied"
        )
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
    }

    func test_canvasesAreIndependentAndKeepTheirOrder() {
        let gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "b", drawableSize: inner), .deferred)
        XCTAssertEqual(gate.resize(identifier: "a", drawableSize: outer), .deferred)
        XCTAssertEqual(gate.resize(identifier: "b", drawableSize: outer), .deferred)
        XCTAssertEqual(gate.takeDeferred(), [
            .init(identifier: "b", drawableSize: outer),
            .init(identifier: "a", drawableSize: outer),
        ])
    }

    func test_aNewSurfaceBringsItsOwnSizeAndCancelsAHeldResize() {
        let gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .deferred)

        gate.surfaceAttached(identifier: "main", drawableSize: outer)

        XCTAssertTrue(gate.takeDeferred().isEmpty, "the held size was for a surface that is gone")
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .unchanged)
    }

    func test_aForgottenCanvasTakesItsNextSizeWhateverItIs() {
        let gate = WGPUCanvasResizeGate()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .applyNow)
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: outer), .deferred)

        gate.forget(identifier: "main")

        XCTAssertTrue(gate.takeDeferred().isEmpty)
        XCTAssertEqual(
            gate.resize(identifier: "main", drawableSize: inner), .deferred,
            "the size from before is not remembered — a new surface does not have it"
        )
    }

    func test_resetForgetsEveryCanvasButNotTheFrameLoop() {
        let gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .deferred)
        gate.reset()
        XCTAssertEqual(gate.deferredCount, 0)
        XCTAssertEqual(gate.resize(identifier: "main", drawableSize: inner), .deferred)
    }
}
