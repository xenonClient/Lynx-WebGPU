import XCTest
import LynxWebGPUCore

/// How far JS may record ahead of the GPU queue — verified with no thread at all.
///
/// The contract under test: JS is acknowledged at once while it is no more than `framesAhead`
/// frames ahead, is held back beyond that, and a held acknowledgement goes out exactly once, when
/// the GPU queue has caught up.
final class WGPUFrameQueueGateTests: XCTestCase {

    func test_aFrameIsAcknowledgedAtOnceWhileTheQueueIsShort() {
        let gate = WGPUFrameQueueGate()
        XCTAssertTrue(gate.frameRecorded(), "one frame waiting is within the allowance")
        XCTAssertFalse(gate.frameExecuted(), "nothing was held, so nothing is due")
        XCTAssertTrue(gate.frameRecorded())
        XCTAssertEqual(gate.queuedFrameCount, 1)
    }

    func test_theSecondQueuedFrameHoldsItsAcknowledgementUntilTheFirstHasExecuted() {
        let gate = WGPUFrameQueueGate()
        XCTAssertTrue(gate.frameRecorded())                    // frame 1 — JS goes on to frame 2
        XCTAssertFalse(gate.frameRecorded(), "frame 1 has not executed — JS may not start frame 3")
        XCTAssertEqual(gate.queuedFrameCount, 2)
        XCTAssertTrue(gate.frameExecuted(), "frame 1 finished — the held acknowledgement is due")
        XCTAssertFalse(gate.frameExecuted(), "it goes out once")
        XCTAssertEqual(gate.queuedFrameCount, 0)
    }

    func test_aGpuQueueThatKeepsUpNeverHoldsJsBack() {
        let gate = WGPUFrameQueueGate()
        for frame in 0..<10 {
            XCTAssertTrue(gate.frameRecorded(), "frame \(frame)")
            XCTAssertFalse(gate.frameExecuted())
        }
    }

    func test_withNoAllowanceEveryFrameWaitsForItsOwnExecution() {
        let gate = WGPUFrameQueueGate(framesAhead: 0)
        XCTAssertFalse(gate.frameRecorded())
        XCTAssertTrue(gate.frameExecuted())
        XCTAssertFalse(gate.frameRecorded())
        XCTAssertTrue(gate.frameExecuted())
    }

    func test_aLargerAllowanceLetsThatManyFramesWait() {
        let gate = WGPUFrameQueueGate(framesAhead: 2)
        XCTAssertTrue(gate.frameRecorded())
        XCTAssertTrue(gate.frameRecorded())
        XCTAssertFalse(gate.frameRecorded())
        XCTAssertTrue(gate.frameExecuted())
    }

    func test_resetDropsTheHoldButKeepsCountingTheFramesStillQueued() {
        let gate = WGPUFrameQueueGate()
        XCTAssertTrue(gate.frameRecorded())
        XCTAssertFalse(gate.frameRecorded())
        gate.reset()                                           // the frame loop restarted
        XCTAssertEqual(gate.queuedFrameCount, 2, "the two frames are still in the queue")
        XCTAssertFalse(gate.frameExecuted(), "the tick the hold was for is gone — nothing to acknowledge")
        XCTAssertFalse(gate.frameExecuted())
        XCTAssertEqual(gate.queuedFrameCount, 0)
        XCTAssertTrue(gate.frameRecorded(), "and the new loop starts clean")
    }

    func test_anExecutionWithNothingQueuedDoesNotGoNegative() {
        let gate = WGPUFrameQueueGate()
        XCTAssertFalse(gate.frameExecuted())
        XCTAssertEqual(gate.queuedFrameCount, 0)
        XCTAssertTrue(gate.frameRecorded())
    }
}
