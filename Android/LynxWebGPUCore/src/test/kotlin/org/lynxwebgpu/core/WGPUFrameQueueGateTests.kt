package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * How far JS may record ahead of the GPU thread — verified with no thread at all.
 *
 * The contract under test: JS is acknowledged at once while it is no more than `framesAhead`
 * frames ahead, is held back beyond that, and a held acknowledgement goes out exactly once, when
 * the GPU thread has caught up.
 *
 * The Kotlin counterpart of iOS's `WGPUFrameQueueGateTests`.
 */
class WGPUFrameQueueGateTests {

    @Test
    fun test_aFrameIsAcknowledgedAtOnceWhileTheQueueIsShort() {
        val gate = WGPUFrameQueueGate()
        assertTrue("one frame waiting is within the allowance", gate.frameRecorded())
        assertFalse("nothing was held, so nothing is due", gate.frameExecuted())
        assertTrue(gate.frameRecorded())
        assertEquals(1, gate.queuedFrameCount)
    }

    @Test
    fun test_theSecondQueuedFrameHoldsItsAcknowledgementUntilTheFirstHasExecuted() {
        val gate = WGPUFrameQueueGate()
        assertTrue(gate.frameRecorded())                    // frame 1 — JS goes on to frame 2
        assertFalse("frame 1 has not executed — JS may not start frame 3", gate.frameRecorded())
        assertEquals(2, gate.queuedFrameCount)
        assertTrue("frame 1 finished — the held acknowledgement is due", gate.frameExecuted())
        assertFalse("it goes out once", gate.frameExecuted())
        assertEquals(0, gate.queuedFrameCount)
    }

    @Test
    fun test_aGpuThreadThatKeepsUpNeverHoldsJsBack() {
        val gate = WGPUFrameQueueGate()
        for (frame in 0 until 10) {
            assertTrue("frame $frame", gate.frameRecorded())
            assertFalse(gate.frameExecuted())
        }
    }

    @Test
    fun test_withNoAllowanceEveryFrameWaitsForItsOwnExecution() {
        val gate = WGPUFrameQueueGate(framesAhead = 0)
        assertFalse(gate.frameRecorded())
        assertTrue(gate.frameExecuted())
        assertFalse(gate.frameRecorded())
        assertTrue(gate.frameExecuted())
    }

    @Test
    fun test_aLargerAllowanceLetsThatManyFramesWait() {
        val gate = WGPUFrameQueueGate(framesAhead = 2)
        assertTrue(gate.frameRecorded())
        assertTrue(gate.frameRecorded())
        assertFalse(gate.frameRecorded())
        assertTrue(gate.frameExecuted())
    }

    @Test
    fun test_resetDropsTheHoldButKeepsCountingTheFramesStillQueued() {
        val gate = WGPUFrameQueueGate()
        assertTrue(gate.frameRecorded())
        assertFalse(gate.frameRecorded())
        gate.reset()                                         // the frame loop restarted
        assertEquals("the two frames are still in the queue", 2, gate.queuedFrameCount)
        assertFalse("the tick the hold was for is gone — nothing to acknowledge", gate.frameExecuted())
        assertFalse(gate.frameExecuted())
        assertEquals(0, gate.queuedFrameCount)
        assertTrue("and the new loop starts clean", gate.frameRecorded())
    }

    @Test
    fun test_anExecutionWithNothingQueuedDoesNotGoNegative() {
        val gate = WGPUFrameQueueGate()
        assertFalse(gate.frameExecuted())
        assertEquals(0, gate.queuedFrameCount)
        assertTrue(gate.frameRecorded())
    }
}
