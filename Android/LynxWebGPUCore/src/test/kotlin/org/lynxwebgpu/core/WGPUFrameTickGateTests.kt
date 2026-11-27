package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Tick backpressure policy — verified with no display link and no JS thread.
 *
 * The contract under test: at most one `webgpu:frame` event is ever waiting in the JS queue
 * (rAF semantics), and a lost ack degrades to timeout pacing instead of killing the loop.
 *
 * The Kotlin counterpart of iOS's `WGPUFrameTickGateTests`.
 */
class WGPUFrameTickGateTests {

    @Test
    fun test_theSecondTickWaitsForTheAck() {
        val gate = WGPUFrameTickGate()
        assertTrue(gate.shouldSend(at = 0.0))
        assertFalse("the previous tick has not been acknowledged", gate.shouldSend(at = 0.016))
        assertFalse(gate.shouldSend(at = 0.033))
        gate.acknowledge()
        assertTrue(gate.shouldSend(at = 0.050))
        assertEquals(2L, gate.skippedTickCount)
    }

    @Test
    fun test_ackingEveryTickNeverSkips() {
        val gate = WGPUFrameTickGate()
        for (frame in 0 until 10) {
            assertTrue(gate.shouldSend(at = frame.toDouble() / 60))
            gate.acknowledge()
        }
        assertEquals(0L, gate.skippedTickCount)
        assertEquals(0L, gate.expiredTickCount)
    }

    @Test
    fun test_aLostAckExpiresAtTheTimeoutInsteadOfKillingTheLoop() {
        val gate = WGPUFrameTickGate(timeout = 1.0)
        assertTrue(gate.shouldSend(at = 0.0))
        assertFalse("inside the timeout the debt still holds", gate.shouldSend(at = 0.999))
        assertTrue("at the timeout the pending tick is written off", gate.shouldSend(at = 1.0))
        assertEquals(1L, gate.expiredTickCount)
    }

    /**
     * A stale ack (for a tick the timeout already wrote off) clears the current debt once —
     * that lets one extra event into the queue, bounded at that, and accounting recovers.
     */
    @Test
    fun test_aStaleAckOpensTheGateOnlyOnce() {
        val gate = WGPUFrameTickGate(timeout = 1.0)
        assertTrue(gate.shouldSend(at = 0.0))
        assertTrue("expired — resent", gate.shouldSend(at = 1.5))
        gate.acknowledge()   // the ack the first tick owed, arriving late
        assertTrue(gate.shouldSend(at = 1.6))
        assertFalse("the debt re-arms after one tick", gate.shouldSend(at = 1.7))
    }

    @Test
    fun test_resetForgetsThePendingTick() {
        val gate = WGPUFrameTickGate()
        assertTrue(gate.shouldSend(at = 0.0))
        gate.reset()
        assertTrue("a restarted loop must not wait out the old debt", gate.shouldSend(at = 0.016))
    }

    @Test
    fun test_anAckWithNothingPendingIsANoOp() {
        val gate = WGPUFrameTickGate()
        gate.acknowledge()
        assertTrue(gate.shouldSend(at = 0.0))
        assertFalse("the spurious ack must not pre-open the gate", gate.shouldSend(at = 0.016))
    }
}
