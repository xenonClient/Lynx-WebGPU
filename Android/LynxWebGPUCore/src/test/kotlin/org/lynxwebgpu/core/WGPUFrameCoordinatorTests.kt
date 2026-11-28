package org.lynxwebgpu.core

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Frame boundary policy — verified **with no GPU**.
 *
 * Why this policy moved outside the backend shows here: the rule avoiding drawable pool exhaustion
 * is the same for every backend, and all of it can be checked without a GPU device.
 *
 * The Kotlin counterpart of iOS's `WGPUFrameCoordinatorTests`.
 */
class WGPUFrameCoordinatorTests {

    // --- In-flight accounting ----------------------------------------------------------------

    @Test
    fun test_reachingTheLimitBlocksUntilACompletionReturns() {
        val coordinator = WGPUFrameCoordinator()
        coordinator.track(canvas = "main")
        assertTrue(coordinator.isReadyForNextFrame)

        coordinator.noteCommitted(canvas = "main")
        coordinator.noteCommitted(canvas = "main")
        assertTrue("up to 2 frames are accepted", coordinator.isReadyForNextFrame)

        coordinator.noteCommitted(canvas = "main")
        assertFalse(
            "falling behind by the drawable pool size (3) drops the tick",
            coordinator.isReadyForNextFrame,
        )

        coordinator.noteCompleted(canvas = "main")
        assertTrue(coordinator.isReadyForNextFrame)
    }

    @Test
    fun test_moreCompletionsThanCommitsNeverGoesNegative() {
        val coordinator = WGPUFrameCoordinator()
        coordinator.track(canvas = "main")
        coordinator.noteCompleted(canvas = "main")
        coordinator.noteCompleted(canvas = "main")
        assertEquals(0, coordinator.framesInFlight(canvas = "main"))
    }

    /** An untracked canvas (an offscreen surface) cannot fall behind — it is not counted either. */
    @Test
    fun test_anUntrackedCanvasIsAlwaysReady() {
        val coordinator = WGPUFrameCoordinator()
        repeat(10) { coordinator.noteCommitted(canvas = "offscreen") }
        assertTrue(coordinator.isReady(canvas = "offscreen"))
        assertTrue(coordinator.isReadyForNextFrame)
        assertEquals(0, coordinator.framesInFlight(canvas = "offscreen"))
        assertEquals(emptyList<String>(), coordinator.trackedCanvases)
    }

    @Test
    fun test_oneSaturatedCanvasMakesEverythingNotReady() {
        val coordinator = WGPUFrameCoordinator()
        coordinator.track(canvas = "a")
        coordinator.track(canvas = "b")
        repeat(WGPUFrameCoordinator.defaultMaxFramesInFlight) {
            coordinator.noteCommitted(canvas = "b")
        }
        assertTrue(coordinator.isReady(canvas = "a"))
        assertFalse(coordinator.isReady(canvas = "b"))
        assertFalse(
            "there is one frame event per page, so it cannot be split",
            coordinator.isReadyForNextFrame,
        )
    }

    /**
     * **Leaving a dead canvas's counter behind blocks ticks forever.**
     * The kind of bug where the screen quietly stops and the cause disappears.
     */
    @Test
    fun test_aForgottenCanvasNoLongerBlocksTicks() {
        val coordinator = WGPUFrameCoordinator()
        coordinator.track(canvas = "gone")
        repeat(WGPUFrameCoordinator.defaultMaxFramesInFlight) {
            coordinator.noteCommitted(canvas = "gone")
        }
        assertFalse(coordinator.isReadyForNextFrame)

        coordinator.forget(canvas = "gone")
        assertTrue(coordinator.isReadyForNextFrame)
        assertEquals(emptyList<String>(), coordinator.trackedCanvases)
    }

    @Test
    fun test_theLimitCanBeChanged() {
        val coordinator = WGPUFrameCoordinator(maxFramesInFlight = 1)
        coordinator.track(canvas = "main")
        coordinator.noteCommitted(canvas = "main")
        assertFalse(coordinator.isReadyForNextFrame)
    }

    /** Zero or negative would make a coordinator **no frame can ever pass** — it is raised to 1. */
    @Test
    fun test_aLimitAtOrBelowZeroIsRaisedToOne() {
        assertEquals(1, WGPUFrameCoordinator(maxFramesInFlight = 0).maxFramesInFlight)
        assertEquals(1, WGPUFrameCoordinator(maxFramesInFlight = -3).maxFramesInFlight)
    }

    @Test
    fun test_concurrentNotificationsKeepTheCounterConsistent() {
        val coordinator = WGPUFrameCoordinator(maxFramesInFlight = 1_000_000)
        coordinator.track(canvas = "main")
        concurrentPerform(iterations = 500) {
            coordinator.noteCommitted(canvas = "main")
        }
        assertEquals(500, coordinator.framesInFlight(canvas = "main"))
        concurrentPerform(iterations = 500) {
            coordinator.noteCompleted(canvas = "main")
        }
        assertEquals(0, coordinator.framesInFlight(canvas = "main"))
    }

    // --- Frame boundary ----------------------------------------------------------------------

    @Test
    fun test_presentFalseIsAMidFrameSubmit() {
        val boundary = WGPUFrameBoundary(requestedPresent = false, commandCount = 5)
        assertFalse("it does not put the drawable out", boundary.presents)
        assertFalse(boundary.closesFrame)
    }

    /** A batch that only presents with no commands = the tick's close. It must put the drawable out even with no command buffer. */
    @Test
    fun test_aPresentBatchWithNoCommandsClosesTheTick() {
        val boundary = WGPUFrameBoundary(requestedPresent = true, commandCount = 0)
        assertTrue(boundary.presents)
        assertTrue(boundary.closesFrame)
    }

    /**
     * **Narrowing the condition to "no commands" matters** — presenting a batch that has commands but
     * produced no command buffer (one that only acquired a drawable) ships a frame that was never drawn.
     */
    @Test
    fun test_aPresentBatchWithCommandsIsNotAClosingBatch() {
        val boundary = WGPUFrameBoundary(requestedPresent = true, commandCount = 1)
        assertTrue(boundary.presents)
        assertFalse(boundary.closesFrame)
    }

    @Test
    fun test_withPresentFalseNoCommandsStillDoesNotClose() {
        assertFalse(WGPUFrameBoundary(requestedPresent = false, commandCount = 0).closesFrame)
    }
}

/**
 * Runs `work` once per index across a thread pool and waits for all of them — the stand-in for
 * `DispatchQueue.concurrentPerform`. Every task is held at a gate until all are queued, so they
 * actually contend instead of running one after another.
 */
private fun concurrentPerform(iterations: Int, work: (Int) -> Unit) {
    val pool = Executors.newFixedThreadPool(8)
    val gate = CountDownLatch(1)
    try {
        val tasks = (0 until iterations).map { index ->
            pool.submit(Runnable {
                gate.await()
                work(index)
            })
        }
        gate.countDown()
        // `get` rethrows whatever a task threw, so a failure inside `work` fails the test.
        tasks.forEach { it.get(30, TimeUnit.SECONDS) }
    } finally {
        pool.shutdownNow()
    }
}
