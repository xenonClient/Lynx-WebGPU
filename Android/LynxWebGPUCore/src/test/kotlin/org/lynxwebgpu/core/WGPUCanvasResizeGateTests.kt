package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.lynxwebgpu.core.WGPUCanvasResizeGate.Decision
import org.lynxwebgpu.core.WGPUCanvasResizeGate.Resize

/**
 * When a canvas resize is applied — verified with no view, no Choreographer and no JS thread.
 *
 * The contract under test: while a frame loop is running a resize waits for a frame boundary, so no
 * frame is ever built for one size and drawn into a canvas of another; with no loop it is applied
 * at once; and a report that changes nothing costs nothing.
 *
 * The Kotlin counterpart of iOS's `WGPUCanvasResizeGateTests`.
 */
class WGPUCanvasResizeGateTests {

    @Test
    fun test_withNoFrameLoopAResizeIsAppliedAtOnce() {
        val gate = WGPUCanvasResizeGate()
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
        assertEquals(0, gate.deferredCount)
        assertTrue(gate.takeDeferred().isEmpty())
    }

    @Test
    fun test_whileAFrameLoopRunsAResizeWaitsForTheFrameBoundary() {
        val gate = WGPUCanvasResizeGate()
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
        gate.frameLoopStarted()

        assertEquals(
            "a frame callback may be running — the surface must keep the size JS built that frame for",
            Decision.Deferred, gate.resize("main", 1080, 2092),
        )
        assertEquals(1, gate.deferredCount)
        assertEquals(listOf(Resize("main", 1080, 2092)), gate.takeDeferred())
        assertTrue("a boundary hands each resize back once", gate.takeDeferred().isEmpty())
    }

    @Test
    fun test_theSameSizeAgainIsNotAChange() {
        val gate = WGPUCanvasResizeGate()
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
        assertEquals(Decision.Unchanged, gate.resize("main", 2208, 1840))

        gate.frameLoopStarted()
        assertEquals(Decision.Unchanged, gate.resize("main", 2208, 1840))
        assertEquals(Decision.Deferred, gate.resize("main", 1080, 2092))
        assertEquals("already waiting for exactly this size", Decision.Unchanged, gate.resize("main", 1080, 2092))
        assertEquals(1, gate.deferredCount)
    }

    @Test
    fun test_onlyTheLastSizeBeforeTheBoundaryIsApplied() {
        val gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 1500, 1900))
        assertEquals(Decision.Deferred, gate.resize("main", 1080, 2092))
        assertEquals(listOf(Resize("main", 1080, 2092)), gate.takeDeferred())
    }

    @Test
    fun test_goingBackToTheAppliedSizeCancelsTheWait() {
        val gate = WGPUCanvasResizeGate()
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 1080, 2092))
        assertEquals(
            "the surface still has this size — there is nothing to apply and nothing to tell JS",
            Decision.Unchanged, gate.resize("main", 2208, 1840),
        )
        assertTrue(gate.takeDeferred().isEmpty())
    }

    @Test
    fun test_afterABoundaryTheAppliedSizeIsTheDeferredOne() {
        val gate = WGPUCanvasResizeGate()
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 1080, 2092))
        gate.takeDeferred()
        assertEquals(Decision.Unchanged, gate.resize("main", 1080, 2092))
        assertEquals(Decision.Deferred, gate.resize("main", 2208, 1840))
    }

    @Test
    fun test_stoppingTheFrameLoopHandsBackWhatWasHeld() {
        val gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 1080, 2092))

        assertEquals(
            "no boundary is coming any more — a held resize would otherwise never be applied",
            listOf(Resize("main", 1080, 2092)), gate.frameLoopStopped(),
        )
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
    }

    @Test
    fun test_canvasesAreIndependentAndKeepTheirOrder() {
        val gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("b", 2208, 1840))
        assertEquals(Decision.Deferred, gate.resize("a", 1080, 2092))
        assertEquals(Decision.Deferred, gate.resize("b", 1080, 2092))
        assertEquals(listOf(Resize("b", 1080, 2092), Resize("a", 1080, 2092)), gate.takeDeferred())
    }

    @Test
    fun test_aNewSurfaceBringsItsOwnSizeAndCancelsAHeldResize() {
        val gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 2208, 1840))

        gate.surfaceAttached("main", 1080, 2092)

        assertTrue("the held size was for a surface that is gone", gate.takeDeferred().isEmpty())
        assertEquals(Decision.Unchanged, gate.resize("main", 1080, 2092))
    }

    @Test
    fun test_aForgottenCanvasTakesItsNextSizeWhateverItIs() {
        val gate = WGPUCanvasResizeGate()
        assertEquals(Decision.ApplyNow, gate.resize("main", 2208, 1840))
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 1080, 2092))

        gate.forget("main")

        assertTrue(gate.takeDeferred().isEmpty())
        assertEquals(
            "the size from before is not remembered — a new surface does not have it",
            Decision.Deferred, gate.resize("main", 2208, 1840),
        )
    }

    @Test
    fun test_resetForgetsEveryCanvasButNotTheFrameLoop() {
        val gate = WGPUCanvasResizeGate()
        gate.frameLoopStarted()
        assertEquals(Decision.Deferred, gate.resize("main", 2208, 1840))
        gate.reset()
        assertEquals(0, gate.deferredCount)
        assertEquals(Decision.Deferred, gate.resize("main", 2208, 1840))
    }
}
