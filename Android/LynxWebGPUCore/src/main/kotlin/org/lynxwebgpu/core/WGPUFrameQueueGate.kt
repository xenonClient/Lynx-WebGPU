package org.lynxwebgpu.core

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * How far the JS thread may record ahead of the thread that executes its batches.
 *
 * ## Why it is needed
 *
 * A batch is queued: the bridge hands it to the GPU thread and returns to JS at once
 * (`docs/ARCHITECTURE.md` §3). So "JS finished its frame callback" no longer means "the frame has
 * run", and the tick acknowledgement (`WGPUFrameTickGate`) needs a rule for when to go out:
 *
 * - **Always at once** — JS records frames as fast as it can while the GPU thread falls behind. The
 *   queue of unexecuted frames grows without bound, and with it the delay between a touch and the
 *   frame that shows it.
 * - **Only after the frame has executed** — JS and the GPU thread never overlap across a frame
 *   boundary. The frame's last batches finish a few ms after JS does, the acknowledgement misses
 *   the next display tick, and the frame interval doubles (measured: a scene that ran at 50fps
 *   dropped to 34).
 *
 * This gate takes the middle: JS may be **[framesAhead] recorded frames** ahead and no further.
 * With the default of one, JS records frame N+1 while the GPU thread runs frame N, and is held
 * back from N+2 until N has finished — the queue never holds more than two frames, and the worst
 * case adds one frame of latency.
 *
 * ## Threading
 *
 * [frameRecorded] comes from the JS thread, [frameExecuted] from the GPU thread, [reset] from
 * wherever the frame loop is started or stopped. All of them are wrapped in the lock.
 *
 * @param framesAhead how many recorded frames may wait unexecuted before JS is held back.
 *   0 acknowledges a frame only once it has executed.
 */
class WGPUFrameQueueGate(private val framesAhead: Int = defaultFramesAhead) {
    /** Frames recorded by JS whose last batch has not executed yet. */
    private var queuedFrames = 0

    /** Whether a tick's acknowledgement is being held until the GPU thread catches up. */
    private var isHolding = false
    private val lock = ReentrantLock()

    /**
     * JS finished recording a frame (the shim's `frameHandled`). Call it **before** queueing the
     * task that will call [frameExecuted] for the same frame.
     *
     * @return whether the tick may be acknowledged now. False means the acknowledgement is held:
     *   a later [frameExecuted] returns true when it is due.
     */
    fun frameRecorded(): Boolean = lock.withLock {
        queuedFrames += 1
        val allowed = queuedFrames <= framesAhead
        if (!allowed) isHolding = true
        allowed
    }

    /**
     * The GPU thread ran everything a recorded frame queued. Called once per [frameRecorded], in
     * the same order.
     *
     * @return whether an acknowledgement held back by [frameRecorded] is due now — the caller
     *   acknowledges the tick exactly when this is true.
     */
    fun frameExecuted(): Boolean = lock.withLock {
        queuedFrames = maxOf(queuedFrames - 1, 0)
        val due = isHolding && queuedFrames <= framesAhead
        if (due) isHolding = false
        due
    }

    /**
     * The frame loop was started or stopped — the tick an acknowledgement was held for is gone
     * (`WGPUFrameTickGate.reset` drops its debt at the same moment), so the hold is dropped too.
     * The count of queued frames is **kept**: those frames are still in the queue and will each
     * report [frameExecuted].
     */
    fun reset() {
        lock.withLock { isHolding = false }
    }

    /** Frames recorded and not yet executed (the frame boundary check, tests and diagnostics). */
    val queuedFrameCount: Int get() = lock.withLock { queuedFrames }

    companion object {
        /**
         * One frame: JS records the next frame while the GPU thread runs this one. Measured against 0
         * on a Snapdragon 695 with a three.js scene: 27.4fps against 20.2 with post-processing on,
         * 50.2 against 33.6 with it off.
         */
        const val defaultFramesAhead = 1
    }
}
