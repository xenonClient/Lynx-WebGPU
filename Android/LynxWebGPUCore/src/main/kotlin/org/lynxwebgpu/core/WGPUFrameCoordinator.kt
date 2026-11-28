package org.lynxwebgpu.core

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * What one batch must do at the frame boundary.
 *
 * The spec expires the current texture not at `submit()` but at **"updating the rendering"**, i.e.
 * the end of the frame. So a single frame may be split across several batches, and only the client
 * (the shim) knows which batch ends the frame — it says so with the `present` flag
 * (`docs/COMMAND-STREAM.md` §1).
 *
 * This rule is **backend-independent** — Metal or Dawn, presenting at the same moment is what
 * makes the picture match a browser. So it is factored into one value both sides read.
 *
 * @param requestedPresent `execute({present})`. False means an internal submit from the **middle**
 *   of a frame — a batch the shim flushed to collect a `popErrorScope`/`mapAsync` result.
 */
class WGPUFrameBoundary(requestedPresent: Boolean, commandCount: Long) {
    /** Whether to send the acquired drawable to screen and expire frame-scoped handles. */
    val presents: Boolean = requestedPresent

    /**
     * Whether this batch **only presents**, with no commands (the tail of a frame-loop callback).
     *
     * Such a batch must put the drawable out even without a command buffer — pass over it and the
     * screen freezes with nothing said. **Narrowing the condition to "no commands" matters**: a
     * batch that has commands but produced no command buffer (it only acquired a drawable, say)
     * would otherwise present a frame that was never drawn.
     */
    val closesFrame: Boolean = requestedPresent && commandCount == 0L

    // Value equality, as on iOS (`Equatable`). Written out rather than a `data class` because the
    // constructor takes the request, not the two stored properties.
    override fun equals(other: Any?): Boolean =
        other is WGPUFrameBoundary && presents == other.presents && closesFrame == other.closesFrame

    override fun hashCode(): Int = 31 * presents.hashCode() + closesFrame.hashCode()

    override fun toString(): String = "WGPUFrameBoundary(presents=$presents, closesFrame=$closesFrame)"
}

/**
 * Per-canvas in-flight frame accounting.
 *
 * ## Why it is needed
 *
 * When the GPU falls behind, the swapchain's drawable pool drains and acquiring a drawable
 * **stalls the entire JS thread for up to a second** — the worst kind of backpressure, freezing not
 * just the canvas but that page's touch handlers, timers and network callbacks with it.
 *
 * So we count committed frames, and when a canvas hits the limit **the frame ticker skips the tick
 * entirely.** JS never wakes up and therefore cannot block; once the GPU returns a completion,
 * things resume from the next tick. On screen it looks like a dropped frame — better than queuing
 * frames up and drawing them in a burst.
 *
 * ## Why it lives outside the backend
 *
 * **Dawn does not do this for you.** `wgpuSurfacePresent` offers no way to ask "would presenting
 * block right now", so whichever backend you use you must count submissions and completions
 * yourself. Hence it sits here, knowing nothing about GPU types — a new runtime only has to call
 * `noteCommitted(canvas)` on commit and `noteCompleted(canvas)` from the completion handler.
 *
 * ## Threading
 *
 * `noteCommitted` comes from the JS thread, `noteCompleted` from a GPU completion handler
 * (arbitrary thread), and `isReadyForNextFrame` from the main thread (the frame ticker). All of
 * them are wrapped in the lock.
 *
 * It is `open`, and so are the two notifications, because tests subclass it to count them. iOS
 * keeps that door closed to other modules (`public` but not `open`, reached through `@testable`).
 * Kotlin has no module-private subclassing, and a test outside this module — iOS's counting
 * coordinator sits in the backend's tests — could not subclass it otherwise, so here the door is
 * open to everyone. Nothing else is overridable.
 */
open class WGPUFrameCoordinator(maxFramesInFlight: Int = defaultMaxFramesInFlight) {
    val maxFramesInFlight: Int = maxOf(maxFramesInFlight, 1)

    /**
     * In-flight count per paced canvas. **A canvas absent from here is always ready** — an
     * offscreen surface has no drawable pool and cannot fall behind.
     */
    private val inFlight = HashMap<String, Int>()
    private val lock = ReentrantLock()

    // --- Registration ------------------------------------------------------------------------

    /** Starts pacing this canvas (a surface with a swapchain). */
    fun track(canvas: String) {
        lock.withLock {
            if (!inFlight.containsKey(canvas)) inFlight[canvas] = 0
        }
    }

    /** The canvas is gone. **Leave it behind and a dead canvas's counter blocks ticks forever.** */
    fun forget(canvas: String) {
        lock.withLock { inFlight.remove(canvas) }
    }

    fun reset() {
        lock.withLock { inFlight.clear() }
    }

    // --- Accounting --------------------------------------------------------------------------

    /**
     * Work carrying this canvas's drawable was submitted to the GPU.
     *
     * Does nothing for an untracked canvas — counting it would go unused.
     */
    open fun noteCommitted(canvas: String) {
        lock.withLock {
            val count = inFlight[canvas]
            if (count != null) inFlight[canvas] = count + 1
        }
    }

    /** That work finished on the GPU (arbitrary thread). */
    open fun noteCompleted(canvas: String) {
        lock.withLock {
            val count = inFlight[canvas]
            if (count != null) inFlight[canvas] = maxOf(count - 1, 0)
        }
    }

    // --- Queries -----------------------------------------------------------------------------

    fun framesInFlight(canvas: String): Int = lock.withLock { inFlight[canvas] ?: 0 }

    fun isReady(canvas: String): Boolean = lock.withLock {
        val count = inFlight[canvas] ?: return@withLock true
        count < maxFramesInFlight
    }

    /**
     * Whether **every** tracked canvas can take a new frame.
     *
     * One saturated canvas skips the whole tick. Filtering per canvas would be possible, but there
     * is only one frame event for the entire page, so it cannot be split anyway.
     */
    val isReadyForNextFrame: Boolean
        get() = lock.withLock { inFlight.values.all { it < maxFramesInFlight } }

    /** Canvases currently tracked (tests and diagnostics). */
    val trackedCanvases: List<String>
        get() = lock.withLock { inFlight.keys.sorted() }

    companion object {
        /**
         * Cap on frames queued on the GPU at once. Matches `CAMetalLayer`'s drawable pool size
         * (3 by default) — fall further behind and acquisition stalls the JS thread, so we drop a
         * frame before that happens.
         *
         * The number is carried over from iOS unchanged. It has not been measured against an
         * Android swapchain's buffer count — a runtime that knows better passes its own limit.
         */
        const val defaultMaxFramesInFlight = 3
    }
}
