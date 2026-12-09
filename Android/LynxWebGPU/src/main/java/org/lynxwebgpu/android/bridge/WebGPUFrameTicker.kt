package org.lynxwebgpu.android.bridge

import android.os.Handler
import android.os.Looper
import android.view.Choreographer

/**
 * `Choreographer`-based frame driver — the Android counterpart of iOS's `CADisplayLink` ticker.
 *
 * It always runs on the main thread, and the callback only sends one global event (GPU work happens
 * on the JS thread).
 */
internal class WebGPUFrameTicker {
    /**
     * `(timestamp in seconds, seconds since the last **delivered** frame) → whether this frame was
     * delivered`.
     *
     * A tick the host holds back (GPU in flight, JS not done with the previous frame) returns `false`
     * and leaves the delta's origin where it was — so the next delivered frame's delta includes the
     * skipped ticks, the time the receiver actually went without a frame.
     */
    var onFrame: ((Double, Double) -> Boolean)? = null

    private val main = Handler(Looper.getMainLooper())

    // Everything below is touched on the main thread only — `start`/`stop` hop there first.
    private var running = false
    private var intervalSeconds = 0.0
    /** Timestamp of the last vsync this ticker acted on, 0 before the first. */
    private var lastTick = 0.0
    /** Timestamp of the last delivered tick, 0 before the first. */
    private var lastDelivered = 0.0

    private val callback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            if (!running) return
            Choreographer.getInstance().postFrameCallback(this)
            handle(frameTimeNanos / 1e9)
        }
    }

    fun start(preferredFramesPerSecond: Int) {
        onMain {
            intervalSeconds = if (preferredFramesPerSecond > 0) 1.0 / preferredFramesPerSecond else 0.0
            lastTick = 0.0
            lastDelivered = 0.0
            if (!running) {
                running = true
                Choreographer.getInstance().postFrameCallback(callback)
            }
        }
    }

    fun stop() {
        onMain {
            running = false
            Choreographer.getInstance().removeFrameCallback(callback)
            lastTick = 0.0
            lastDelivered = 0.0
        }
    }

    private fun handle(timestamp: Double) {
        // Choreographer fires at the display's refresh rate and has no preferred-rate knob, so a
        // lower requested rate is met by passing over vsyncs. The slack keeps a 60fps request on a
        // 60Hz panel from dropping every other frame to jitter in the vsync timestamps.
        //
        // The rate is counted from the last tick that was **delivered**, not the last one considered.
        // On a panel faster than the requested rate (60fps on 120Hz) only every other vsync passes
        // this filter; counting from a tick the host then held back (JS or the GPU not ready) made
        // the next chance a whole requested interval away — the frame interval jumped 16.7 → 33.3ms
        // with no 25ms step. Counted this way a held tick is retried at the very next vsync, and the
        // requested rate is still never exceeded.
        if (intervalSeconds > 0 && lastDelivered > 0 &&
            timestamp - lastDelivered < intervalSeconds - TIMING_SLACK
        ) return
        lastTick = timestamp

        val delta = if (lastDelivered > 0) timestamp - lastDelivered else 0.0
        if (onFrame?.invoke(timestamp, delta) == true) lastDelivered = timestamp
    }

    private fun onMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) block() else main.post(block)
    }

    private companion object {
        const val TIMING_SLACK = 0.002
    }
}
