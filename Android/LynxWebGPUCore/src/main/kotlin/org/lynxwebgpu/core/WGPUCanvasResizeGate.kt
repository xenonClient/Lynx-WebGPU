package org.lynxwebgpu.core

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Holds a canvas resize back to a frame boundary while a frame loop is running.
 *
 * ## Why it is needed
 *
 * A canvas's drawable size is set by native layout (a rotation, a window moved to the other display
 * of a foldable, split screen), on the main thread, at any moment. JS builds a frame on its own
 * thread from the size it last knew: it sizes its depth texture by it, then asks for the canvas
 * texture. If the resize lands **between** those — while a frame callback is running — the canvas
 * texture comes back in the new size beside attachments of the old one, the backend rejects the
 * render pass, and that frame is not drawn. A browser never sees this because there the page itself
 * sets `canvas.width`/`height`; here native does.
 *
 * So while a frame loop is running, a resize is **not applied when layout reports it**. It waits
 * for the next frame event to go out — a point where JS has acknowledged the previous frame
 * ([WGPUFrameTickGate]) and has not started the next — and is applied there, right before the
 * bridge tells JS the canvas changed (`webgpu:canvaschange`) and sends the frame event. The frame
 * that follows is built for the size the surface really has.
 *
 * With no frame loop there is no boundary to wait for (and nothing mid-frame to tear), so a resize
 * is applied at once.
 *
 * This type only decides **when**; the bridge applies the size to the runtime and notifies JS.
 * It also swallows a report of the size a canvas already has, so layout passes that change nothing
 * cost JS nothing.
 *
 * ## Threading
 *
 * Resizes and frame boundaries come from the main thread; the frame loop is started and stopped
 * from the JS thread, and an element can go away on any thread. Everything is wrapped in the lock.
 *
 * The Kotlin counterpart of iOS's `WGPUCanvasResizeGate`.
 */
class WGPUCanvasResizeGate {
    /** A size to apply to a canvas. */
    data class Resize(val identifier: String, val width: Long, val height: Long)

    /** What to do with a size layout just reported. */
    enum class Decision {
        /** Apply it to the runtime now and tell JS the canvas changed. */
        ApplyNow,

        /** Held — it comes back from [takeDeferred] at the next frame boundary. */
        Deferred,

        /** The canvas already has (or is already waiting for) this size — nothing to do. */
        Unchanged,
    }

    private var isFrameLoopRunning = false

    /** The size each canvas was last given. */
    private val applied = HashMap<String, Resize>()

    /** The sizes held back, in the order their canvases first asked. */
    private val deferred = ArrayList<Resize>()
    private val lock = ReentrantLock()

    /** A frame loop started — from here resizes wait for a frame boundary. */
    fun frameLoopStarted() = lock.withLock { isFrameLoopRunning = true }

    /**
     * The frame loop stopped — no more boundaries are coming, so what was held is handed back to be
     * applied now.
     */
    fun frameLoopStopped(): List<Resize> = lock.withLock {
        isFrameLoopRunning = false
        drain()
    }

    /** Layout reported a drawable size for a canvas. */
    fun resize(identifier: String, width: Long, height: Long): Decision = lock.withLock {
        val resize = Resize(identifier, width, height)
        val index = deferred.indexOfFirst { it.identifier == identifier }
        if (index >= 0) {
            if (deferred[index] == resize) return@withLock Decision.Unchanged
            if (applied[identifier] == resize) {
                // Back to the size the surface still has (A → B → A inside one frame).
                deferred.removeAt(index)
                return@withLock Decision.Unchanged
            }
            deferred[index] = resize
            return@withLock Decision.Deferred
        }
        if (applied[identifier] == resize) return@withLock Decision.Unchanged
        if (isFrameLoopRunning) {
            deferred.add(resize)
            return@withLock Decision.Deferred
        }
        applied[identifier] = resize
        Decision.ApplyNow
    }

    /** A frame boundary — the frame event is about to go out. Returns the resizes to apply first. */
    fun takeDeferred(): List<Resize> = lock.withLock { drain() }

    /**
     * A new surface arrived under a canvas **with its own size** (every time the app comes back).
     * That size is now the canvas's, and a resize still waiting for the old surface is moot.
     */
    fun surfaceAttached(identifier: String, width: Long, height: Long) = lock.withLock {
        deferred.removeAll { it.identifier == identifier }
        applied[identifier] = Resize(identifier, width, height)
    }

    /**
     * The canvas has no surface any more, or is gone — nothing is known about its size, so the next
     * report is applied whatever it says.
     */
    fun forget(identifier: String) = lock.withLock {
        deferred.removeAll { it.identifier == identifier }
        applied.remove(identifier)
        Unit
    }

    /** Forgets every canvas (the page is leaving). The frame loop state is left alone. */
    fun reset() = lock.withLock {
        deferred.clear()
        applied.clear()
    }

    /** How many resizes are waiting for a frame boundary (diagnostics, tests). */
    val deferredCount: Int get() = lock.withLock { deferred.size }

    private fun drain(): List<Resize> {
        if (deferred.isEmpty()) return emptyList()
        val resizes = ArrayList(deferred)
        deferred.clear()
        for (resize in resizes) applied[resize.identifier] = resize
        return resizes
    }
}
