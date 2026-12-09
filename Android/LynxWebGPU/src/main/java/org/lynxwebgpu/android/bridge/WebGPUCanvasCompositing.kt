package org.lynxwebgpu.android.bridge

import android.os.Handler
import android.os.Looper
import java.lang.ref.WeakReference
import org.lynxwebgpu.core.WebGPURuntime

/**
 * Keeps each `<webgpu-canvas>` view compositing the way JS configured its canvas — which today means
 * `TextureView.isOpaque` following `alphaMode`.
 *
 * **Why the element side does it.** iOS's runtime is handed the `CAMetalLayer` and sets `isOpaque`
 * on it itself. Here the runtime is handed only the `Surface`, the producer end; whether the content
 * blends with what is behind it is decided by the `TextureView` that consumes it, and that view is
 * the element's. So the runtime reports what JS asked for (`WebGPURuntime.canvasConfiguration` and
 * its listener) and this applies it. (The surface's own composite alpha cannot do the job: an Android
 * surface commonly offers only `Inherit` — see `DawnWindowCanvas.appliedAlphaMode`.)
 *
 * **Every path that could leave a view out of step goes through one of two doors:**
 * - JS configures → the runtime's listener, on the JS thread, posts a [sync] to the main thread;
 * - a view attaches to a canvas id → [attach], which reads the configuration in effect. That covers
 *   an element created after JS already configured (the engine keeps a `configure()` that outruns
 *   the element), a `canvas-id` change, and a view that was rebuilt or recycled.
 *
 * A [sync] reads the configuration afresh instead of using the one the listener carried, so however
 * the posts and an attach interleave, the newest configuration is the one left on the view.
 *
 * `unconfigure()` and `reset()` leave the view as it is on purpose — the frame on screen stays, drawn
 * for that mode (`WebGPURuntime.setCanvasConfigurationListener`).
 *
 * **Threads.** Views change on the main thread only. The entrances do not ask the caller to be
 * there — the listener posts, and [attach]/[detach] hop to it themselves when called from elsewhere —
 * so there is no way to misuse them; only the innermost [WebGPUCanvasView.applyCanvasConfiguration]
 * checks the thread, and nothing reaches it off the main thread. Views are held weakly, so one whose
 * element never detached is not kept alive by the runtime.
 *
 * **One per runtime** — it installs the runtime's single listener (`LynxWebGPUHost` owns one, and a
 * host already owns its runtime outright: `detach()` resets it).
 *
 * Free of Lynx types, so the device tests drive it without a Lynx runtime.
 */
internal class WebGPUCanvasCompositing(private val runtime: WebGPURuntime) {
    private val main = Handler(Looper.getMainLooper())

    /** The view drawing each canvas id. Main thread only. */
    private val views = HashMap<String, WeakReference<WebGPUCanvasView>>()

    init {
        runtime.setCanvasConfigurationListener { identifier, _ -> main.post { sync(identifier) } }
    }

    /** [view] now shows canvas [identifier] — it takes that canvas's configuration at once. */
    fun attach(identifier: String, view: WebGPUCanvasView) = onMain {
        views[identifier] = WeakReference(view)
        view.applyCanvasConfiguration(runtime.canvasConfiguration(identifier))
    }

    /**
     * [view] no longer shows canvas [identifier]. The view keeps its compositing (its last frame is
     * still in it); the next [attach] sets it again.
     */
    fun detach(identifier: String, view: WebGPUCanvasView) = onMain {
        // Only its own entry: another view may have taken the id since.
        if (views[identifier]?.get() === view) views.remove(identifier)
    }

    private fun sync(identifier: String) {
        val reference = views[identifier] ?: return
        val view = reference.get()
        if (view == null) {
            views.remove(identifier)
            return
        }
        view.applyCanvasConfiguration(runtime.canvasConfiguration(identifier))
    }

    private fun onMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) block() else main.post(block)
    }
}
