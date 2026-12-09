package org.lynxwebgpu.android

import android.content.Context
import android.os.Handler
import android.os.Looper
import com.lynx.react.bridge.JavaOnlyArray
import com.lynx.react.bridge.JavaOnlyMap
import com.lynx.tasm.LynxView
import com.lynx.tasm.LynxViewBuilder
import com.lynx.tasm.behavior.Behavior
import com.lynx.tasm.behavior.LynxContext
import com.lynx.tasm.behavior.ui.LynxUI
import java.lang.ref.WeakReference
import org.lynxwebgpu.android.bridge.WebGPUCanvasCompositing
import org.lynxwebgpu.android.bridge.WebGPUCanvasUI
import org.lynxwebgpu.android.bridge.WebGPUCanvasView
import org.lynxwebgpu.android.bridge.WebGPUFrameTicker
import org.lynxwebgpu.android.bridge.WebGPUNativeModule
import org.lynxwebgpu.core.WGPUAssetProvider
import org.lynxwebgpu.core.WGPUCanvasResizeGate
import org.lynxwebgpu.core.WGPUFrameTickGate
import org.lynxwebgpu.core.WGPULog
import org.lynxwebgpu.core.WebGPURuntime

/**
 * The WebGPU runtime attached to one LynxView.
 *
 * It is the shared seam between the native module (`NativeModules.WebGPU`) and the `<webgpu-canvas>`
 * element — both are built by Lynx, and both are handed this object when they are registered
 * ([LynxWebGPU.register]).
 *
 * **The app supplies the runtime.** The bridge knows only the `WebGPURuntime` interface, so swapping
 * the GPU backend leaves **both the bridge and the JS bundle untouched** — the same split as iOS.
 *
 * ```kotlin
 * val host = LynxWebGPUHost(context, LynxWebGPUContext())   // the app picks the runtime
 * ```
 */
class LynxWebGPUHost(context: Context, val runtime: WebGPURuntime) {
    private var lynxView: WeakReference<LynxView>? = null
    private val ticker = WebGPUFrameTicker()

    /**
     * JS-side tick backpressure — the next `webgpu:frame` goes out only after the shim's ack
     * (`frameHandled`). The GPU gate below cannot see the JS thread falling behind; without this one,
     * frame events pile up in the JS queue and touch handlers wait behind them for seconds.
     */
    private val tickGate = WGPUFrameTickGate()

    /**
     * When a canvas resize is applied — at once, or at the next frame boundary while a frame loop is
     * running, so a frame JS is in the middle of building never has the canvas resized under it
     * (see `WGPUCanvasResizeGate`).
     */
    private val resizeGate = WGPUCanvasResizeGate()
    private val main = Handler(Looper.getMainLooper())

    /**
     * Keeps each canvas view compositing as JS configured it (`alphaMode` → `TextureView.isOpaque`).
     * The runtime cannot do this itself — it holds only the `Surface` — so it reports `configure()` and
     * this applies it (see `WebGPUCanvasCompositing`). It takes the runtime's one configuration
     * listener: **one host per runtime**, as [detach] resetting the runtime already assumes.
     */
    private val compositing = WebGPUCanvasCompositing(runtime)

    /**
     * Where the name from JS's `loadAsset(name)` is resolved into bytes. Swap it and the app decides
     * the resolution rules and the access scope (see `WGPUAssetProvider`).
     *
     * The default allows any path — **narrow it whenever the bundle (JS) cannot be trusted**:
     * ```kotlin
     * host.assetProvider = WGPUAndroidAssetProvider(context, allowedRoots = listOf(context.cacheDir))
     * ```
     */
    @Volatile
    var assetProvider: WGPUAssetProvider = WGPUAndroidAssetProvider(context.applicationContext)

    /** Call once after the LynxView is built. Needed for frame events. */
    fun attach(lynxView: LynxView) {
        this.lynxView = WeakReference(lynxView)
        // `deltaSeconds` counts from the last tick that went out to JS — the ticker moves its origin
        // only when this returns true, so the ticks skipped below are inside the next delta.
        ticker.onFrame = frame@{ timestamp, deltaSeconds ->
            // The pump goes **before** the readiness gate — on a runtime whose completion notices
            // come from the pump (Dawn's processEvents), putting it after the gate means saturation
            // never clears.
            runtime.processEvents()
            // Nothing is on screen (the app is in the background, the view left its window) — there
            // is no surface to draw into, so a frame built now could only fail at getCurrentTexture.
            // iOS gets this for free: its display link stops with the app. Choreographer does not.
            val view = this.lynxView?.get() ?: return@frame false
            if (!view.isShown) return@frame false
            // When the GPU is behind by the in-flight limit, skip this tick. Sending the event here
            // would have JS build a frame and stall **the entire JS thread** acquiring a surface
            // texture — dropping the frame is better. Once a completion returns it resumes from the
            // next tick.
            if (!runtime.isReadyForNextFrame) return@frame false
            // When the JS thread is the slow side, skip the tick until the previous frame event is
            // acknowledged (rAF semantics) — at most one frame event waits in the JS queue, and input
            // events interleave between frames instead of queuing behind stale ticks.
            if (!tickGate.shouldSend(at = timestamp)) return@frame false
            // The frame boundary: JS has acknowledged the previous frame and has not started this
            // one. The resizes layout reported since go in here, and JS hears of them **before** the
            // frame event, so this frame is built for the size the surface now has.
            applyResizes(resizeGate.takeDeferred())
            val params = JavaOnlyMap()
            params.putDouble("timestamp", timestamp * 1000)
            params.putDouble("delta", deltaSeconds * 1000)
            view.sendGlobalEvent("webgpu:frame", JavaOnlyArray.of(params))
            true
        }
    }

    /** Call when leaving the page — stops the frame loop and discards GPU objects. */
    fun detach() {
        stopFrameLoop()
        runtime.reset()
        resizeGate.reset()
        lynxView = null
    }

    // --- Canvases ----------------------------------------------------------------------------
    //
    // `<webgpu-canvas>` reaches the runtime through here rather than directly, for two things the
    // runtime cannot do: tell JS (the runtime has no channel to it outside a batch response), and
    // choose the moment a resize is applied (only the frame ticker knows where a frame boundary is).
    // All of it runs on the main thread — these are view callbacks.

    /**
     * The element exists, drawn by [view]. The view takes the canvas's configuration now — JS may have
     * configured before the element existed (the runtime keeps that `configure()` for it), and it
     * does not configure again.
     */
    internal fun attachCanvas(identifier: String, view: WebGPUCanvasView) {
        runtime.attachCanvas(identifier)
        compositing.attach(identifier, view)
        WGPULog.canvas.info("<webgpu-canvas> registered — $identifier")
    }

    /** A platform surface is under the canvas — the first one, or the next after the app came back. */
    internal fun setCanvasSurface(identifier: String, surface: Any, width: Long, height: Long) {
        resizeGate.surfaceAttached(identifier, width, height)
        runtime.setCanvasSurface(identifier, surface, width, height)
        WGPULog.canvas.info("<webgpu-canvas> surface attached — $identifier ${width}x$height")
        notifyCanvasChanged(identifier)
    }

    /** The platform is taking the surface back. The runtime has let go of it when this returns. */
    internal fun releaseCanvasSurface(identifier: String) {
        resizeGate.forget(identifier)
        runtime.releaseCanvasSurface(identifier)
        WGPULog.canvas.info("<webgpu-canvas> surface released — $identifier")
        // JS's cached size is of a surface that is gone: without this it keeps drawing into a canvas
        // that has nothing under it. Told, it reads 0×0 and skips its frames, as before layout.
        notifyCanvasChanged(identifier)
    }

    /** Layout changed the drawable size of a canvas that has a surface. */
    internal fun resizeCanvas(identifier: String, width: Long, height: Long) {
        when (resizeGate.resize(identifier, width, height)) {
            WGPUCanvasResizeGate.Decision.ApplyNow ->
                applyResizes(listOf(WGPUCanvasResizeGate.Resize(identifier, width, height)))
            WGPUCanvasResizeGate.Decision.Deferred ->
                WGPULog.canvas.info("<webgpu-canvas> resize held for the next frame — $identifier ${width}x$height")
            WGPUCanvasResizeGate.Decision.Unchanged -> Unit
        }
    }

    /** The element is gone (or took another `canvas-id`). */
    internal fun detachCanvas(identifier: String, view: WebGPUCanvasView?) {
        resizeGate.forget(identifier)
        view?.let { compositing.detach(identifier, it) }
        runtime.detachCanvas(identifier)
        WGPULog.canvas.info("<webgpu-canvas> detached — $identifier")
    }

    private fun applyResizes(resizes: List<WGPUCanvasResizeGate.Resize>) {
        for (resize in resizes) {
            runtime.resizeCanvas(resize.identifier, resize.width, resize.height)
            WGPULog.canvas.info("<webgpu-canvas> resized — ${resize.identifier} ${resize.width}x${resize.height}")
            notifyCanvasChanged(resize.identifier)
        }
    }

    /**
     * Tells the shim that what it cached about a canvas (its size, its current texture) is stale —
     * the `webgpu:canvaschange` global event. The shim asks for the size again on its next use.
     *
     * Always sent **after** the runtime has the change, so the answer the shim reads back is the new
     * one; and global events reach JS in the order they were sent, so one sent ahead of a frame event
     * is handled ahead of that frame.
     */
    private fun notifyCanvasChanged(identifier: String) {
        val view = lynxView?.get() ?: return
        val params = JavaOnlyMap()
        params.putString("canvas", identifier)
        view.sendGlobalEvent(CANVAS_CHANGE_EVENT, JavaOnlyArray.of(params))
    }

    // --- Frame loop --------------------------------------------------------------------------

    /**
     * Sends the `webgpu:frame` global event in step with the display refresh.
     *
     * **The normal path is JS** — when a bundle calls `startFrameLoop(handler)`, the shim routes
     * through `NativeModules.WebGPU.startFrameLoop` to here. [attach] only wires the tick callback
     * and **does not start the loop** (so nothing ticks on a page that never draws frames).
     *
     * It is left open for the host to call directly to support driving frames from outside JS. Using
     * both paths does not double the ticks — there is one ticker, and `start` only changes its rate.
     */
    fun startFrameLoop(preferredFramesPerSecond: Int = 60) {
        // The debtor of a previous loop's tick may be gone (its listener was removed) — carrying the
        // old debt over would stall the new loop's first tick by a full timeout.
        tickGate.reset()
        // Also resets the delta's origin (the last tick sent to JS) — the new loop's first delta is 0.
        ticker.start(preferredFramesPerSecond)
        // On the main thread, like the ticker's own start — in order with the layout callbacks there.
        onMain { resizeGate.frameLoopStarted() }
    }

    /** Stops the frame loop. [detach] already calls it, so leaving a page needs no separate call. */
    fun stopFrameLoop() {
        ticker.stop()
        tickGate.reset()
        // No frame boundary is coming any more — a resize held for one is applied now.
        onMain { applyResizes(resizeGate.frameLoopStopped()) }
    }

    /**
     * The shim's ack at the end of one frame callback (`NativeModules.WebGPU.frameHandled`) —
     * presents included, idle ticks included. Clears the tick gate so the next tick may go.
     */
    fun frameTickHandled() {
        tickGate.acknowledge()
    }

    private fun onMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) block() else main.post(block)
    }

    private companion object {
        const val CANVAS_CHANGE_EVENT = "webgpu:canvaschange"
    }
}

/** What this library registers with Lynx. */
object LynxWebGPU {
    /** The tag name used from JS. */
    const val elementName = "webgpu-canvas"

    /** The module name used from JS (`NativeModules.WebGPU`). */
    const val moduleName = "WebGPU"

    /**
     * Registers the native module and the custom element with a LynxView under construction.
     *
     * ```kotlin
     * val host = LynxWebGPUHost(context, LynxWebGPUContext())   // the app picks the runtime
     * val builder = LynxViewBuilder()
     * LynxWebGPU.register(builder, host)
     * val lynxView = builder.build(context)
     * host.attach(lynxView)   // needed for frame events
     * ```
     */
    fun register(builder: LynxViewBuilder, host: LynxWebGPUHost) {
        builder.registerModule(moduleName, WebGPUNativeModule::class.java, host)
        // Lynx builds the element through this factory, so the host goes in by constructor — iOS has
        // to look it up through the root view instead, because there Lynx instantiates the element
        // class itself.
        builder.addBehavior(object : Behavior(elementName) {
            override fun createUI(context: LynxContext): LynxUI<*> = WebGPUCanvasUI(context, host)
        })
    }
}
