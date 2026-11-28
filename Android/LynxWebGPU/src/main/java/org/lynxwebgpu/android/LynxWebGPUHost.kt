package org.lynxwebgpu.android

import android.content.Context
import com.lynx.react.bridge.JavaOnlyArray
import com.lynx.react.bridge.JavaOnlyMap
import com.lynx.tasm.LynxView
import com.lynx.tasm.LynxViewBuilder
import com.lynx.tasm.behavior.Behavior
import com.lynx.tasm.behavior.LynxContext
import com.lynx.tasm.behavior.ui.LynxUI
import java.lang.ref.WeakReference
import org.lynxwebgpu.android.bridge.WebGPUCanvasUI
import org.lynxwebgpu.android.bridge.WebGPUFrameTicker
import org.lynxwebgpu.android.bridge.WebGPUNativeModule
import org.lynxwebgpu.core.WGPUAssetProvider
import org.lynxwebgpu.core.WGPUFrameTickGate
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
        lynxView = null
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
    }

    /** Stops the frame loop. [detach] already calls it, so leaving a page needs no separate call. */
    fun stopFrameLoop() {
        ticker.stop()
        tickGate.reset()
    }

    /**
     * The shim's ack at the end of one frame callback (`NativeModules.WebGPU.frameHandled`) —
     * presents included, idle ticks included. Clears the tick gate so the next tick may go.
     */
    fun frameTickHandled() {
        tickGate.acknowledge()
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
