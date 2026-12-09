package org.lynxwebgpu.android.bridge

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.SurfaceTexture
import android.os.Looper
import android.view.MotionEvent
import android.view.Surface
import android.view.TextureView
import com.lynx.react.bridge.Callback
import com.lynx.react.bridge.ReadableMap
import com.lynx.tasm.behavior.LynxContext
import com.lynx.tasm.behavior.LynxProp
import com.lynx.tasm.behavior.LynxUIMethod
import com.lynx.tasm.behavior.LynxUIMethodConstants
import com.lynx.tasm.behavior.ui.LynxUI
import com.lynx.tasm.event.LynxDetailEvent
import kotlin.math.roundToInt
import org.lynxwebgpu.android.LynxWebGPUHost
import org.lynxwebgpu.core.WGPUCanvasAlphaMode
import org.lynxwebgpu.core.WGPUCanvasConfiguration

/**
 * The view behind `<webgpu-canvas>` — a `TextureView`, whose `Surface` is the swapchain.
 *
 * **Why a `TextureView` and not a `SurfaceView`.** A `TextureView` is composited inside the view
 * hierarchy, the way iOS's layer-backed canvas is: Lynx elements above and below it blend in the
 * right order, it scrolls and animates in step with its siblings, and a transparent canvas shows
 * what is behind it. A `SurfaceView` is a separate window layer — cheaper to present, but it punches
 * a hole in everything beneath it. This is a compositing-correctness choice made at a cost of one
 * extra GPU copy per frame; the runtime takes any `Surface`, so nothing below this class depends
 * on it.
 *
 * **Whether it blends with what is behind is this view's setting, not the surface's** — see
 * [applyCanvasConfiguration].
 */
@SuppressLint("ViewConstructor")
class WebGPUCanvasView(context: Context) : TextureView(context), TextureView.SurfaceTextureListener {
    /** A new `Surface` exists — `(surface, width px, height px)`. */
    internal var onSurfaceAvailable: ((Surface, Int, Int) -> Unit)? = null
    /** The drawable size in pixels changed. */
    internal var onDrawableSizeChange: ((Int, Int) -> Unit)? = null
    /** The `Surface` is about to be released — stop using it before returning. */
    internal var onSurfaceDestroyed: (() -> Unit)? = null

    /** CSS px → pixel scale. Uses the display density when unspecified. */
    internal var pixelRatioOverride: Float? = null
        set(value) {
            if (field == value) return
            field = value
            // Only the buffer size changes — the view keeps its layout size and scales the buffer.
            surfaceTexture?.let { applyBufferSize(it, width, height, notify = true) }
        }

    /** Whether touches fall through to the views beneath (the `passthrough-touches` prop). */
    internal var passthroughTouches = false

    internal var surface: Surface? = null
        private set
    internal var drawableWidth = 0
        private set
    internal var drawableHeight = 0
        private set

    init {
        surfaceTextureListener = this
    }

    internal val pixelRatio: Float
        get() = pixelRatioOverride ?: resources.displayMetrics.density

    /** The view's size is already in pixels; an override rescales from density-independent units. */
    private fun drawableSize(viewWidth: Int, viewHeight: Int): Pair<Int, Int> {
        val override = pixelRatioOverride ?: return viewWidth to viewHeight
        val density = resources.displayMetrics.density
        return (viewWidth / density * override).roundToInt() to (viewHeight / density * override).roundToInt()
    }

    private fun applyBufferSize(texture: SurfaceTexture, viewWidth: Int, viewHeight: Int, notify: Boolean) {
        val (width, height) = drawableSize(viewWidth, viewHeight)
        if (width <= 0 || height <= 0) return
        val changed = width != drawableWidth || height != drawableHeight
        drawableWidth = width
        drawableHeight = height
        texture.setDefaultBufferSize(width, height)
        if (notify && changed) onDrawableSizeChange?.invoke(width, height)
    }

    override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
        applyBufferSize(texture, width, height, notify = false)
        val created = Surface(texture)
        surface = created
        onSurfaceAvailable?.invoke(created, drawableWidth, drawableHeight)
    }

    override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
        applyBufferSize(texture, width, height, notify = true)
    }

    override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
        // The runtime must let go of the native window **before** it is released below — presenting
        // into a freed window is a native crash, not an error.
        onSurfaceDestroyed?.invoke()
        surface?.release()
        surface = null
        return true
    }

    override fun onSurfaceTextureUpdated(texture: SurfaceTexture) = Unit

    /**
     * Composites the canvas the way `configure()` asked: `alphaMode: "opaque"` covers what is behind
     * (the spec ignores the canvas alpha there), `"premultiplied"` blends over it — `TextureView`
     * content is premultiplied, so that is the blend `setOpaque(false)` gives. No configuration yet
     * means the spec default, opaque, which is also the `TextureView` default: nothing changes until
     * JS asks for transparency. iOS's runtime sets the same thing on its layer
     * (`layer.isOpaque = alphaMode == .opaque`); here the view is the element's, so the element side
     * does it (`WebGPUCanvasCompositing` decides when).
     *
     * **Main thread only, and checked** — the one caller that runs elsewhere (the runtime's listener,
     * on the JS thread) only ever reaches this through a post, and the check keeps it that way.
     */
    internal fun applyCanvasConfiguration(configuration: WGPUCanvasConfiguration?) {
        check(Looper.myLooper() == Looper.getMainLooper()) { "a <webgpu-canvas> view can only change on the main thread" }
        val alphaMode = configuration?.alphaMode ?: WGPUCanvasAlphaMode.Opaque
        setOpaque(alphaMode == WGPUCanvasAlphaMode.Opaque)
    }

    /**
     * A canvas covers what is beneath it, as on the web — so it takes the touch unless passthrough
     * is on, in which case native views **behind** it (a `<scroll-view>`, say) receive it.
     *
     * Lynx events (`bindtouchstart` and the rest) are unaffected either way: Lynx dispatches those
     * from its root view by its own hit test, not through this method.
     */
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean = !passthroughTouches
}

/**
 * `<webgpu-canvas>` — the screen surface WebGPU draws into.
 *
 * props: `canvas-id` (the name JS uses in `configure({canvas})`, required), `pixel-ratio` (force a
 * scale), `passthrough-touches`
 * events: `bindcanvasresize` (detail: width/height/pixelRatio — when the pixel size changes)
 * UI methods: `getInfo()` → `{canvasId, width, height, pixelRatio}`
 *
 * The same element contract as iOS's `WebGPUCanvasUI` (`docs/LYNX-INTEGRATION.md` §5).
 *
 * **The canvas and its surface have separate lifetimes here**, unlike iOS where the element owns its
 * layer throughout. The id comes from props as soon as the element exists; the `Surface` appears a
 * frame or two later, once the view is in a window, and is destroyed and recreated every time the app
 * is backgrounded. JS calls `configure()` once at mount — usually **before** the first surface. So
 * the runtime hears about each separately: the canvas exists (`attachCanvas`), a surface is under it
 * (`setCanvasSurface`), that surface is going away (`releaseCanvasSurface`), the element is gone
 * (`detachCanvas`).
 *
 * **Every one of those goes through the host**, not straight to the runtime: the host also tells JS
 * that the canvas changed and picks the moment a resize is applied (`LynxWebGPUHost`, "Canvases").
 */
class WebGPUCanvasUI(context: LynxContext, private val host: LynxWebGPUHost) :
    LynxUI<WebGPUCanvasView>(context) {

    private var canvasIdentifier: String? = null
    /** The identifier the runtime currently holds a canvas for. */
    private var registeredCanvasIdentifier: String? = null
    /** Whether the runtime currently holds this view's `Surface` under that canvas. */
    private var surfaceAttached = false
    private var wired = false

    // `createView` runs from the superclass constructor, before any of the fields above exist —
    // so it only builds the view, and the callbacks are attached afterwards (`wire`).
    override fun createView(context: Context): WebGPUCanvasView = WebGPUCanvasView(context)

    init {
        wire()
    }

    private fun wire() {
        val view = mView ?: return
        if (wired) return
        wired = true
        view.onSurfaceAvailable = { _, _, _ -> syncAttachment() }
        view.onDrawableSizeChange = { width, height ->
            canvasIdentifier?.let { identifier ->
                if (surfaceAttached) host.resizeCanvas(identifier, width.toLong(), height.toLong())
            }
            emitResize(width, height)
        }
        view.onSurfaceDestroyed = {
            registeredCanvasIdentifier?.let { identifier ->
                if (surfaceAttached) host.releaseCanvasSurface(identifier)
            }
            surfaceAttached = false
        }
        // The view may already have its surface (created before the callbacks were attached).
        syncAttachment()
    }

    /**
     * Brings the runtime in line with what this element has: the canvas as soon as there is an
     * identifier, the surface as soon as there is one of those too.
     */
    private fun syncAttachment() {
        val identifier = canvasIdentifier ?: return
        val view = mView ?: return
        if (registeredCanvasIdentifier != identifier) {
            host.attachCanvas(identifier, view)
            registeredCanvasIdentifier = identifier
        }
        val surface = view.surface ?: return
        if (surfaceAttached) return
        host.setCanvasSurface(
            identifier, surface, view.drawableWidth.toLong(), view.drawableHeight.toLong()
        )
        surfaceAttached = true
        emitResize(view.drawableWidth, view.drawableHeight)
    }

    // --- Props -------------------------------------------------------------------------------

    @LynxProp(name = "canvas-id")
    fun setCanvasId(value: String?) {
        val next = value?.takeIf { it.isNotEmpty() }
        if (next == canvasIdentifier) return
        registeredCanvasIdentifier?.let { host.detachCanvas(it, mView) }
        registeredCanvasIdentifier = null
        surfaceAttached = false
        canvasIdentifier = next
    }

    @LynxProp(name = "pixel-ratio", defaultFloat = 0f)
    fun setPixelRatio(value: Float) {
        wire()
        mView?.pixelRatioOverride = value.takeIf { it > 0f }
    }

    /**
     * Touch passthrough (off by default — the canvas covers what is beneath, as on the web).
     *
     * Turning it on lets native gestures **behind** the canvas through (a sibling `<scroll-view>`'s
     * scrolling, say). The canvas's own Lynx events keep arriving.
     */
    @LynxProp(name = "passthrough-touches", defaultBoolean = false)
    fun setPassthroughTouches(value: Boolean) {
        mView?.passthroughTouches = value
    }

    override fun onPropsUpdated() {
        super.onPropsUpdated()
        wire()
        syncAttachment()
    }

    override fun destroy() {
        registeredCanvasIdentifier?.let { host.detachCanvas(it, mView) }
        registeredCanvasIdentifier = null
        surfaceAttached = false
        super.destroy()
    }

    // --- UI methods --------------------------------------------------------------------------

    /** Returns the current drawable size (a fallback for when `bindcanvasresize` was missed). */
    @LynxUIMethod
    fun getInfo(params: ReadableMap?, callback: Callback?) {
        val view = mView
        callback?.invoke(
            LynxUIMethodConstants.SUCCESS,
            LynxValues.toLynxMap(
                mapOf(
                    "canvasId" to (canvasIdentifier ?: ""),
                    "width" to (view?.drawableWidth ?: 0),
                    "height" to (view?.drawableHeight ?: 0),
                    "pixelRatio" to (view?.pixelRatio?.toDouble() ?: 1.0),
                )
            ),
        )
    }

    // --- Events ------------------------------------------------------------------------------

    private fun emitResize(width: Int, height: Int) {
        if (width <= 0 || height <= 0) return
        val event = LynxDetailEvent(sign, "canvasresize")
        event.addDetail("width", width)
        event.addDetail("height", height)
        event.addDetail("pixelRatio", (mView?.pixelRatio ?: 1f).toDouble())
        lynxContext.eventEmitter?.sendCustomEvent(event)
    }
}
