package org.lynxwebgpu.android.dawn

import android.view.Surface
import androidx.webgpu.CompositeAlphaMode
import androidx.webgpu.GPUAdapter
import androidx.webgpu.GPUBindGroup
import androidx.webgpu.GPUBindGroupLayout
import androidx.webgpu.GPUBuffer
import androidx.webgpu.GPUComputePipeline
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUExtent3D
import androidx.webgpu.GPUInstance
import androidx.webgpu.GPUPipelineLayout
import androidx.webgpu.GPUQuerySet
import androidx.webgpu.GPURenderBundle
import androidx.webgpu.GPURenderPipeline
import androidx.webgpu.GPUSampler
import androidx.webgpu.GPUShaderModule
import androidx.webgpu.GPUSurface
import androidx.webgpu.GPUSurfaceCapabilities
import androidx.webgpu.GPUSurfaceConfiguration
import androidx.webgpu.GPUSurfaceDescriptor
import androidx.webgpu.GPUSurfaceSourceAndroidNativeWindow
import androidx.webgpu.GPUSurfaceTexture
import androidx.webgpu.GPUTexture
import androidx.webgpu.GPUTextureDescriptor
import androidx.webgpu.GPUTextureView
import androidx.webgpu.PresentMode
import androidx.webgpu.SurfaceGetCurrentTextureStatus
import androidx.webgpu.TextureDimension
import androidx.webgpu.TextureUsage
import androidx.webgpu.helper.Util
import java.util.concurrent.atomic.AtomicBoolean
import org.lynxwebgpu.core.WGPUBackend
import org.lynxwebgpu.core.WGPUBufferUsage
import org.lynxwebgpu.core.WGPUCanvasAlphaMode
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUQueryType
import org.lynxwebgpu.core.WGPUTextureFormat
import org.lynxwebgpu.core.WGPUTextureUsage

// Kotlin wrappers around the bindings' objects.
//
// The engine's registry holds these (inside its own metadata wrappers) and hands them back to the
// verbs. Each wrapper owns one native reference. On iOS that reference is dropped in `deinit`, when the
// registry lets go; the bindings have no finalizer, so here it is dropped in `release()`, which the
// engine calls exactly once — a lifetime model where leaving the registry (destroy/reset) kills the
// Dawn object with it, the same as on iOS.

/**
 * One native reference, dropped once.
 *
 * The bindings' `close()` is a bare `wgpuXRelease` with no guard of its own: closing a wrapper twice
 * releases the reference twice, and using it after the close hands Dawn a pointer that may already be
 * freed. Both ends are closed off here — `release()` is idempotent, and the native object is handed
 * out only while the reference is still held ([live]), so a stale use becomes a `WGPUError` instead of
 * a crash in native code.
 */
internal abstract class DawnObject : WGPUBackend.Object {
    private val released = AtomicBoolean(false)

    /** Whether the native reference is gone — a completion callback checks it before touching the object. */
    val isReleased: Boolean get() = released.get()

    final override fun release() {
        if (released.compareAndSet(false, true)) releaseNative()
    }

    protected abstract fun releaseNative()

    protected fun <Native> live(native: Native, what: String): Native {
        if (released.get()) throw WGPUError.backend("the $what was used after it was released")
        return native
    }
}

internal class DawnBufferObject(
    private val native: GPUBuffer,
    val size: Long,
    val usage: WGPUBufferUsage,
) : DawnObject(), WGPUBackend.Buffer {
    val buffer: GPUBuffer get() = live(native, "GPUBuffer")

    /**
     * Whether it is actually mapped at the Dawn level (mappedAtCreation and `mapBufferForWrite`,
     * pending included).
     * The wire contract's mapping state is managed by the engine (`WGPUEngineBuffer.isMapped`).
     */
    var dawnMapped = false

    /**
     * Bumped at every `mapBufferForWrite` request and every `unmapBuffer` — a map callback carrying
     * an older value belongs to a mapping already aborted, and must not clear a newer one's `dawnMapped`.
     */
    var mapGeneration = 0

    override fun releaseNative() = native.close()
}

/**
 * A native texture reference shared by more than one holder — the stand-in for `wgpuTextureAddRef`.
 *
 * iOS hands a canvas-owned texture to a frame's wrapper by retaining it. The bindings expose no
 * AddRef: a `GPUTexture` wrapper is exactly the one reference it was created with. So when a canvas
 * and the frames it hands out must each keep the texture alive, the count is kept here and the native
 * reference is closed when the last holder lets go.
 */
internal class DawnSharedTexture(val texture: GPUTexture) {
    private var holders = 1

    @Synchronized
    fun retain(): Boolean {
        if (holders == 0) return false
        holders += 1
        return true
    }

    @Synchronized
    fun release() {
        if (holders == 0) return
        holders -= 1
        if (holders == 0) texture.close()
    }
}

internal class DawnTextureObject private constructor(
    private val native: GPUTexture,
    val format: WGPUTextureFormat,
    val width: Long,
    val height: Long,
    private val shared: DawnSharedTexture?,
) : DawnObject(), WGPUBackend.Texture {

    /** Wraps an already-owned reference (a creation return value, a surface's frame texture). */
    constructor(texture: GPUTexture, format: WGPUTextureFormat, width: Long, height: Long) :
        this(texture, format, width, height, null)

    /**
     * Shares someone else's reference (a canvas texture — the canvas keeps using it). The caller has
     * already retained `shared` on this wrapper's behalf; `release()` gives that hold back.
     */
    constructor(shared: DawnSharedTexture, format: WGPUTextureFormat, width: Long, height: Long) :
        this(shared.texture, format, width, height, shared)

    val texture: GPUTexture get() = live(native, "GPUTexture")

    override fun releaseNative() {
        if (shared != null) shared.release() else native.close()
    }
}

internal class DawnTextureViewObject(private val native: GPUTextureView) : DawnObject(), WGPUBackend.TextureView {
    val view: GPUTextureView get() = live(native, "GPUTextureView")
    override fun releaseNative() = native.close()
}

internal class DawnSamplerObject(private val native: GPUSampler) : DawnObject(), WGPUBackend.Sampler {
    val sampler: GPUSampler get() = live(native, "GPUSampler")
    override fun releaseNative() = native.close()
}

internal class DawnShaderModuleObject(private val native: GPUShaderModule) : DawnObject(), WGPUBackend.ShaderModule {
    val module: GPUShaderModule get() = live(native, "GPUShaderModule")
    override fun releaseNative() = native.close()
}

internal class DawnBindGroupLayoutObject(private val native: GPUBindGroupLayout) :
    DawnObject(), WGPUBackend.BindGroupLayout {
    val layout: GPUBindGroupLayout get() = live(native, "GPUBindGroupLayout")
    override fun releaseNative() = native.close()
}

internal class DawnPipelineLayoutObject(private val native: GPUPipelineLayout) :
    DawnObject(), WGPUBackend.PipelineLayout {
    val layout: GPUPipelineLayout get() = live(native, "GPUPipelineLayout")
    override fun releaseNative() = native.close()
}

internal class DawnBindGroupObject(private val native: GPUBindGroup) : DawnObject(), WGPUBackend.BindGroup {
    val group: GPUBindGroup get() = live(native, "GPUBindGroup")
    override fun releaseNative() = native.close()
}

internal class DawnRenderPipelineObject(private val native: GPURenderPipeline) :
    DawnObject(), WGPUBackend.RenderPipeline {
    val pipeline: GPURenderPipeline get() = live(native, "GPURenderPipeline")
    override fun releaseNative() = native.close()
}

internal class DawnComputePipelineObject(private val native: GPUComputePipeline) :
    DawnObject(), WGPUBackend.ComputePipeline {
    val pipeline: GPUComputePipeline get() = live(native, "GPUComputePipeline")
    override fun releaseNative() = native.close()
}

internal class DawnQuerySetObject(
    private val native: GPUQuerySet,
    val type: WGPUQueryType,
    val count: Long,
) : DawnObject(), WGPUBackend.QuerySet {
    val querySet: GPUQuerySet get() = live(native, "GPUQuerySet")
    override fun releaseNative() = native.close()
}

internal class DawnRenderBundleObject(private val native: GPURenderBundle) : DawnObject(), WGPUBackend.RenderBundle {
    val bundle: GPURenderBundle get() = live(native, "GPURenderBundle")
    override fun releaseNative() = native.close()
}

/**
 * A canvas surface — either on screen ([DawnWindowCanvas]) or offscreen ([DawnOffscreenCanvas]).
 *
 * The surface abstraction is a backend's own business (`docs/ARCHITECTURE.md` §3-1), and the runtime
 * boundary says "I hand you a platform surface and a size; you pick the surface type".
 *
 * Every member is called from a verb, and verbs run under the engine's lock — on the JS thread
 * (`configure`, `acquireTexture`, `present`) or the main thread (`updateSize`, `release`), never two at
 * once. So, unlike iOS's canvases, these carry no lock of their own.
 */
internal interface DawnCanvas : WGPUBackend.Surface {
    val identifier: String

    /** The drawable size in pixels (iOS: `size`). */
    val width: Long
    val height: Long
    val format: WGPUTextureFormat

    /**
     * Whether it is a surface with a swapchain that **can fall behind** — subject to in-flight
     * accounting (`WGPUFrameCoordinator`).
     */
    val pacesFrames: Boolean

    /** `usage` and `alphaMode` are the canvas configuration's — the same bundle asks the same of every backend. */
    fun configure(device: GPUDevice, format: WGPUTextureFormat, usage: WGPUTextureUsage, alphaMode: WGPUCanvasAlphaMode)

    fun updateSize(width: Long, height: Long, device: GPUDevice)

    /**
     * This frame's texture, wrapped for the engine to own — a new reference each frame on a window
     * surface, a share of the canvas-owned texture offscreen. Null when the surface has no texture to
     * give this frame.
     */
    fun acquireTexture(device: GPUDevice): DawnTextureObject?

    /** Puts the frame on screen. Offscreen is a no-op. */
    fun present()
}

/**
 * The offscreen canvas — the conformance suite's pixel channel (`attachOffscreenCanvas`/`readCanvasPixels`).
 *
 * `configure` creates the backing texture, and `getCurrentTexture` hands that texture out as a
 * frame-scoped handle.
 */
internal class DawnOffscreenCanvas(
    override val identifier: String,
    width: Long,
    height: Long,
) : DawnCanvas {
    override var width: Long = width
        private set
    override var height: Long = height
        private set
    override var format: WGPUTextureFormat = WGPUTextureFormat.Rgba8unorm
        private set
    private var usage: WGPUTextureUsage = WGPUTextureUsage.RenderAttachment

    /**
     * The backing texture. A frame handed out by `acquireTexture` holds its own share, so replacing it
     * here never pulls a texture out from under a frame still in use.
     */
    var texture: DawnSharedTexture? = null
        private set
    override val pacesFrames: Boolean get() = false

    override fun release() = releaseTexture()

    override fun configure(
        device: GPUDevice, format: WGPUTextureFormat, usage: WGPUTextureUsage, alphaMode: WGPUCanvasAlphaMode,
    ) {
        this.format = format
        this.usage = usage
        remakeTexture(device)
    }

    /**
     * A size change — if it is already configured, the backing texture is recreated at the new size
     * (the `resize-canvas` check's contract).
     */
    override fun updateSize(width: Long, height: Long, device: GPUDevice) {
        if (width == this.width && height == this.height) return
        this.width = width
        this.height = height
        if (texture == null) return
        try {
            remakeTexture(device)
        } catch (_: WGPUError) {
            // An unusable size keeps the previous texture; the next configure or resize tries again.
        }
    }

    override fun acquireTexture(device: GPUDevice): DawnTextureObject {
        val texture = texture
        if (texture == null || !texture.retain()) {
            throw WGPUError.validation("canvas '$identifier' is not configured yet")
        }
        return DawnTextureObject(texture, format, width, height)
    }

    override fun present() {}

    private fun remakeTexture(device: GPUDevice) {
        val dimensions = dawnTextureDimensions(width, height, "offscreen canvas '$identifier'")
        // The canvas usage (`STORAGE_BINDING`, `COPY_DST`, …) on top of what the harness always needs —
        // drawing into it and reading it back.
        val dawnUsage = TextureUsage.RenderAttachment or TextureUsage.CopySrc or TextureUsage.TextureBinding or
            dawnFlags(usage.rawValue, "usage")
        releaseTexture()
        val created = device.createTexture(
            GPUTextureDescriptor(
                usage = dawnUsage,
                size = GPUExtent3D(width = dimensions.width, height = dimensions.height, depthOrArrayLayers = 1),
                dimension = TextureDimension._2D,
                format = DawnEnum.textureFormat(format),
                mipLevelCount = 1,
                sampleCount = 1,
            )
        )
        if (dawnIsNull(created.handle)) {
            throw WGPUError.outOfMemory("failed to create the offscreen canvas texture")
        }
        texture = DawnSharedTexture(created)
    }

    private fun releaseTexture() {
        texture?.release()
        texture = null
    }
}

/**
 * The screen canvas — it wraps the `android.view.Surface` behind `<webgpu-canvas>` in a Dawn surface
 * (`WGPUSurfaceSourceAndroidNativeWindow`). **The element and the bridge know nothing of this**: only
 * the `Surface` comes across, and surface creation, configuration and present are all the runtime's
 * job. The counterpart of iOS's `DawnLayerCanvas`.
 *
 * **The actual `GPUSurface.configure` happens lazily, just before acquire** — a `configure()` and a
 * resize that arrive together cost one swapchain, and a canvas that is configured before layout has
 * given it a size is not configured at 0×0.
 *
 * ## Lifetime of the native window
 *
 * An Android `Surface` is destroyed whenever the app is backgrounded, so [release] is on the path of
 * ordinary use, not only teardown. It unconfigures and closes the Dawn surface, after which this
 * object never touches the window again. That alone does not free the window, though: Dawn only
 * *queues* the `VkSwapchainKHR` and `VkSurfaceKHR` for deletion (`SwapChainVk.cpp`,
 * `DetachFromSurfaceImpl`), and while they exist a new surface on the same window is refused — a
 * refusal Dawn turns into device loss. Driving that deletion to completion needs the device and the
 * queue, so it is the backend's half of the job: [onReleased] (`DawnBackend.settleReleasedSurface`).
 *
 * @param onReleased called at the end of [release]; returns once Dawn has let go of the window.
 */
internal class DawnWindowCanvas(
    override val identifier: String,
    platformSurface: Surface,
    width: Long,
    height: Long,
    instance: GPUInstance,
    adapter: GPUAdapter,
    fallbackFormat: WGPUTextureFormat,
    private val onReleased: () -> Unit,
) : DawnCanvas {
    /** Null once released. */
    private var surface: GPUSurface?

    /** What this surface can be configured with, measured once at creation (Dawn caches the same answer). */
    private val capabilities: GPUSurfaceCapabilities
    private var desiredWidth = width
    private var desiredHeight = height
    private var desiredFormat: WGPUTextureFormat
    private var desiredUsage: WGPUTextureUsage = WGPUTextureUsage.RenderAttachment
    private var desiredAlphaMode: WGPUCanvasAlphaMode = WGPUCanvasAlphaMode.Opaque
    private var needsConfigure = true

    /** Whether `GPUSurface.configure` has been called — `unconfigure` on a surface that never was is a Dawn error. */
    private var isConfigured = false
    override val pacesFrames: Boolean get() = true

    init {
        if (!platformSurface.isValid) {
            throw WGPUError.backend("canvas '$identifier': the android.view.Surface is no longer valid")
        }
        // **A known leak, not a choice: one `ANativeWindow` reference per surface built here.**
        // `windowFromSurface` is `ANativeWindow_fromSurface`, which takes a reference on the window, and
        // the bindings have no counterpart for `ANativeWindow_release` — the reference is never given
        // back (Vulkan holds its own while the surface lives, so ours is purely surplus). Plugging it
        // takes one JNI call of our own, `ANativeWindow_release(window)` after the surface is closed,
        // which needs a native build this module does not have yet.
        val window = Util.windowFromSurface(platformSurface)
        if (window == 0L) {
            throw WGPUError.backend("canvas '$identifier': the android.view.Surface has no native window")
        }
        val created = instance.createSurface(
            GPUSurfaceDescriptor(surfaceSourceAndroidNativeWindow = GPUSurfaceSourceAndroidNativeWindow(window))
        )
        if (dawnIsNull(created.handle)) {
            throw WGPUError.backend("creating the Dawn surface for canvas '$identifier' failed")
        }
        // Asked now, before the first configure — and treated as the test of whether this window can
        // be used at all. The query builds a temporary `VkSurfaceKHR` on the window, exactly what the
        // first configure will do; if Android refuses it here (the window is still connected to another
        // producer — `VK_ERROR_NATIVE_WINDOW_IN_USE_KHR`), the same refusal inside `configure` would be
        // raised on the device, and Dawn answers an internal error there with **device loss**. Failing
        // this one surface is the outcome that leaves everything else running.
        capabilities = try {
            created.getCapabilities(adapter)
        } catch (failure: Exception) {
            created.close()
            throw WGPUError.backend(
                "canvas '$identifier': Dawn cannot use this Surface — is its window still connected to " +
                    "another producer? (${failure.message ?: failure})"
            )
        }
        surface = created
        desiredFormat = preferredFormat ?: fallbackFormat
    }

    /**
     * The first format this surface supports that Core can name — what `getPreferredCanvasFormat()`
     * should answer.
     */
    val preferredFormat: WGPUTextureFormat?
        get() = capabilities.formats.asList().firstNotNullOfOrNull { DawnEnum.coreTextureFormat(it) }

    override val width: Long get() = desiredWidth
    override val height: Long get() = desiredHeight
    override val format: WGPUTextureFormat get() = desiredFormat

    override fun configure(
        device: GPUDevice, format: WGPUTextureFormat, usage: WGPUTextureUsage, alphaMode: WGPUCanvasAlphaMode,
    ) {
        desiredFormat = format
        desiredUsage = usage
        desiredAlphaMode = alphaMode
        needsConfigure = true
    }

    /** The alpha mode the canvas configuration asked for (`GPUCanvasConfiguration.alphaMode`). */
    val requestedAlphaMode: WGPUCanvasAlphaMode get() = desiredAlphaMode

    /**
     * The composite alpha mode the surface is **actually** configured with — an
     * `androidx.webgpu.CompositeAlphaMode` constant (`Opaque`, `Premultiplied`, `Unpremultiplied` or
     * `Inherit`).
     *
     * **A compromise forced by the platform, not a design choice.** Dawn rejects a configure whose alpha
     * mode the surface does not list, and leaves the surface unconfigured — and an Android Vulkan surface
     * commonly lists only `Inherit` (the emulator's does). Passing the canvas's `"opaque"` (the JS
     * default) straight through would black out every canvas on such a device. So the requested mode is
     * used when the surface has it, and the surface's first mode otherwise (what Dawn's `Auto` picks, and
     * what iOS's layer canvas always asks for).
     *
     * **What is given up:** the composite mode JS asked for may not be the one in effect, and the
     * surface cannot be made to honour it. Nothing visible is lost by it, though: with `Inherit`,
     * whether the canvas composites as opaque or blends with what is behind it is decided by the view
     * that owns the `Surface` (`TextureView.isOpaque`), and the bridge sets that view from the
     * requested mode (`WebGPUCanvasCompositing`, through `WebGPURuntime.canvasConfiguration`) —
     * nothing here can reach the view itself.
     */
    val appliedAlphaMode: Int
        get() {
            val requested = DawnEnum.alphaMode(desiredAlphaMode)
            if (capabilities.alphaModes.contains(requested)) return requested
            return capabilities.alphaModes.firstOrNull() ?: CompositeAlphaMode.Auto
        }

    /** The usages this surface can be configured with (`GPUSurface.getCapabilities`). */
    fun supportedUsage(): WGPUTextureUsage = WGPUTextureUsage(dawnUnsigned(capabilities.usages))

    override fun updateSize(width: Long, height: Long, device: GPUDevice) {
        if (width != desiredWidth || height != desiredHeight) {
            desiredWidth = width
            desiredHeight = height
            needsConfigure = true
        }
    }

    override fun acquireTexture(device: GPUDevice): DawnTextureObject? {
        val surface = surface
            ?: throw WGPUError.backend("the surface of canvas '$identifier' was already released")
        reconfigureIfNeeded(surface, device)

        var surfaceTexture = surface.getCurrentTexture()
        if (surfaceTexture.status == SurfaceGetCurrentTextureStatus.Outdated ||
            surfaceTexture.status == SurfaceGetCurrentTextureStatus.Lost
        ) {
            // The swapchain no longer matches the window (rotation, a resize the compositor made
            // first) — rebuild it with the current settings and ask **once** more. A window that is
            // really gone keeps answering Lost; that frame is skipped below instead of spinning here.
            closeIfPresent(surfaceTexture)
            needsConfigure = true
            reconfigureIfNeeded(surface, device)
            surfaceTexture = surface.getCurrentTexture()
        }

        return when (surfaceTexture.status) {
            SurfaceGetCurrentTextureStatus.SuccessOptimal,
            SurfaceGetCurrentTextureStatus.SuccessSuboptimal -> {
                val texture = surfaceTexture.texture
                if (dawnIsNull(texture.handle)) {
                    throw WGPUError.backend("canvas '$identifier': the surface reported success without a texture")
                }
                // Measured, not the configured values: when a configure was rejected (an unsupported
                // format, say) the swapchain of the configuration before it is what still answers.
                DawnTextureObject(
                    texture = texture,   // a surface texture comes out caller-owned every frame
                    format = DawnEnum.coreTextureFormat(texture.format) ?: desiredFormat,
                    width = dawnUnsigned(texture.width),
                    height = dawnUnsigned(texture.height),
                )
            }
            SurfaceGetCurrentTextureStatus.Timeout,
            SurfaceGetCurrentTextureStatus.Outdated,
            SurfaceGetCurrentTextureStatus.Lost -> {
                closeIfPresent(surfaceTexture)
                needsConfigure = true   // start the next frame from a fresh swapchain
                null
            }
            else -> {
                closeIfPresent(surfaceTexture)
                throw WGPUError.backend(
                    "could not obtain a surface texture for canvas '$identifier' (status ${surfaceTexture.status})"
                )
            }
        }
    }

    override fun present() {
        val surface = surface ?: return
        try {
            surface.present()
        } catch (_: Exception) {
            // The bindings turn a failed status into an exception. Dawn has already reported the
            // cause through the device's error callback, which is the channel the engine reads.
        }
    }

    override fun release() {
        val surface = surface ?: return
        this.surface = null
        if (isConfigured) {
            surface.unconfigure()
            isConfigured = false
        }
        surface.close()
        onReleased()
    }

    private fun reconfigureIfNeeded(surface: GPUSurface, device: GPUDevice) {
        if (!needsConfigure) return
        // Zero or over the cap is validation, not a wrapped size — before layout there is no size yet.
        val dimensions = dawnTextureDimensions(desiredWidth, desiredHeight, "canvas '$identifier'")
        surface.configure(
            GPUSurfaceConfiguration(
                device = device,
                width = dimensions.width,
                height = dimensions.height,
                format = DawnEnum.textureFormat(desiredFormat),
                usage = dawnFlags(desiredUsage.rawValue, "usage"),
                alphaMode = appliedAlphaMode,
                presentMode = PresentMode.Fifo,
            )
        )
        // Dawn tracks "configured" as client-side state: it holds after a rejected configure too.
        isConfigured = true
        needsConfigure = false
    }

    /** A failed acquire still hands back a wrapper — around a null handle, which must not be closed. */
    private fun closeIfPresent(surfaceTexture: GPUSurfaceTexture) {
        val texture = surfaceTexture.texture
        if (!dawnIsNull(texture.handle)) texture.close()
    }
}
