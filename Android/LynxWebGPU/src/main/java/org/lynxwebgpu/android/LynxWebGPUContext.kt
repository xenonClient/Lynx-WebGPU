package org.lynxwebgpu.android

import java.util.concurrent.atomic.AtomicBoolean
import org.lynxwebgpu.android.dawn.DawnBackend
import org.lynxwebgpu.core.WGPUBackendEngine
import org.lynxwebgpu.core.WGPUFrameCoordinator
import org.lynxwebgpu.core.WGPULog
import org.lynxwebgpu.core.WebGPURuntime

/**
 * The `WebGPURuntime` this library ships — **Dawn** (through `androidx.webgpu`) mounted on the
 * shared engine (`WGPUBackendEngine`, orchestration).
 *
 * This type only builds and binds that pair; every `WebGPURuntime` member is the engine's. A host
 * app creates one and hands it to the Lynx bridge (`LynxWebGPUHost(context, runtime)`), or runs the
 * command stream straight from Kotlin without Lynx at all (which is how the conformance tests use
 * it).
 *
 * The Android counterpart of iOS's `LynxWebGPUContext` — there the default backend is Metal with
 * Dawn as an alternative; here Dawn is the only backend, which is why the engine on this platform
 * assumes a natively validating one (see `WGPUBackend`).
 *
 * **Threading** — serialization is the engine's responsibility (see `WGPUBackendEngine`).
 *
 * **Close it when the page is gone** ([close]) — the GPU device and everything made on it are native
 * and are not reclaimed by the garbage collector.
 *
 * @throws org.lynxwebgpu.android.dawn.DawnBootstrapError when no usable GPU adapter or device can be
 *   created — the app should treat that as "WebGPU is not available on this device".
 */
class LynxWebGPUContext private constructor(
    private val backend: DawnBackend,
    private val engine: WGPUBackendEngine,
) : WebGPURuntime by engine, AutoCloseable {

    private constructor(parts: Pair<DawnBackend, WGPUBackendEngine>) : this(parts.first, parts.second)

    constructor(frameCoordinator: WGPUFrameCoordinator = WGPUFrameCoordinator()) : this(build(frameCoordinator))

    /**
     * In-flight frame accounting — backend-independent policy (see `WGPUFrameCoordinator`). Exposed
     * so a host driving the frame ticker its own way can inspect it.
     */
    val frameCoordinator: WGPUFrameCoordinator get() = engine.frameCoordinator

    /** How many GPU objects are alive natively — growing every frame means a missing `destroy()`. */
    val liveObjectCount: Int get() = engine.liveObjectCount

    private val closed = AtomicBoolean(false)

    /**
     * Discards every canvas surface, every GPU object and then the device itself. The runtime must not
     * be used afterwards. Calling it again does nothing.
     *
     * `reset()` alone (what `LynxWebGPUHost.detach()` calls) keeps the device, so the same runtime can
     * serve the next page; this is the end of the runtime's life.
     *
     * **The canvases go first.** `reset()` deliberately leaves them alone — a canvas belongs to the UI
     * tree, not to the page's GPU objects — so a surface the engine still holds would never get its
     * `release()` once the device under it is gone: its swapchain and its hold on the native window
     * would simply be abandoned. Elements normally detach themselves before this is called (the view
     * is destroyed first); this covers the ones that have not, and an offscreen canvas has no element
     * to do it at all.
     */
    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        for (identifier in engine.registeredSurfaceIdentifiers) engine.detachCanvas(identifier)
        engine.reset()
        backend.close()
    }

    private companion object {
        fun build(frameCoordinator: WGPUFrameCoordinator): Pair<DawnBackend, WGPUBackendEngine> {
            WGPUAndroidLog.install()
            val backend = DawnBackend()
            val engine = WGPUBackendEngine(
                backend = backend,
                frameCoordinator = frameCoordinator,
                imageDecoder = WGPUAndroidImageDecoder,
            )
            val info = backend.adapterInfo()
            WGPULog.device.info("WebGPU context started — ${info["name"] ?: info["backend"] ?: "Dawn"}")
            return backend to engine
        }
    }
}
