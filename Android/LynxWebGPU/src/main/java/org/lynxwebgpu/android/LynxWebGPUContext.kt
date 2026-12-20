package org.lynxwebgpu.android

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
    private val engine: WGPUBackendEngine,
) : WebGPURuntime by engine, AutoCloseable {

    constructor(frameCoordinator: WGPUFrameCoordinator = WGPUFrameCoordinator()) : this(build(frameCoordinator))

    /**
     * In-flight frame accounting — backend-independent policy (see `WGPUFrameCoordinator`). Exposed
     * so a host driving the frame ticker its own way can inspect it.
     */
    val frameCoordinator: WGPUFrameCoordinator get() = engine.frameCoordinator

    /** How many GPU objects are alive natively — growing every frame means a missing `destroy()`. */
    val liveObjectCount: Int get() = engine.liveObjectCount

    /**
     * How many shared textures (`importSharedTexture`) some handle of this runtime still holds — one
     * per key, however many handles imported it. Shared **within this runtime**: another runtime
     * that imports the same key has its own (`docs/ANDROID.md` §5-1).
     */
    val liveSharedTextureCount: Int get() = engine.liveSharedTextureCount

    /**
     * Discards every canvas surface, every GPU object and then the device itself — the end of the
     * runtime's life. Calling it again does nothing.
     *
     * `reset()` alone (what `LynxWebGPUHost.detach()` calls) keeps the device, so the same runtime can
     * serve the next page.
     *
     * **Whatever is called afterwards is turned away, not run.** The page this runtime served does not
     * stop the moment its view is destroyed — its JS thread goes on for a while and keeps sending
     * batches — so a closed runtime answers every one of them with an error and never reaches the
     * device. It waits for a batch that is running on another thread; nothing has to be arranged
     * around this call beyond the order `docs/ANDROID.md` §3-2 gives.
     *
     * All of it is the engine's (`WGPUBackendEngine.close`), under the lock that serializes everything
     * else.
     */
    override fun close() = engine.close()

    private companion object {
        fun build(frameCoordinator: WGPUFrameCoordinator): WGPUBackendEngine {
            WGPUAndroidLog.install()
            val backend = DawnBackend()
            val engine = WGPUBackendEngine(
                backend = backend,
                frameCoordinator = frameCoordinator,
                imageDecoder = WGPUAndroidImageDecoder,
            )
            val info = backend.adapterInfo()
            WGPULog.device.info("WebGPU context started — ${info["name"] ?: info["backend"] ?: "Dawn"}")
            return engine
        }
    }
}
