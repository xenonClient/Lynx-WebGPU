package org.lynxwebgpu.core

/**
 * The **far side** of the command stream — whatever receives commands and drives the GPU.
 *
 * ## Why an interface
 *
 * The command stream (`docs/COMMAND-STREAM.md`) is pure data. An array of `{op: …}` goes in and
 * `{ok, errors, canvases, errorScopes}` comes out — what runs in between is not part of the contract.
 * That is what makes the implementation swappable, and this interface is that seam. The bridge sees
 * only this interface; **the JS bundle is the same one iOS runs**, and preserving that property is
 * the reason this boundary exists.
 *
 * The Kotlin counterpart of iOS's `WebGPURuntime` protocol
 * (`iOS/Sources/LynxWebGPUCore/WebGPURuntime.swift`). The members match one for one except around
 * canvases, where the platforms differ — see the "Canvas" section below.
 *
 * ## Threading and lifetime contract
 *
 * What an implementation must honour — things that live only in prose and no compiler catches, so
 * they are pinned down here (the same content as `docs/COMMAND-STREAM.md` §5-1).
 *
 * - `execute` is called on Lynx's **JS background thread**. The implementation owns serialization.
 * - `attachCanvas`, `setCanvasSurface`, `releaseCanvasSurface` and `resizeCanvas` come from the
 *   **main thread** (view callbacks).
 * - `detachCanvas` can come from **any thread** — the element's teardown calls it. Protect the
 *   surface registry with a lock (it can be entered concurrently with execute).
 * - `reset` comes from the main thread (page exit, hot reload) and can race with execute.
 * - The completion callbacks of `readBuffer`, `decodeImage` and `importSharedTexture` may be called
 *   **from any thread, even synchronously** — for already-finished work, arriving immediately on the
 *   calling thread is not a contract violation. Callers are written to handle that.
 * - `isReadyForNextFrame` and `processEvents` are called every tick on the main thread (the frame
 *   ticker) — they must be cheap and non-blocking. **They are called concurrently with `execute`** —
 *   if the backend API is not thread-safe (Dawn is not), the implementation must serialize them under
 *   the same lock as execute. The way to honour both requirements (non-blocking and serialized) is to
 *   **only try the lock**: if it is held, skip the pump for that tick. Waiting instead ties the main
 *   thread to a whole batch encode and the UI hitches.
 *
 * ## Asynchronous error delivery
 *
 * Errors caught inside a batch come back in that batch's `errors` (or `errorScopes` for scoped ones).
 * **Failures that surface after the batch** (GPU execution failure, Dawn's uncaptured error) have no
 * callback channel — they are collected and **ride out in the next batch result's `errors`.**
 * `WGPUDeferredErrorQueue` is that place.
 */
interface WebGPURuntime {

    // --- Command stream ----------------------------------------------------------------------

    /**
     * Runs one batch.
     *
     * @param payload `{"commands": [{op: …}, …], "present": Boolean}`. `present: false` means an
     *   internal submit from the **middle** of a frame — commit, but defer the present and
     *   frame-scoped handle expiry to the real frame submit to come.
     * @return `{"ok", "commandCount", "objects"}` always, plus `{"errors", "canvases", "errorScopes"}`
     *   only when non-empty. It goes straight back to JS — the shape is fixed by
     *   `docs/COMMAND-STREAM.md` §2, and assembly must go through `WGPUBatchResult` (so key spelling
     *   and omission rules are not re-derived per backend).
     */
    fun execute(payload: Map<String, Any?>): Map<String, Any?>

    // --- Queries -----------------------------------------------------------------------------

    /**
     * Adapter info, limits and features used by `navigator.gpu.requestAdapter()`. Keys must use
     * **the spec spelling exactly** — web libraries read them by those names.
     */
    fun adapterInfo(): Map<String, Any?>

    /** `GPUShaderModule.getCompilationInfo()`. */
    fun shaderCompilationInfo(handle: Long): Map<String, Any?>

    /** The canvas's current pixel size and format (`{ok, width, height, format}`). */
    fun canvasInfo(identifier: String): Map<String, Any?>

    // --- Asynchronous ------------------------------------------------------------------------

    /**
     * `GPUBuffer.mapAsync` + `getMappedRange` — returns the contents once prior GPU work finishes.
     * A `MAP_WRITE` buffer is mapped **for writing** (`mapAsync(GPUMapMode.WRITE)` — the spec forbids
     * `MAP_READ | MAP_WRITE`, so usage decides the mode): the bytes written come back in the
     * `unmapBuffer` command's `offset` + `data` (`docs/COMMAND-STREAM.md` §4-3).
     */
    fun readBuffer(handle: Long, offset: Long, size: Long?, completion: (Map<String, Any?>) -> Unit)

    /**
     * `createImageBitmap()` — decodes an image and registers it under a **JS-issued handle**.
     *
     * @param data image bytes. When null, `name` is resolved through `provider`.
     */
    fun decodeImage(
        handle: Long,
        data: ByteArray?,
        name: String?,
        options: WGPUImageDecodeOptions,
        provider: WGPUAssetProvider?,
        completion: (Map<String, Any?>) -> Unit,
    )

    /**
     * `importSharedTexture()` — registers a **shared texture** under a JS-issued handle.
     *
     * The image is decoded and uploaded once per (device, `request.key`) and the same GPU texture is
     * handed to every request on that device that asks for the key (see `WGPUSharedTextureRequest`
     * for the key contract). The texture is `rgba8unorm`, alpha **premultiplied**, usage
     * `TEXTURE_BINDING | COPY_SRC`, and **read-only** — writes to it are rejected.
     *
     * The handle owns only its own reference: `destroy` and `reset` (`device.destroy()`) release it,
     * and the texture lives on while another handle still holds it.
     *
     * `request.name` goes through `provider` on **every** call, cache hit or not — the provider's
     * access scope must hold for a texture that is already there.
     *
     * A runtime without shared textures answers `unsupported`, which is what this default does. The
     * runtime this library ships has them (`WGPUBackendEngine.importSharedTexture` — where "per
     * device" means per runtime on Android, and why).
     *
     * @param completion `{"ok": true, "width": Int, "height": Int, "format": String}` or
     *   `{"ok": false, "errors": [...]}` — exactly once.
     */
    fun importSharedTexture(
        handle: Long,
        request: WGPUSharedTextureRequest,
        provider: WGPUAssetProvider?,
        completion: (Map<String, Any?>) -> Unit,
    ) {
        completion(
            WGPUAssetLoading.failure(
                WGPUError.unsupported(
                    "this runtime has no shared textures (importSharedTexture) — load the image with " +
                        "createImageBitmap and copyExternalImageToTexture instead"
                )
            )
        )
    }

    // --- Canvas ------------------------------------------------------------------------------
    //
    // iOS has one call here (`attachCanvas(identifier:layer:)`), because there the element owns its
    // layer for as long as it exists. On Android the element and its platform surface have separate
    // lifetimes: a view's `Surface` appears a frame or two **after** the element does, and is destroyed
    // and recreated every time the app is backgrounded. JS meanwhile calls `configure()` once, as soon
    // as the page mounts. So the canvas (the name JS addresses, and its configuration) and the surface
    // under it are attached separately.

    /**
     * The `<webgpu-canvas>` element with this `canvas-id` exists. JS names it with
     * `configure({canvas: identifier})` from here on, **whether or not a surface is under it yet**: a
     * `configureCanvas` that arrives first is remembered and applied when the surface comes, and
     * `canvasInfo` reports a 0×0 size until then (a size a frame loop already has to skip).
     *
     * A canvas with no surface is **left out of a batch result's `canvases`** rather than reported
     * as 0×0: the JS shim caches whatever size a batch result carries, zero included, and a scene
     * that skips zero-sized frames would then never draw again — nothing it does would refresh the
     * cache. `canvasInfo` may say 0×0 because the shim does not cache that answer and asks again.
     *
     * Idempotent — attaching an identifier that is already attached changes nothing.
     */
    fun attachCanvas(identifier: String)

    /**
     * Puts a platform surface under an attached canvas, replacing the one before it and **keeping the
     * configuration JS applied** (`configure()`'s format, usage, alpha mode).
     *
     * `surface` is an **opaque platform handle** — on Android an `android.view.Surface`, typed `Any`
     * because this module cannot name it (iOS's Core names `CAMetalLayer` for the same job). The
     * element only hands it over; what kind of GPU surface to build on it is the runtime's call.
     *
     * @param width,height the surface's size in pixels.
     */
    fun setCanvasSurface(identifier: String, surface: Any, width: Long, height: Long)

    /**
     * The platform surface under a canvas is going away (the app went to the background, the view
     * left the window) — the runtime must stop using it **before this call returns**, because the
     * platform frees it right after. The canvas itself stays attached with its configuration, and
     * `getCurrentTexture` fails cleanly until [setCanvasSurface] brings the next surface.
     *
     * **This call may block.** Letting go of a window can mean waiting for the GPU work in flight on
     * it: the Dawn runtime does (a few milliseconds measured on the emulator, capped at two seconds),
     * and the caller is usually the main thread. Call it where the platform takes the surface away,
     * never per frame.
     */
    fun releaseCanvasSurface(identifier: String)

    /**
     * Attaches a surface that draws without a screen.
     *
     * This is the conformance suite's **channel for reading render results as pixels** (paired with
     * [readCanvasPixels]). Two runtimes must be mechanically checkable for drawing the same picture
     * in an environment with no display.
     */
    fun attachOffscreenCanvas(identifier: String, width: Long, height: Long)

    /** Updates the drawable size in pixels. Called from the **main thread** when layout changes. */
    fun resizeCanvas(identifier: String, width: Long, height: Long)

    /** The element is gone — forgets the canvas, its surface and its configuration. */
    fun detachCanvas(identifier: String)

    /**
     * What JS last passed to `configure()` for this canvas — null before the first `configure()`, and
     * for a canvas this runtime does not know (or has forgotten, after [detachCanvas]).
     *
     * **It is how a configuration reaches what the runtime cannot touch.** iOS's runtime is handed
     * the `CAMetalLayer` that composites the canvas, and sets `isOpaque` on it from the alpha mode
     * itself. Here the runtime is handed only a `Surface` — the producer end — while whether the
     * content blends with what is behind it is decided by the view that consumes it
     * (`TextureView.isOpaque`), which belongs to the element. So the element reads the alpha mode
     * here, when it attaches (a `configure()` that outran the element is already waiting), and again
     * whenever [setCanvasConfigurationListener] says it changed.
     *
     * Called from the main thread, so it must not wait for a batch to finish.
     *
     * The default answers null — a runtime without it leaves every canvas composited as opaque, which
     * is the platform view's default and what `alphaMode` defaults to.
     */
    fun canvasConfiguration(identifier: String): WGPUCanvasConfiguration? = null

    /**
     * Has [listener] told of every `configure()` — after the configuration is stored, so
     * [canvasConfiguration] already answers with it. Every call, not only those that change
     * something; the listener compares if it needs to.
     *
     * The listener runs **on the thread running the batch (Lynx's JS thread), in the middle of it** —
     * hand the work to your own thread and return. The element's view, for one, can only be changed
     * on the main thread.
     *
     * **Only `configure()` is reported — a configuration going away is not.** `unconfigure()` never
     * leaves JS (there is no command for it), and [reset] (page exit, `device.destroy()`) forgets every
     * configuration without a word. Neither clears the frame on screen either (`docs/WEBGPU-API.md`
     * §2), so a view that kept compositing the way that frame was drawn is right: turning an overlay
     * opaque there would black out its transparent area for as long as the frame stays — the very
     * symptom this channel exists to fix. iOS behaves the same (its layer's `isOpaque` changes only at
     * configure). The view takes the next configuration when JS configures again; an element that
     * attaches after a reset reads null from [canvasConfiguration] and starts opaque, the default.
     *
     * One listener at a time: setting another replaces it, null removes it. The default does nothing —
     * a runtime without it never calls the listener (see [canvasConfiguration] for what that costs).
     */
    fun setCanvasConfigurationListener(listener: WGPUCanvasConfigurationListener?) {}

    /** Reads an offscreen surface's pixels **in the configured format**. GPU work must have finished. */
    fun readCanvasPixels(identifier: String): WGPUPixelReadback

    // --- Frames ------------------------------------------------------------------------------

    /**
     * Whether every registered surface can take a new frame.
     *
     * The frame ticker consults this and skips a tick when saturated — if JS builds a frame while the
     * GPU is behind, acquiring a surface texture stalls **the entire JS thread**.
     */
    val isReadyForNextFrame: Boolean

    /**
     * Asynchronous completion pump — the seat for backends that require explicit event processing
     * (Dawn's `processEvents`).
     *
     * The frame ticker calls it every display period **even when skipping the tick** — on a runtime
     * whose completions come from the pump, clearing saturation depends on the pump itself, and
     * `mapAsync`-style completions must not starve while JS is idle.
     *
     * Never depend on this call for correctness — it narrows the latency bound while a frame loop
     * runs. Completions must still arrive in a configuration with no ticker (an app that never starts
     * the frame loop), so a runtime that needs pumping must have its own waiting mechanism.
     */
    fun processEvents() {}

    // --- Lifetime ----------------------------------------------------------------------------

    /** Discards every GPU object (page exit, hot reload). */
    fun reset()
}

/** Told of each `configure()` — see [WebGPURuntime.setCanvasConfigurationListener]. */
fun interface WGPUCanvasConfigurationListener {
    fun canvasConfigured(identifier: String, configuration: WGPUCanvasConfiguration)
}

/** Convenience — passes a command array straight through (test harnesses, native-only use). */
fun WebGPURuntime.execute(commands: List<Map<String, Any?>>, present: Boolean = true): Map<String, Any?> =
    execute(mapOf("commands" to commands, "present" to present))
