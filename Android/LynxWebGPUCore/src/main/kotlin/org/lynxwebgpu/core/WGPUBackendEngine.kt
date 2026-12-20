package org.lynxwebgpu.core

import java.util.Collections
import java.util.IdentityHashMap
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * The command-stream orchestration engine — the **backend-independent implementation** of `WebGPURuntime`.
 *
 * It interprets one frame's worth of commands from JS and turns them into `WGPUBackend` verb calls.
 * Whatever the backend, **the wire contract is discharged here exactly once**:
 *
 * - the batch loop, decoding and dispatch (an exhaustive `when` — a missing op is a compile error);
 * - error collection (never killing the frame), error scopes, deferred GPU errors, response
 *   assembly (`WGPUBatchResult`);
 * - frame lifetime: expiring surface-texture handles at present, in-flight accounting (`WGPUFrameCoordinator`);
 * - the mapping gate (no queue use of a buffer during mapAsync);
 * - draw-state shadowing (bind groups, vertex buffers) — binding invalidation at bundle boundaries lives here;
 * - serialization: `execute` (JS thread), `processEvents` (main tick), the canvas calls (main thread)
 *   and `readBuffer` registration all run under one execution lock — the discharge point of the
 *   pump-concurrency contract (`docs/COMMAND-STREAM.md` §5-1).
 *
 * The backend is left only with calling its own GPU API on values already decoded and resolved
 * (see `WGPUBackend`). This layer was raised after duplicated orchestration in the Dawn prototype
 * turned into real defects — pump races, present order, scope drains.
 *
 * The Kotlin counterpart of iOS's `WGPUBackendEngine`
 * (`iOS/Sources/LynxWebGPUCore/WGPUBackendEngine.swift`). Function names, state names and error text
 * are kept the same so the two can be read side by side when an op is added. Six things differ:
 *
 * ## 1. It assumes a backend that validates natively
 *
 * iOS's engine also carries every spec check a permissive GPU API (Metal) needs, and switches them
 * off on a backend with a complete WebGPU validator. Android has one backend, Dawn, so **only that
 * switched-off path is here**: range, alignment, usage and completeness rules are the backend
 * validator's, reported through `drainImmediateDiagnostics`. Render bundles are likewise native only
 * (there is no record/replay path). The constructor checks both as preconditions — on a backend
 * without them this engine would pass bad values straight to the GPU.
 *
 * What stays is **minimal exception handling**: handle lookup, the wire mapping state, pass state
 * guards, the shared-texture write ban, and the guards on values this engine does arithmetic with
 * (negative, beyond 32 bits, overflowing a product). Those matter more on the JVM, not less — where
 * Swift traps, a `Long` wraps silently. Wire integers are within ±(2^53 − 1) (`WGPUValueReader`), so
 * a single addition or subtraction of two of them cannot overflow; every multiplication is checked.
 *
 * ## 2. Backend objects are released explicitly
 *
 * iOS drops a backend reference when the registry lets go of its wrapper (ARC). The JVM bindings
 * have no finalizer, so the engine calls `release()` — **exactly once per object, and never while
 * the running batch can still hand that object to a verb.** A `destroy`ed pipeline is still the
 * current pipeline of the open pass, a destroyed bind group is still bound, and behind JNI a dead
 * pointer is a process death rather than a validation error. So everything discarded is collected
 * (`discard`) and released together once the batch has made its last backend call
 * (`releaseDiscarded`).
 *
 * ## 3. A canvas outlives its surface
 *
 * See the canvas section: the canvas (the name JS addresses, and its configuration) is attached
 * separately from the platform surface under it, which comes late and goes away whenever the app is
 * backgrounded.
 *
 * ## 4. Nothing thrown leaves `execute`
 *
 * Swift's verbs either `throw` a `WGPUError` or cannot fail. On the JVM any call can throw anything,
 * so a command that raises something else (an `IllegalStateException` out of JNI, say) is recorded
 * as a `backend` error and the batch carries on, and the calls that have no command to attach to are
 * guarded one by one. Outside a batch — the canvas calls and the pump, which return nothing — a
 * failure goes to the deferred queue and rides out in the next batch's `errors`.
 *
 * ## 5. It has an end
 *
 * The backend's device is native and has to be closed, and a closed binding object is a dead pointer.
 * So the engine has a last state (`close()`), entered under the execution lock, after which no entry
 * reaches the backend — a page being torn down keeps calling for a while. On iOS a queued batch
 * simply keeps the backend alive.
 *
 * ## 6. Shared textures are shared inside one engine
 *
 * iOS's engine only registers a shared texture (`registerSharedTexture`); the cache behind
 * `importSharedTexture` is its Metal runtime's, process-wide, one texture per (device, key). Here a
 * runtime owns its device and nothing reaches that device except through this engine's lock, so the
 * table is the engine's own and a key is shared between the handles of one runtime — see the
 * `importSharedTexture` section.
 *
 * @param frameCoordinator In-flight frame accounting — present timing and saturation.
 *   Backend-independent policy, so the engine drives it.
 * @param imageDecoder What expands encoded images for `decodeImage` and `importSharedTexture` (iOS
 *   calls ImageIO directly; this module cannot see a platform decoder). Without one, both answer
 *   `unsupported`.
 * @param backgroundExecutor Where images are decoded — anything but the calling thread.
 * @throws IllegalArgumentException when the backend does not validate natively or has no native
 *   render bundles.
 */
class WGPUBackendEngine(
    val backend: WGPUBackend,
    val frameCoordinator: WGPUFrameCoordinator = WGPUFrameCoordinator(),
    private val imageDecoder: WGPUImageDecoding? = null,
    private val backgroundExecutor: Executor = defaultBackgroundExecutor,
) : WebGPURuntime {

    private val registry = WGPUObjectRegistry()

    /**
     * The execution serialization lock. **Reentrant** — on a backend where `readBuffer`'s completion
     * arrives synchronously during registration (work already finished), the completion wrapper
     * retakes the same lock.
     */
    private val executionLock = ReentrantLock()
    private val canvasLock = ReentrantLock()

    // --- Batch state — valid only for the lifetime of one batch -------------------------------

    private enum class PassState { Render, Compute }

    private var passState: PassState? = null

    /**
     * Debug groups opened on the current encoder / in the frame region. Only counted here — an
     * imbalance is the backend validator's to report (at End/Finish).
     */
    private var encoderDebugDepth = 0
    private var bufferDebugDepth = 0
    private var currentRenderPipeline: WGPUEngineRenderPipeline? = null
    private var currentComputePipeline: WGPUEngineComputePipeline? = null

    private class BoundGroup(val group: WGPUEngineBindGroup, val offsets: List<Long>)

    private val boundGroups = HashMap<Long, BoundGroup>()
    private val dirtyGroups = HashSet<Long>()

    /** `bytes` is the bound range from `offset` (`setIndexBuffer`'s `size`, or the rest of the buffer). */
    private class IndexBinding(
        val buffer: WGPUEngineBuffer,
        val offset: Long,
        val format: WGPUIndexFormat,
        val stride: Long,
        val bytes: Long,
    )

    private var indexBinding: IndexBinding? = null

    private class VertexBinding(val buffer: WGPUEngineBuffer, val offset: Long)

    /**
     * Vertex buffer bindings per slot. **They do not go straight to the backend**; they gather here
     * and go down right before a draw. That is what lets `resetPassBindings()` genuinely invalidate
     * bindings at a bundle boundary — a backend encoder has no "unbind", so invalidation can only
     * be expressed in shadow state.
     */
    private val vertexBindings = HashMap<Long, VertexBinding>()
    private val dirtyVertexSlots = HashSet<Long>()

    private class PassFormats(
        val color: List<WGPUTextureFormat>,
        val depthStencil: WGPUTextureFormat?,
        val sampleCount: Long,
    )

    /** The current render pass's attachment shape — set exactly while a render pass is open. */
    private var passFormats: PassFormats? = null

    private class PassSize(val width: Long, val height: Long)

    /** The current render pass's attachment extent (its first attachment's). */
    private var passSize: PassSize? = null

    /**
     * The limits the backend advertises (`adapterInfo()["limits"]`), read once under the execution
     * lock — the map is rebuilt on every call. A limit the backend leaves out falls back to the spec
     * default the caller names.
     */
    private val advertisedLimits: Map<*, *> by lazy(LazyThreadSafetyMode.NONE) {
        backend.adapterInfo()["limits"] as? Map<*, *> ?: emptyMap<Any?, Any?>()
    }

    /** A limit may arrive as an `Int`, a `Long` or a `Double`, depending on who built the map. */
    private fun limit(key: String, default: Long): Long {
        val value = advertisedLimits[key] as? Number ?: return default
        if (value is Double && !value.isFinite() || value is Float && !value.isFinite()) return default
        return value.toLong()
    }

    /** Whether the current render pass declared it **will not write** depth/stencil (`depthReadOnly`/`stencilReadOnly`). */
    private var passDepthReadOnly = false
    private var passStencilReadOnly = false
    private var passOcclusionQuerySet: WGPUEngineQuerySet? = null

    /** The open occlusion query index — what `endOcclusionQuery` closes. */
    private var openOcclusionQuery: Long? = null

    /** Occlusion query indices used in this pass. */
    private val usedOcclusionQueries = HashSet<Long>()

    private class FrameHandle(val handle: WGPUHandle, val canvas: String)

    /** The (handle, canvas id) pairs handed a surface texture this frame — subject to expiry and accounting at present. */
    private val acquiredFrames = ArrayList<FrameHandle>()

    /**
     * Canvases handed a surface texture **in this batch**. Used to tell a repeat acquisition within
     * one batch (same frame) from one across batches (a new frame) — see `getCurrentTexture`.
     */
    private val acquiredThisBatch = HashSet<String>()

    /**
     * Handles that become invalid once the frame ends (the surface texture and its views), each
     * tagged with its canvas — so reclaiming **one** canvas's failed frame (or a detach) does not
     * tear down another canvas's frame still in flight.
     */
    private val frameScopedHandles = ArrayList<FrameHandle>()

    /**
     * Canvases whose acquired surface texture has had **GPU work submitted** since acquisition — by a
     * mid-frame batch (`present: false`). Such a frame is drawn and owed a present, whatever the
     * closing batch happens to carry (see `finish`).
     */
    private val drawnCanvases = HashSet<String>()

    /**
     * Canvases this batch configured or acquired from — the batch result's `canvases` reports the
     * size of those that have a surface (`touchedCanvasReports`). (iOS keeps the surface here; a
     * canvas can be touched before it has one.)
     */
    private val touchedCanvases = LinkedHashSet<String>()
    private val errors = ArrayList<WGPUError>()

    /**
     * Report that a previous batch's GPU execution failed — filled by the completion callback
     * (arbitrary thread) and drained by the next batch (see `WGPUDeferredErrorQueue`). Failures of
     * calls that have nowhere to return an error (the canvas calls, the pump) land here too.
     */
    private val gpuFailures = WGPUDeferredErrorQueue()

    /** Open error scopes — all the rules live in `WGPUErrorScopeStack`. */
    private val errorScopes = WGPUErrorScopeStack()

    /** Results of scopes popped this batch (in pop order — matched 1:1 with the JS promise order). */
    private val poppedScopes = ArrayList<WGPUPoppedErrorScope>()

    // --- Release bookkeeping — spans batches, read and written only under `executionLock` -------

    /** Objects that left the registry (or a canvas) and still owe a `release()`, in discard order. */
    private val pendingReleases = ArrayList<Any>()

    /** The same objects by identity — what keeps one object from being queued, and released, twice. */
    private val pendingReleaseSet: MutableSet<Any> = Collections.newSetFromMap(IdentityHashMap())

    /** How many batches are running on this thread's lock (more than one only through re-entry). */
    private var batchDepth = 0

    // --- Lifetime — see `close()` -------------------------------------------------------------

    /**
     * The backend is closed: no verb may be called any more. Written under `executionLock`, and every
     * entry that could reach the backend reads it **there** — after whatever batch was running has
     * finished. (Volatile only for `attachCanvas`, which looks without that lock.)
     */
    @Volatile
    private var closed = false

    /** `close()` arrived from inside a running batch — it happens when that batch ends. Under `executionLock`. */
    private var closeRequested = false

    /** What every entry answers with once the engine is closed. */
    private fun closedError(): WGPUError =
        WGPUError.backend("the WebGPU runtime is closed — its device is gone and nothing runs on it any more")

    init {
        val capabilities = backend.capabilities
        require(capabilities.validatesNatively && capabilities.supportsNativeRenderBundles) {
            "WGPUBackendEngine needs a backend that validates natively and records render bundles " +
                "natively (validatesNatively = ${capabilities.validatesNatively}, " +
                "supportsNativeRenderBundles = ${capabilities.supportsNativeRenderBundles}) — this " +
                "engine carries neither the spec checks nor the bundle replay path such a backend " +
                "would rely on, and would pass unchecked values straight to the GPU"
        }
    }

    // --- WebGPURuntime: execution -------------------------------------------------------------

    /**
     * Runs one batch.
     *
     * iOS first copies the payload into native containers (`WGPUPayload`), because the host's
     * `NSDictionary` is a window onto memory the host may reuse. There is no such window here: Lynx
     * builds fresh Java containers for every call, so the payload is read as it is.
     */
    override fun execute(payload: Map<String, Any?>): Map<String, Any?> = executionLock.withLock {
        // A batch from a page that is going away, arriving after `close()` — see there.
        if (closed) return WGPUBatchResult.failure(listOf(closedError()))
        val reader = WGPUValueReader(payload)
        val commands = try {
            reader.requiredObjects("commands")
        } catch (error: WGPUError) {
            return WGPUBatchResult.failure(listOf(error))
        } catch (error: Exception) {
            return WGPUBatchResult.failure(listOf(WGPUError.validation(describe(error))))
        }
        try {
            run(commands, reader.bool("present", true))
        } catch (error: Exception) {
            // The last resort — every step of `run` already guards its own failures, so reaching this
            // means a guard is missing. The lock is released either way.
            WGPUBatchResult.failure(
                listOf(WGPUError.backend("the batch could not be finished — ${describe(error)}"))
            )
        } finally {
            // A `close()` that arrived from inside this batch: it has now made its last backend call.
            if (closeRequested && batchDepth == 0) shutDown()
        }
    }

    private fun run(commands: List<WGPUValueReader>, present: Boolean): Map<String, Any?> {
        val canvasReports: Map<String, WGPUCanvasReport>
        batchDepth += 1
        try {
            resetBatchState()

            // Flush the previous batch's GPU execution failures first — an open error scope catches them.
            for (failure in gpuFailures.drain()) record(failure)
            guarded { backend.beginBatch() }
            // What the backend's validator raised between batches (a resize, a readback, …) — filed with
            // the scopes open now, before this batch's first push/pop can move them.
            recordImmediateDiagnostics()

            for (index in commands.indices) {
                val command = commands[index]
                try {
                    perform(command)
                } catch (error: WGPUError) {
                    // Fill in the path and **carry everything else across unchanged** — dropping a field
                    // here (the line number, say) silently loses a clue a lower layer worked to attach.
                    record(error.at("commands[$index].${command.optionalString("op") ?: "?"}"))
                } catch (error: Exception) {
                    record(WGPUError.backend(describe(error), "commands[$index]"))
                }
                // Per command, not per batch: a native validator's error must meet the scopes **as they
                // were when this command ran**. Collected only at batch end, a `push → create → pop` in
                // one batch (the shim's `createRenderPipelineAsync`) resolves its scope clean while the
                // error leaks to the batch result (`WGPUBackend.drainImmediateDiagnostics`).
                recordImmediateDiagnostics()
            }

            // No commands but present means **the tick's closing batch** (the end of a frame-loop callback).
            guarded { finish(WGPUFrameBoundary(present, commands.size.toLong())) }

            // Diagnostics that only surface late (Dawn: encoder errors raised at Finish, pumped callbacks)
            // — collected after submit so this batch's GPU validation errors are included too. They meet
            // the scopes open at the end of the batch: no command-level moment is left to attribute them to.
            guarded { for (diagnostic in backend.collectBatchDiagnostics()) record(diagnostic) }

            canvasReports = touchedCanvasReports()
        } finally {
            // The batch has made its last backend call — what it discarded can go now.
            batchDepth -= 1
            releaseDiscarded()
        }

        // A cascading echo ("[Invalid X] is invalid due to a previous error") repeats a root error
        // downstream. When a root error is in this result too, the echoes are dropped from it — an
        // overlay showing the last error would otherwise always show the echo and hide the cause.
        // Scopes are not filtered: using an invalid object is a real validation error in the spec.
        if (errors.any { !backend.isCascadingEcho(it) }) {
            errors.removeAll { backend.isCascadingEcho(it) }
        }

        return WGPUBatchResult(
            commandCount = commands.size.toLong(),
            liveObjectCount = registry.count.toLong(),
            errors = errors.toList(),
            canvases = canvasReports,
            poppedScopes = poppedScopes.toList(),
        ).payload
    }

    /**
     * The measured size of every canvas this batch touched **that has a surface under it**.
     *
     * A canvas with no surface is **left out** rather than reported as 0×0, and that is not a
     * detail: the JS shim stores whatever size a batch response carries in its size cache, zero
     * included, and from then on answers `getSize()` from the cache. A scene that skips its frame
     * while the size is zero then never draws, so no later batch touches the canvas and nothing
     * ever corrects the cache — the surface arrives and the screen stays empty, with no error
     * anywhere. (`configure()` normally reaches here before the first surface exists, so this would
     * be the usual start, not a corner case.) Left out, the cache stays empty and the shim keeps
     * asking `canvasInfo`, which it deliberately does not cache while the answer is zero, until the
     * surface is there.
     *
     * For the same reason a surface whose measurement failed is left out too — the failure is
     * recorded, and no made-up size goes to JS.
     */
    private fun touchedCanvasReports(): Map<String, WGPUCanvasReport> {
        if (touchedCanvases.isEmpty()) return emptyMap()
        val reports = LinkedHashMap<String, WGPUCanvasReport>(touchedCanvases.size)
        for (identifier in touchedCanvases) {
            val surface = surfaceEntry(identifier)?.raw ?: continue
            guarded {
                val measured = backend.surfaceReport(surface)
                reports[identifier] = WGPUCanvasReport(measured.width, measured.height)
            }
        }
        return reports
    }

    /** Files one error with the innermost matching scope, or emits it in the batch result if there is none. */
    private fun record(error: WGPUError) {
        if (errorScopes.capture(error)) return
        errors.add(error)
    }

    /**
     * Files what the backend's own validator has already raised (`drainImmediateDiagnostics`) with
     * the scopes open **now**.
     */
    private fun recordImmediateDiagnostics() {
        guarded { for (diagnostic in backend.drainImmediateDiagnostics()) record(diagnostic) }
    }

    /**
     * Runs a step that has no command of its own to attach a failure to (batch setup, the frame
     * boundary, late diagnostics) and records what it throws instead of letting it out of `execute`.
     * On iOS these verbs cannot fail; on the JVM anything can.
     */
    private inline fun guarded(block: () -> Unit) {
        try {
            block()
        } catch (error: Exception) {
            record(wireError(error))
        }
    }

    /**
     * The same for the calls that arrive **outside** a batch and return nothing (the canvas calls,
     * the pump, `reset`): the failure waits in the deferred queue for the next batch's `errors`.
     */
    private inline fun reportingLater(block: () -> Unit) {
        try {
            block()
        } catch (error: Exception) {
            gpuFailures.report(wireError(error))
        }
    }

    /** A failure in the wire's terms — a `WGPUError` as it is, anything else as a `backend` error. */
    private fun wireError(error: Throwable): WGPUError = when (error) {
        is WGPUError -> error
        is OutOfMemoryError -> WGPUError.outOfMemory(describe(error))
        else -> WGPUError.backend(describe(error))
    }

    private fun describe(error: Throwable): String {
        val name = error.javaClass.simpleName.ifEmpty { error.javaClass.name }
        return error.message?.let { "$name: $it" } ?: name
    }

    private fun resetBatchState() {
        passState = null
        encoderDebugDepth = 0
        bufferDebugDepth = 0
        currentRenderPipeline = null
        currentComputePipeline = null
        boundGroups.clear()
        dirtyGroups.clear()
        indexBinding = null
        // Clear the vertex bindings too — the next `beginRenderPass`'s `resetPassBindings()` would
        // overwrite them anyway, but there is no reason to keep pointing at a `destroy`ed buffer.
        vertexBindings.clear()
        dirtyVertexSlots.clear()
        passFormats = null
        passSize = null
        passOcclusionQuerySet = null
        passDepthReadOnly = false
        passStencilReadOnly = false
        openOcclusionQuery = null
        usedOcclusionQueries.clear()
        touchedCanvases.clear()
        acquiredThisBatch.clear()
        errors.clear()
        poppedScopes.clear()
        // `errorScopes` is deliberately not cleared — it is device state and spans batches.
        // The same goes for `acquiredFrames` and `frameScopedHandles` — a frame's boundary is
        // **present**, not the batch, and one frame can be split across several (see finish() below).
        // `pendingReleases` is not batch state either: the end of the batch empties it.
    }

    /**
     * Finishes one batch.
     *
     * `present: false` means an internal submit from the **middle** of a frame — a batch the shim
     * flushed early to collect a `popErrorScope`/`mapAsync` result. Submit the GPU work (readback
     * waits on the completion) but **defer the present and frame-scoped handle expiry to the real
     * frame submit that follows.** Without deferring: if that batch produced GPU work from even a
     * single `writeBuffer`, the just-acquired surface texture is presented before anything is drawn
     * and its handle expires, so the following `beginRenderPass` is rejected outright with
     * "GPUTextureView does not exist" — Three.js's lazy pipeline creation (flush right after pop)
     * walked exactly this path.
     */
    private fun finish(boundary: WGPUFrameBoundary) {
        val present = boundary.presents
        // Each backend call here is guarded on its own: one that throws (none of them can on iOS)
        // must not take the submit, the accounting or the expiry below down with it.
        guarded { closePass() }
        // A group left open in the frame region is the backend validator's error to raise (at Finish).
        bufferDebugDepth = 0
        // A tick's closing batch must **put the surface texture out** even with no GPU work of its
        // own — passing over it for lack of submittable work freezes the screen with nothing said.
        //
        // Two shapes qualify. The empty present-only batch (`closesFrame`), and a present batch
        // whose commands produced no GPU work **while a mid-frame batch already drew the frame** —
        // `queue.submit()` inside the frame callback, then a `destroy()` or `createBindGroup` recorded
        // after it, so the tick's closing flush carries one bookkeeping command. Keying on "no
        // commands" alone dropped that drawn frame: no present, and the next acquisition reclaimed it
        // unseen (the screen stayed on the previous frame).
        //
        // What must **not** present is a batch that only acquired a surface texture and never drew on
        // it (a validation error before the first encoder, say) — putting that one out ships a blank
        // frame. `drawnCanvases` is what tells the two apart.
        val drawnFrameAwaitsPresent = present && acquiredFrames.any { it.canvas in drawnCanvases }
        if ((boundary.closesFrame || drawnFrameAwaitsPresent) &&
            !backend.hasPendingWork && acquiredFrames.isNotEmpty()
        ) {
            guarded { backend.ensureSubmittableWork() }
        }
        // With nothing to submit there is nothing to present. The acquired surface texture **stays as
        // it is** — this state may mean "the frame is still going", not "the frame failed" (Three.js's
        // lazy pipeline creation does exactly this), and releasing here would break the following
        // `beginRenderPass` with a "missing handle". A texture held this way is reclaimed by the
        // next frame's acquisition (see `getCurrentTexture`).
        if (!backend.hasPendingWork) return

        // A mid-frame submit draws on the acquired surface textures — remember that, so the closing
        // batch presents them even when it carries no GPU work itself (above).
        if (!present) {
            for (acquired in acquiredFrames) drawnCanvases.add(acquired.canvas)
        }

        // In-flight accounting — the frame ticker reads this count and skips a tick when saturated.
        // A batch that does not present is not a frame, so it is not counted.
        val presentedCanvases = if (present) uniquePresentedCanvases() else emptyList()
        val coordinator = frameCoordinator
        for (canvas in presentedCanvases) coordinator.noteCommitted(canvas)
        // The completion callback captures values (the queue and coordinator), not the engine.
        val failures = gpuFailures
        // Each committed frame is handed back exactly once — by the completion, or right here when
        // `submit` throws instead of submitting (a surface lost mid-present). A canvas left counted
        // would hold the frame ticker back for good, with nothing on screen to say why.
        val completed = AtomicBoolean(false)
        val noteCompleted = {
            if (completed.compareAndSet(false, true)) {
                for (canvas in presentedCanvases) coordinator.noteCompleted(canvas)
            }
        }
        try {
            backend.submit(present) { failure ->
                if (failure != null) failures.report(failure)
                noteCompleted()
            }
        } catch (error: Exception) {
            record(wireError(error))
            noteCompleted()
            // Whether the backend got as far as clearing its present targets is unknown — make sure.
            for (canvas in presentedCanvases) guarded { backend.discardAcquiredFrame(canvas) }
        }
        // The surface texture and its views become invalid **at present** (the moment the spec's
        // "Expire the current texture" fixes). Reclaiming at the end of every batch would let a
        // mid-frame submit erase that frame's swapchain handles and break the following
        // `beginRenderPass` with a "missing handle". (What the backend held to present was already
        // let go by `submit(present = true)`; the handles' own objects are released with the batch.)
        if (present && acquiredFrames.isNotEmpty()) expireFrame()
    }

    /**
     * The frame ended — expire the surface texture and view handles (the spec's
     * "Expire the current texture" in `GPUCanvasContext`).
     *
     * Factored out because a presented frame and **a frame that ended with nothing to submit** must
     * do the same thing. Fix only one and handles live forever on the other path.
     */
    private fun expireFrame() {
        for (entry in frameScopedHandles) discard(registry.remove(entry.handle))
        frameScopedHandles.clear()
        acquiredFrames.clear()
        drawnCanvases.clear()
    }

    /**
     * Expires **one canvas's** frame — the reclaim of a frame that will never be drawn (see
     * `getCurrentTexture`), a mid-frame `detachCanvas` and a surface going away land here. Scoped so
     * another canvas's in-flight frame keeps its swapchain handles.
     */
    private fun expireFrame(canvas: String) {
        for (entry in frameScopedHandles) {
            if (entry.canvas == canvas) discard(registry.remove(entry.handle))
        }
        frameScopedHandles.removeAll { it.canvas == canvas }
        acquiredFrames.removeAll { it.canvas == canvas }
        drawnCanvases.remove(canvas)
    }

    /**
     * Canvases handed a surface texture this frame (deduplicated — several acquisitions on one
     * surface are still one frame).
     */
    private fun uniquePresentedCanvases(): List<String> {
        val seen = HashSet<String>()
        val canvases = ArrayList<String>()
        for (acquired in acquiredFrames) {
            if (seen.add(acquired.canvas)) canvases.add(acquired.canvas)
        }
        return canvases
    }

    /**
     * Closes the open pass. An occlusion query or a debug group left open is the backend validator's
     * to report (at End); the engine only forgets its own bookkeeping.
     */
    private fun closePass() {
        if (passState == PassState.Render) {
            openOcclusionQuery = null
            usedOcclusionQueries.clear()
            passOcclusionQuerySet = null
            passFormats = null
            passSize = null
            passDepthReadOnly = false
            passStencilReadOnly = false
        }
        encoderDebugDepth = 0
        passState = null
        backend.endPass()
    }

    // --- Releasing ----------------------------------------------------------------------------

    /**
     * Queues an object that just left the registry (or a canvas) for release — **not released yet**:
     * the running batch may still hand it to the backend (see the class docs, §2).
     *
     * Takes whatever `registry.remove`/`insert` gave back, so null (nothing was there) is fine, and
     * so is an object with nothing native behind it (`WGPUImageBitmapObject`).
     */
    private fun discard(`object`: Any?) {
        if (`object` == null) return
        // A surface texture can sit under two handles (a repeat acquisition in one frame — see
        // `getCurrentTexture`). It goes when its last handle does.
        if (`object` is WGPUEngineTexture && `object`.isDrawable &&
            frameScopedHandles.any { registry.peek(it.handle) === `object` }
        ) {
            return
        }
        if (pendingReleaseSet.add(`object`)) pendingReleases.add(`object`)
    }

    /** Registers an object under a JS-issued handle; whatever the handle pointed at before is discarded. */
    private fun register(`object`: Any, handle: WGPUHandle) {
        discard(registry.insert(`object`, handle))
    }

    /**
     * Releases everything discarded so far. Called with the execution lock held, **after the last
     * backend call that could use those objects**: at the end of a batch, and before the lock is
     * given up on the paths that discard outside one (`reset`, the canvas calls, `decodeImage`).
     *
     * A no-op while a batch is running — reachable only when one of those paths is re-entered from
     * inside a batch (a host that calls `reset()` from a callback, say), where releasing on the spot
     * would pull objects out from under the open pass. The batch's own end releases them.
     */
    private fun releaseDiscarded() {
        if (batchDepth > 0 || pendingReleases.isEmpty()) return
        val doomed = ArrayList(pendingReleases)
        pendingReleases.clear()
        pendingReleaseSet.clear()
        for (`object` in doomed) release(`object`)
    }

    /** One release — a failure is logged and the rest carry on (a leak is better than a half-released batch). */
    private fun release(`object`: Any) {
        try {
            when (`object`) {
                is WGPUEngineObject -> `object`.release()
                is WGPUBackend.Object -> `object`.release()
            }
        } catch (error: Exception) {
            WGPULog.runtime.error("Releasing a ${`object`.javaClass.simpleName} failed — ${describe(error)}")
        }
    }

    // --- Command dispatch ---------------------------------------------------------------------

    /**
     * Decoding and the branch table are finished by `WGPUCommand` — what remains here is the
     * **exhaustive `when`** (an expression, with no `else`) that resolves decoded values into backend
     * verbs. Forget a case when adding an op and the compile breaks — a missing backend verb is
     * caught by `WGPUBackend`'s interface requirements.
     */
    private fun perform(command: WGPUValueReader) {
        dispatch(WGPUCommand.decode(command))
    }

    private fun dispatch(command: WGPUCommand): Unit = when (command) {
        // Resources
        is WGPUCommand.CreateBuffer -> createBuffer(command.command)
        is WGPUCommand.WriteBuffer -> writeBuffer(command.command)
        is WGPUCommand.UnmapBuffer -> unmapBuffer(command.command)
        is WGPUCommand.CreateTexture -> createTexture(command.command)
        is WGPUCommand.WriteTexture -> writeTexture(command.command)
        is WGPUCommand.CopyExternalImageToTexture -> copyExternalImageToTexture(command.command)
        is WGPUCommand.CreateTextureView -> createTextureView(command.command)
        is WGPUCommand.CreateSampler -> createSampler(command.command)
        is WGPUCommand.CreateShaderModule -> createShaderModule(command.command)
        is WGPUCommand.CreateBindGroupLayout -> createBindGroupLayout(command.command)
        is WGPUCommand.CreatePipelineLayout -> createPipelineLayout(command.command)
        is WGPUCommand.CreateBindGroup -> createBindGroup(command.command)
        is WGPUCommand.CreateQuerySet -> createQuerySet(command.command)
        is WGPUCommand.CreateRenderBundle -> createRenderBundle(command.command)
        is WGPUCommand.CreateRenderPipeline -> createRenderPipeline(command.command)
        is WGPUCommand.CreateComputePipeline -> createComputePipeline(command.command)
        is WGPUCommand.GetBindGroupLayout -> getBindGroupLayout(command.command)
        is WGPUCommand.Destroy -> discard(registry.remove(command.command.id))

        // Error scopes
        is WGPUCommand.PushErrorScope -> pushErrorScope(command.filter, command.decodeFailure)
        WGPUCommand.PopErrorScope -> popErrorScope()

        // Canvas
        is WGPUCommand.ConfigureCanvas -> configureCanvas(command.command)
        is WGPUCommand.GetCurrentTexture -> getCurrentTexture(command.command)

        // Render pass
        is WGPUCommand.BeginRenderPass -> beginRenderPass(command.command)
        is WGPUCommand.SetPipeline -> setPipeline(command.command)
        is WGPUCommand.SetBindGroup -> setBindGroup(command.command)
        is WGPUCommand.SetVertexBuffer -> setVertexBuffer(command.command)
        is WGPUCommand.SetIndexBuffer -> setIndexBuffer(command.command)
        is WGPUCommand.SetViewport -> {
            requireRenderPass()
            validateViewport(command.command)
            backend.setViewport(command.command)
        }
        is WGPUCommand.SetScissorRect -> {
            requireRenderPass()
            validateScissorRect(command.command)
            backend.setScissorRect(command.command)
        }
        is WGPUCommand.SetBlendConstant -> {
            requireRenderPass()
            backend.setBlendConstant(command.command.color)
        }
        is WGPUCommand.SetStencilReference -> {
            requireRenderPass()
            backend.setStencilReference(command.command.reference)
        }
        is WGPUCommand.Draw -> draw(command.command)
        is WGPUCommand.DrawIndexed -> drawIndexed(command.command)
        is WGPUCommand.DrawIndirect -> drawIndirect(command.command)
        is WGPUCommand.DrawIndexedIndirect -> drawIndexedIndirect(command.command)
        is WGPUCommand.ExecuteBundles -> executeBundles(command.command)
        is WGPUCommand.BeginOcclusionQuery -> beginOcclusionQuery(command.command)
        WGPUCommand.EndOcclusionQuery -> endOcclusionQuery()

        // Compute pass
        is WGPUCommand.BeginComputePass -> beginComputePass(command.command)
        is WGPUCommand.DispatchWorkgroups -> dispatchWorkgroups(command.command)
        is WGPUCommand.DispatchWorkgroupsIndirect -> dispatchWorkgroupsIndirect(command.command)

        WGPUCommand.EndPass -> closePass()

        // Copies
        is WGPUCommand.CopyBufferToBuffer -> copyBufferToBuffer(command.command)
        is WGPUCommand.ClearBuffer -> clearBuffer(command.command)
        is WGPUCommand.CopyTextureToBuffer -> copyTextureToBuffer(command.command)
        is WGPUCommand.CopyBufferToTexture -> copyBufferToTexture(command.command)
        is WGPUCommand.CopyTextureToTexture -> copyTextureToTexture(command.command)

        // Queries
        is WGPUCommand.ResolveQuerySet -> resolveQuerySet(command.command)

        // Debug markers
        is WGPUCommand.PushDebugGroup -> pushDebugGroup(command.command)
        WGPUCommand.PopDebugGroup -> popDebugGroup()
        is WGPUCommand.InsertDebugMarker -> backend.insertDebugMarker(
            command.command.markerLabel,
            if (passState != null) WGPUDebugScope.Pass else WGPUDebugScope.Frame,
        )
    }

    private fun pushErrorScope(filter: WGPUErrorFilter?, decodeFailure: WGPUError?) {
        // Push first even on failure — the depth-keeping contract (see `WGPUCommand`).
        errorScopes.push(filter)
        if (decodeFailure != null) throw decodeFailure
    }

    private fun popErrorScope() {
        poppedScopes.add(errorScopes.pop())
    }

    // --- Lookup helpers -----------------------------------------------------------------------

    private fun buffer(handle: WGPUHandle, path: String? = null): WGPUEngineBuffer =
        registry.lookup(handle, "GPUBuffer", path)

    /**
     * Fetches a buffer for queue work — **rejects it while mapped.**
     *
     * The spec makes `mapAsync` mark a buffer "unavailable" so it cannot be used in queue work until
     * `unmap()`, removing the race entirely. If a write from the next frame overlaps the same memory
     * while a read waits on GPU completion, **which frame's values JS receives is not guaranteed.**
     *
     * Every command that uses a buffer must pass through here — miss one and the race leaks in by that path.
     */
    private fun unmappedBuffer(handle: WGPUHandle, path: String? = null): WGPUEngineBuffer {
        val `object` = buffer(handle, path)
        if (`object`.isMapped) {
            throw WGPUError.validation(
                "GPUBuffer $handle is mapped and cannot be used in queue work " +
                    "(read it with mapAsync, then call unmap())",
                path,
            )
        }
        return `object`
    }

    private fun texture(handle: WGPUHandle, path: String? = null): WGPUEngineTexture =
        registry.lookup(handle, "GPUTexture", path)

    private fun textureView(handle: WGPUHandle, path: String? = null): WGPUEngineTextureView =
        registry.lookup(handle, "GPUTextureView", path)

    /**
     * Shared textures (`importSharedTexture`) are **read-only**: the same pixels sit under every context
     * that imported the key, so a write here would change another page's picture. It is a cross-context
     * safety rule, not a spec check a native validator would cover — the validator sees only the usage
     * the shared texture happens to have been created with.
     */
    private fun requireWritable(isShared: Boolean, operation: String, path: String?) {
        if (isShared) {
            throw WGPUError.validation(
                "$operation cannot write to a shared texture — it is read-only (importSharedTexture)",
                path,
            )
        }
    }

    private fun requireRenderPass() {
        if (passState != PassState.Render) {
            throw WGPUError.validation("no render pass has begun (call beginRenderPass first)")
        }
    }

    private fun requireComputePass() {
        if (passState != PassState.Compute) {
            throw WGPUError.validation("no compute pass has begun (call beginComputePass first)")
        }
    }

    // --- Resource creation --------------------------------------------------------------------

    private fun createBuffer(command: WGPUCreateCommand<WGPUBufferDescriptor>) {
        val raw = backend.makeBuffer(command.descriptor)
        val `object` = WGPUEngineBuffer(raw, command.descriptor.size, command.descriptor.usage)
        // Spec: a mappedAtCreation buffer is "unavailable" until unmap.
        // (The JS shim folds this flag on the client and sends initialData instead — this path
        //  belongs to native users building the command stream directly.)
        `object`.isMapped = command.descriptor.mappedAtCreation
        // It is a write mapping of the whole buffer — `unmapBuffer` may carry its contents.
        `object`.writeMappedRange =
            if (command.descriptor.mappedAtCreation) WGPUByteRange(0, command.descriptor.size) else null
        register(`object`, command.id)
    }

    /**
     * `unmap()`. A write mapping's bytes come back in `data` (the JS mapping is a copy) and are stored
     * **while the buffer is still mapped**, then the mapping is released.
     *
     * `unmap` cannot fail in the spec, so the mapping is released **even when the write-back is
     * rejected** — otherwise one bad command would leave the buffer unavailable to queue work forever.
     */
    private fun unmapBuffer(command: WGPUUnmapBufferCommand) {
        val `object` = registry.lookup<WGPUEngineBuffer>(command.buffer, "GPUBuffer")
        val writable = if (`object`.isMapped) `object`.writeMappedRange else null
        try {
            val data = command.data ?: return
            val range = writable ?: throw WGPUError.validation(
                "unmapBuffer data needs a buffer mapped for writing " +
                    "(mapAsync(GPUMapMode.WRITE) or mappedAtCreation)",
                command.fieldPath("data"),
            )
            // Checked whatever the backend: the write-back is a CPU copy into the mapping (Dawn) — the
            // same CPU path protection a natively validating backend keeps.
            val offset = command.offset ?: range.lowerBound
            if (offset < range.lowerBound || offset > range.upperBound ||
                data.size > range.upperBound - offset
            ) {
                throw WGPUError.validation(
                    "unmapBuffer data is outside the mapped range — offset $offset + ${data.size}B, " +
                        "mapped ${range.lowerBound}~${range.upperBound}",
                    command.fieldPath("offset"),
                )
            }
            // The getMappedRange alignment — a range JS can obtain always satisfies it.
            if (offset % 8 != 0L || data.size % 4 != 0) {
                throw WGPUError.validation(
                    "unmapBuffer's offset must be a multiple of 8 and its data a multiple of 4 bytes " +
                        "(got $offset, ${data.size}B)",
                    command.fieldPath("offset"),
                )
            }
            // No open-pass gate: `unmap()` is legal at any time, and the write-back rides the queue's
            // upload path (Dawn's mapped memory) like writeBuffer does inside a pass.
            if (data.isEmpty()) return
            backend.writeMappedBuffer(`object`.raw, offset, data)
        } finally {
            `object`.isMapped = false
            `object`.writeMappedRange = null
            `object`.mapGeneration += 1   // a still-pending mapping's completion is stale from here on
            backend.unmapBuffer(`object`.raw)
        }
    }

    /**
     * `queue.writeBuffer`. **No open-pass gate, here or on `writeTexture` and
     * `copyExternalImageToTexture`:** they are `GPUQueue` operations, legal at any moment — including
     * while a pass encoder is still recording (`queue.writeBuffer(u); pass.setBindGroup(…);
     * pass.draw()` per object is the everyday loop). Their ordering is the backend's job: they take
     * effect on the queue timeline before the batch's encoder work (`WGPUBackend.writeBuffer`).
     * (Encoder copies inside a pass are the backend validator's to reject, at Finish.)
     */
    private fun writeBuffer(command: WGPUWriteBufferCommand) {
        val target = unmappedBuffer(command.buffer, command.fieldPath("buffer"))
        val data = command.data
        if (data.isEmpty()) return   // a zero-size write is a no-op
        backend.writeBuffer(target.raw, command.bufferOffset, data)
    }

    private fun createTexture(command: WGPUCreateCommand<WGPUTextureDescriptor>) {
        val raw = backend.makeTexture(command.descriptor)
        register(
            WGPUEngineTexture(
                raw = raw,
                format = command.descriptor.format,
                size = command.descriptor.size,
                sampleCount = command.descriptor.sampleCount,
                mipLevelCount = command.descriptor.mipLevelCount,
                dimension = command.descriptor.dimension,
            ),
            command.id,
        )
    }

    private fun writeTexture(command: WGPUWriteTextureCommand) {
        val target = texture(command.texture, command.fieldPath("texture"))
        requireWritable(target.isShared, "writeTexture", command.fieldPath("texture"))
        // `dataLayout.offset` — a sub-range of a larger staging array. It goes down to the backend as
        // it is (`WGPUBackend.writeTexture`'s `dataOffset`) rather than being sliced off here.
        if (command.offset < 0 || command.offset > command.data.size) {
            throw WGPUError.validation(
                "writeTexture: offset ${command.offset} is outside the data (${command.data.size}B)",
                command.fieldPath("offset"),
            )
        }
        val size = command.size
        val format = target.format
        // Region first: the row/byte arithmetic below multiplies these values, so they must be known
        // to be non-negative and 32-bit before anything is computed from them.
        validateTexelCopyRegion(
            origin = command.origin, mipLevel = command.mipLevel, size = size, texture = target,
            label = "writeTexture", sizeKey = "size", path = command::fieldPath,
        )
        if (size.width <= 0 || size.height <= 0 || size.depthOrArrayLayers <= 0) return   // no-op
        // The default for an omitted stride **requires knowing the format** — in a compressed format
        // a row is measured in **blocks**, not pixels (spec GPUTexelCopyBufferLayout). So it is filled
        // in here rather than during decoding.
        val layout = resolveLinearLayout(
            bytesPerRow = command.bytesPerRow, rowsPerImage = command.rowsPerImage,
            format = format, size = size, label = "writeTexture", path = command::fieldPath,
        )
        backend.writeTexture(
            target.raw, command.data, command.offset, command.origin, size,
            command.mipLevel, layout.bytesPerRow, layout.rowsPerImage,
        )
    }

    /**
     * `a * b` and `a + b` on copy arithmetic — **a silent wrap is never the answer to a bad
     * argument** (Swift traps here; a `Long` just wraps). An overflow means the copy is larger than
     * any buffer, so it is reported as the spec's range error.
     */
    private fun checkedMultiply(a: Long, b: Long, label: String, path: String?): Long =
        try {
            Math.multiplyExact(a, b)
        } catch (_: ArithmeticException) {
            throw WGPUError.validation("$label: the copy size overflows ($a × $b)", path)
        }

    private fun checkedAdd(a: Long, b: Long, label: String, path: String?): Long =
        try {
            Math.addExact(a, b)
        } catch (_: ArithmeticException) {
            throw WGPUError.validation("$label: the copy size overflows ($a + $b)", path)
        }

    /**
     * The part of the spec's "validating GPUTexelCopyTextureInfo" every texel copy op needs before
     * the engine computes anything from it (`writeTexture`, `copyBufferToTexture`,
     * `copyTextureToBuffer`, `copyTextureToTexture`, `copyExternalImageToTexture`): sign, magnitude
     * and mip range.
     *
     * Minimal exception handling, not spec validation: the byte arithmetic that follows multiplies
     * these values, and the backend narrows them to unsigned 32-bit arguments. The backend's
     * validator would reject the same input in its own words — but only if the engine has not
     * already turned it into a different, plausible-looking number. Whether the region fits the mip
     * level is a spec rule, and the validator's.
     */
    private fun validateTexelCopyRegion(
        origin: WGPUOrigin3D,
        mipLevel: Long,
        size: WGPUExtent3D,
        texture: WGPUEngineTexture,
        label: String,
        end: String = "destination",
        sizeKey: String = "copySize",
        path: (String) -> String,
    ) {
        if (size.width < 0 || size.height < 0 || size.depthOrArrayLayers < 0) {
            throw WGPUError.validation(
                "$label: the copy size must not be negative " +
                    "(${size.width}x${size.height}x${size.depthOrArrayLayers})",
                path(sizeKey),
            )
        }
        if (origin.x < 0 || origin.y < 0 || origin.z < 0) {
            throw WGPUError.validation(
                "$label: the $end origin must not be negative (${origin.x}, ${origin.y}, ${origin.z})",
                path("origin"),
            )
        }
        val limit = maxCopyValue
        if (size.width > limit || size.height > limit || size.depthOrArrayLayers > limit ||
            origin.x > limit || origin.y > limit || origin.z > limit
        ) {
            throw WGPUError.validation(
                "$label: the copy region exceeds the $end texture — coordinates must fit in 32 bits " +
                    "(origin (${origin.x}, ${origin.y}, ${origin.z}), " +
                    "size ${size.width}x${size.height}x${size.depthOrArrayLayers})",
                path(sizeKey),
            )
        }
        if (mipLevel < 0 || mipLevel >= texture.mipLevelCount) {
            throw WGPUError.validation(
                "$label: mipLevel must be between 0 and ${texture.mipLevelCount - 1} (got $mipLevel)",
                path("mipLevel"),
            )
        }
    }

    /**
     * A resolved `GPUTexelCopyBufferLayout` — the defaults filled in, and the byte count the copy
     * touches (the spec's "validating linear texture data"), computed with overflow checks. The
     * count is measured for those checks; comparing it with the buffer is the validator's.
     */
    private class LinearLayout(val bytesPerRow: Long, val rowsPerImage: Long, val requiredBytes: Long)

    /**
     * Fills the layout's defaults and measures the copy.
     *
     * The magnitude guards are what keep the arithmetic here from overflowing on a 2^52 stride.
     * `size` has already passed `validateTexelCopyRegion`, so it is non-negative and 32-bit.
     */
    private fun resolveLinearLayout(
        bytesPerRow: Long?,
        rowsPerImage: Long?,
        format: WGPUTextureFormat,
        size: WGPUExtent3D,
        label: String,
        path: (String) -> String,
    ): LinearLayout {
        val bytesInLastRow = format.bytesPerRow(size.width)
        val blockRows = format.blockRows(size.height)
        val layers = size.depthOrArrayLayers
        val resolvedBytesPerRow = bytesPerRow ?: bytesInLastRow
        val resolvedRowsPerImage = rowsPerImage ?: blockRows
        val limit = maxCopyValue
        if (resolvedBytesPerRow < 0 || resolvedBytesPerRow > limit) {
            throw WGPUError.validation(
                "$label: bytesPerRow must be between 0 and $limit (got $resolvedBytesPerRow)",
                path("bytesPerRow"),
            )
        }
        if (resolvedRowsPerImage < 0 || resolvedRowsPerImage > limit) {
            throw WGPUError.validation(
                "$label: rowsPerImage must be between 0 and $limit (got $resolvedRowsPerImage)",
                path("rowsPerImage"),
            )
        }
        // Spec "validating linear texture data": the bytes the copy touches are
        // bytesPerImage × (layers − 1) + bytesPerRow × (rows − 1) + bytesInLastRow — zero for an empty copy.
        var required = 0L
        if (blockRows > 0 && layers > 0) {
            val bytesPerImage = checkedMultiply(
                resolvedBytesPerRow, resolvedRowsPerImage, label, path("rowsPerImage")
            )
            required = checkedMultiply(bytesPerImage, layers - 1, label, path("copySize"))
            val rows = checkedMultiply(resolvedBytesPerRow, blockRows - 1, label, path("bytesPerRow"))
            required = checkedAdd(required, rows, label, path("copySize"))
            required = checkedAdd(required, bytesInLastRow, label, path("copySize"))
        }
        return LinearLayout(resolvedBytesPerRow, resolvedRowsPerImage, required)
    }

    /**
     * Uploads an already-decoded image (`ImageBitmap`) into a texture — the spec's
     * `queue.copyExternalImageToTexture()`.
     *
     * The pixels are already RGBA8, so all that happens here is cropping (converting the alpha state when the
     * destination asks for the other one) and converging on the `writeTexture` verb.
     */
    private fun copyExternalImageToTexture(command: WGPUCopyExternalImageCommand) {
        val label = "copyExternalImageToTexture"
        val bitmap = registry.lookup<WGPUImageBitmapObject>(
            command.source.image, "ImageBitmap", command.source.fieldPath("source")
        )
        val target = texture(command.destination.texture, command.destination.fieldPath("texture"))
        requireWritable(target.isShared, label, command.destination.fieldPath("texture"))
        if (target.format.isCompressed) {
            throw WGPUError.validation(
                "copyExternalImageToTexture cannot target a compressed texture (${target.format.rawValue}) " +
                    "— the GPU has no block encoder"
            )
        }
        // The decode result is RGBA8 and goes up as bytes. The spec converts into every color format
        // it lists; this path implements only the two 8-bit layouts it can produce — RGBA as it is
        // and BGRA by swapping channels. Any other 4-byte format (`r32float`, `rg16float`,
        // `rgba8uint`, `rgb10a2unorm`, …) would receive raw RGBA8 bytes with no error: wrong pixels.
        val swapsRedBlue = when (target.format) {
            WGPUTextureFormat.Rgba8unorm, WGPUTextureFormat.Rgba8unormSRGB -> false
            WGPUTextureFormat.Bgra8unorm, WGPUTextureFormat.Bgra8unormSRGB -> true
            else -> throw WGPUError.unsupported(
                "copyExternalImageToTexture can upload into rgba8unorm(-srgb) and bgra8unorm(-srgb) only " +
                    "(${target.format.rawValue}) — the spec's conversion to other formats is not implemented; " +
                    "upload converted bytes with writeTexture"
            )
        }
        // Spec `GPUCopyExternalImageDestInfo.colorSpace`. The decoder produces device RGB with no color
        // management, so there is nothing to convert from — a Display P3 destination would need a color
        // conversion pass this implementation does not have. Refused rather than written as if it were sRGB.
        if (command.colorSpace != WGPUPredefinedColorSpace.Srgb) {
            throw WGPUError.unsupported(
                "copyExternalImageToTexture supports only colorSpace 'srgb' (got '${command.colorSpace.rawValue}') " +
                    "— decoded images are not color-converted",
                command.destination.fieldPath("colorSpace"),
            )
        }

        // The source checks are the engine's whoever validates: the crop below copies out of
        // engine-owned memory (the decoded pixels), which no native validator ever sees. JS can send
        // any integer, so signs are checked first and bounds are compared by subtraction — nothing
        // here can overflow.
        val sourceOrigin = command.source.origin
        if (sourceOrigin.x < 0 || sourceOrigin.y < 0) {
            throw WGPUError.validation(
                "the source origin of copyExternalImageToTexture must not be negative " +
                    "(${sourceOrigin.x}, ${sourceOrigin.y})",
                command.source.fieldPath("origin"),
            )
        }
        command.copySize?.let { copySize ->
            if (copySize.width < 0 || copySize.height < 0 || copySize.depthOrArrayLayers < 0) {
                throw WGPUError.validation(
                    "copyExternalImageToTexture copySize must not be negative " +
                        "(${copySize.width}x${copySize.height}x${copySize.depthOrArrayLayers})",
                    command.fieldPath("copySize"),
                )
            }
            if (copySize.depthOrArrayLayers > 1) {
                throw WGPUError.validation(
                    "an image has a single layer — copySize.depthOrArrayLayers must be at most 1 " +
                        "(got ${copySize.depthOrArrayLayers})",
                    command.fieldPath("copySize"),
                )
            }
        }
        if (sourceOrigin.x > bitmap.width || sourceOrigin.y > bitmap.height) {
            throw WGPUError.validation(
                "the copy region exceeds the image — the origin (${sourceOrigin.x}, ${sourceOrigin.y}) " +
                    "lies outside ${bitmap.width}x${bitmap.height}",
                command.source.fieldPath("origin"),
            )
        }
        // An omitted copy size means **the whole remainder of the image** — that needs the image size, so it is filled here.
        val size = command.copySize
            ?: WGPUExtent3D(width = bitmap.width - sourceOrigin.x, height = bitmap.height - sourceOrigin.y)
        if (size.width > bitmap.width - sourceOrigin.x || size.height > bitmap.height - sourceOrigin.y) {
            throw WGPUError.validation(
                "the copy region exceeds the image — (${sourceOrigin.x}, ${sourceOrigin.y}) + " +
                    "${size.width}x${size.height} > ${bitmap.width}x${bitmap.height}"
            )
        }
        validateTexelCopyRegion(
            origin = command.destination.origin, mipLevel = command.destination.mipLevel, size = size,
            texture = target, label = label, path = command.destination::fieldPath,
        )
        if (size.width <= 0 || size.height <= 0 || size.depthOrArrayLayers <= 0) return   // no-op

        // Spec `GPUCopyExternalImageSourceInfo.flipY` — flips top to bottom **at copy time**.
        // (`createImageBitmap`'s flipY happens at decode time and is separate. Web libraries use this
        // one — three.js's `Texture.flipY` defaults to true, so ignoring it flips textures silently.)
        val flipY = command.source.flipY

        // Spec `GPUCopyExternalImageDestInfo.premultipliedAlpha` — the alpha state **written**. The bitmap
        // records its own (`createImageBitmap`'s `premultiplyAlpha`); when the two differ each row is
        // converted as it is copied. When they match it is a plain copy, so premultiplied values survive
        // even where a channel exceeds alpha, as the spec requires.
        val alphaConversion: WGPUAlphaConversion? = when {
            !bitmap.premultiplied && command.premultipliedAlpha -> WGPUAlphaConversion.Premultiply
            bitmap.premultiplied && !command.premultipliedAlpha -> WGPUAlphaConversion.Unpremultiply
            else -> null
        }

        // Copy only what is needed. Using the full width would make bytesPerRow wrong for a partial copy.
        //
        // The staging array is indexed with `Int`, so everything is measured in `Long` first and
        // checked: against the pixels the bitmap really holds (a decoder that reports a size its
        // array does not cover must not turn into an exception from the middle of the loop), and
        // against what one array can hold.
        val copyPath = command.fieldPath("copySize")
        val rowBytes = checkedMultiply(size.width, 4, label, copyPath)
        val totalBytes = checkedMultiply(rowBytes, size.height, label, copyPath)
        val lastSourceRow = sourceOrigin.y + size.height - 1
        val sourceEnd = checkedAdd(
            checkedAdd(
                checkedMultiply(lastSourceRow, bitmap.bytesPerRow, label, copyPath),
                checkedMultiply(sourceOrigin.x, 4, label, copyPath), label, copyPath,
            ),
            rowBytes, label, copyPath,
        )
        if (bitmap.bytesPerRow < 0 || sourceEnd > bitmap.pixels.size) {
            throw WGPUError.backend(
                "the ImageBitmap holds fewer pixels than its size says " +
                    "(${bitmap.width}x${bitmap.height}, ${bitmap.bytesPerRow}B per row, ${bitmap.pixels.size}B)"
            )
        }
        if (totalBytes > Int.MAX_VALUE) {
            throw WGPUError.validation(
                "$label: the copy is too large to stage (${size.width}x${size.height}, ${totalBytes}B)",
                copyPath,
            )
        }
        val slice = try {
            ByteArray(totalBytes.toInt())
        } catch (_: OutOfMemoryError) {
            // A large image on a small heap — an error for this command, not the end of the process.
            throw WGPUError.outOfMemory(
                "$label: not enough memory to stage ${size.width}x${size.height} pixels (${totalBytes}B)"
            )
        }
        val rowLength = rowBytes.toInt()
        val height = size.height.toInt()
        for (row in 0 until height) {
            val sourceRow = if (flipY) sourceOrigin.y + size.height - 1 - row else sourceOrigin.y + row
            val from = (sourceRow * bitmap.bytesPerRow + sourceOrigin.x * 4).toInt()
            val rowStart = row * rowLength
            System.arraycopy(bitmap.pixels, from, slice, rowStart, rowLength)
            if (swapsRedBlue) {
                var pixel = rowStart
                val rowEnd = rowStart + rowLength
                while (pixel < rowEnd) {
                    val red = slice[pixel]
                    slice[pixel] = slice[pixel + 2]
                    slice[pixel + 2] = red
                    pixel += 4
                }
            }
            // Alpha sits at byte 3 in both channel orders, so this is independent of the swap.
            alphaConversion?.apply(slice, rowStart, rowLength)
        }

        backend.writeTexture(
            target.raw, slice, 0,
            command.destination.origin,
            WGPUExtent3D(width = size.width, height = size.height),
            command.destination.mipLevel,
            rowBytes, size.height,
        )
    }

    /**
     * The buffer end of a buffer↔texture copy: the offset's sign (it becomes an unsigned argument in
     * the backend). Whether `offset + requiredBytesInCopy` fits the buffer is the validator's.
     */
    private fun validateTexelCopyBufferRange(info: WGPUTexelCopyBufferInfo, label: String) {
        if (info.offset < 0) {
            throw WGPUError.validation(
                "$label: the buffer offset must not be negative (got ${info.offset})",
                info.fieldPath("offset"),
            )
        }
    }

    private fun createTextureView(command: WGPUCreateTextureViewCommand) {
        val source = texture(command.texture, command.fieldPath("texture"))
        val format = command.descriptor.format ?: source.format
        // A shared texture has no `viewFormats`, so the spec allows only its own format — and the
        // backend texture was made without format reinterpretation.
        if (source.isShared && format != source.format) {
            throw WGPUError.validation(
                "a view of a shared texture must keep its format ${source.format.rawValue} " +
                    "(got ${format.rawValue}) — shared textures have no viewFormats",
                command.fieldPath("format"),
            )
        }
        validateTextureViewRange(command.descriptor, source, command::fieldPath)
        val raw = backend.makeTextureView(source.raw, command.descriptor, format)
        val baseMipLevel = command.descriptor.baseMipLevel
        // A view of a texture this engine shares keeps a hold of its own (`WGPUEngineTextureView.sharedHold`).
        source.sharedHold?.retain()
        register(
            WGPUEngineTextureView(
                raw = raw, format = format, sampleCount = source.sampleCount,
                width = mipExtent(source.size.width, baseMipLevel),
                height = mipExtent(source.size.height, baseMipLevel),
                isShared = source.isShared, sharedHold = source.sharedHold,
            ),
            command.id,
        )
        // Views of a surface texture expire with the frame (the spec's "Expire the current texture") —
        // under the same canvas as their texture, so a per-canvas expiry takes them along.
        source.drawableCanvas?.let { canvas -> frameScopedHandles.add(FrameHandle(command.id, canvas)) }
    }

    /**
     * One axis of a texture at a mip level — at least 1. A level past the width of a `Long` shifts
     * everything out, which is what Swift's `>>` gives; the JVM would use the count modulo 64.
     */
    private fun mipExtent(extent: Long, level: Long): Long =
        if (level >= 63) 1 else maxOf(extent shr level.toInt(), 1)

    /**
     * The range half of the spec's "validating GPUTextureViewDescriptor" — the sub-resource range
     * lies inside the texture.
     *
     * Checked whoever validates: `baseMipLevel`/`mipLevelCount` and `baseArrayLayer`/`arrayLayerCount`
     * become unsigned ranges in the backend, and the engine itself shifts by `baseMipLevel`. The
     * dimension rules (a cube view takes exactly six square layers, a 2d view one) are the validator's.
     */
    private fun validateTextureViewRange(
        descriptor: WGPUTextureViewDescriptor,
        texture: WGPUEngineTexture,
        path: (String) -> String,
    ) {
        val levels = texture.mipLevelCount
        val layers = if (texture.dimension == WGPUTextureDimension.ThreeD) 1 else texture.size.depthOrArrayLayers
        if (descriptor.baseMipLevel < 0 || descriptor.baseMipLevel >= levels) {
            throw WGPUError.validation(
                "baseMipLevel must be between 0 and ${levels - 1} (got ${descriptor.baseMipLevel})",
                path("baseMipLevel"),
            )
        }
        descriptor.mipLevelCount?.let { count ->
            if (count < 1 || count > levels - descriptor.baseMipLevel) {
                throw WGPUError.validation(
                    "mipLevelCount $count from baseMipLevel ${descriptor.baseMipLevel} exceeds the texture's " +
                        "$levels level(s)",
                    path("mipLevelCount"),
                )
            }
        }
        if (descriptor.baseArrayLayer < 0 || descriptor.baseArrayLayer >= layers) {
            throw WGPUError.validation(
                "baseArrayLayer must be between 0 and ${layers - 1} (got ${descriptor.baseArrayLayer})",
                path("baseArrayLayer"),
            )
        }
        val remainingLayers = layers - descriptor.baseArrayLayer
        descriptor.arrayLayerCount?.let { count ->
            if (count < 1 || count > remainingLayers) {
                throw WGPUError.validation(
                    "arrayLayerCount $count from baseArrayLayer ${descriptor.baseArrayLayer} exceeds the " +
                        "texture's $layers layer(s)",
                    path("arrayLayerCount"),
                )
            }
        }
    }

    private fun createSampler(command: WGPUCreateCommand<WGPUSamplerDescriptor>) {
        val raw = backend.makeSampler(command.descriptor)
        register(WGPUEngineSampler(raw), command.id)
    }

    /**
     * In the spec **a shader module is created even when compilation fails** — the error surfaces
     * through `getCompilationInfo()` and a pipeline creation failure. So we register it even on a
     * broken parse and carry the diagnostic.
     *
     * With no handle at all, every later command breaks with only "does not exist" and **the real
     * cause (the parse failure) vanishes from view.** Here the cause is reported on the spot too.
     */
    private fun createShaderModule(command: WGPUCreateCommand<WGPUShaderModuleDescriptor>) {
        val creation = backend.makeShaderModule(command.descriptor, command::fieldPath)
        register(WGPUEngineShaderModule(creation.module), command.id)
        creation.failure?.let { failure ->
            throw WGPUError(
                failure.kind, failure.message, failure.path ?: command.fieldPath("code"), failure.line
            )
        }
    }

    private fun createBindGroupLayout(command: WGPUCreateCommand<WGPUBindGroupLayoutDescriptor>) {
        val entries = command.descriptor.entries
        val raw = backend.makeBindGroupLayout(entries)
        register(WGPUEngineBindGroupLayout(raw, entries), command.id)
    }

    private fun createPipelineLayout(command: WGPUCreateCommand<WGPUPipelineLayoutDescriptor>) {
        val groups = command.descriptor.bindGroupLayouts.map {
            registry.lookup<WGPUEngineBindGroupLayout>(
                it, "GPUBindGroupLayout", command.fieldPath("bindGroupLayouts")
            )
        }
        val raw = backend.makePipelineLayout(groups.map { it.raw })
        register(WGPUEnginePipelineLayout(raw, groups.map { it.entries }), command.id)
    }

    private fun createBindGroup(command: WGPUCreateCommand<WGPUBindGroupDescriptor>) {
        val layout = registry.lookup<WGPUEngineBindGroupLayout>(
            command.descriptor.layout, "GPUBindGroupLayout", command.fieldPath("layout")
        )
        val buffers = ArrayList<WGPUEngineBuffer>()
        val entries = command.descriptor.entries.mapIndexed { index, entry ->
            val resource: WGPUResolvedBindGroupEntry.Resource = when (val bound = entry.resource) {
                is WGPUBindingResource.Buffer -> {
                    val `object` = registry.lookup<WGPUEngineBuffer>(bound.handle, "GPUBuffer")
                    buffers.add(`object`)
                    val boundSize = bound.size ?: maxOf(`object`.size - bound.offset, 0)
                    WGPUResolvedBindGroupEntry.Resource.Buffer(`object`.raw, bound.offset, boundSize)
                }
                is WGPUBindingResource.Sampler -> {
                    val `object` = registry.lookup<WGPUEngineSampler>(bound.handle, "GPUSampler")
                    WGPUResolvedBindGroupEntry.Resource.Sampler(`object`.raw)
                }
                is WGPUBindingResource.TextureView -> {
                    val `object` = registry.lookup<WGPUEngineTextureView>(bound.handle, "GPUTextureView")
                    // A shared view may be sampled or read as storage, never written. The layout is
                    // consulted for this alone; on a layout with unknown entries (a native derived
                    // one) the backend's own usage check is what remains.
                    if (`object`.isShared) {
                        val storage = (layout.entry(entry.binding)?.layout as? WGPUBindingLayout.StorageTexture)?.layout
                        if (storage != null && storage.access != WGPUStorageTextureAccess.ReadOnly) {
                            requireWritable(
                                true, "a ${storage.access.rawValue} storage texture binding",
                                command.fieldPath("entries[$index]"),
                            )
                        }
                    }
                    WGPUResolvedBindGroupEntry.Resource.TextureView(`object`.raw)
                }
            }
            // Matching an entry against the layout is the backend validator's (it knows visibility and
            // dynamic offsets itself), so no layout entry travels with the resource.
            WGPUResolvedBindGroupEntry(entry.binding, layoutEntry = null, resource = resource)
        }
        val raw = backend.makeBindGroup(layout.raw, entries)
        register(WGPUEngineBindGroup(raw, buffers), command.id)
    }

    private fun createQuerySet(command: WGPUCreateCommand<WGPUQuerySetDescriptor>) {
        val raw = backend.makeQuerySet(command.descriptor)
        register(WGPUEngineQuerySet(raw, command.descriptor.type, command.descriptor.count), command.id)
    }

    /**
     * `bundleEncoder.finish()` — registers the command list JS gathered as a bundle object.
     *
     * The bundle encoder itself is not on the wire. JS gathers commands into an array and sends them
     * down at once in `finish()`, so there is no reason to align the encoder's lifetime on both
     * sides. The backend finishes recording right here.
     */
    private fun createRenderBundle(command: WGPUCreateRenderBundleCommand) {
        // **The engine's check whoever validates.** "Can this op go in a bundle?" is wire contract, not
        // something the backend knows — a native validator handed an op absent from its bundle encoder
        // simply breaks in its own way.
        WGPUEngineRenderBundle.validateOps(command.commands)
        val decoded = command.commands.map { WGPUCommand.decode(it) }
        val native = backend.makeRenderBundle(command.descriptor, decoded, bundleResolver())
        register(WGPUEngineRenderBundle(native, command.descriptor), command.id)
    }

    private fun bundleResolver(): WGPUBundleResolver {
        val registry = this.registry
        return WGPUBundleResolver(
            renderPipeline = { handle, path ->
                registry.lookup<WGPUEngineRenderPipeline>(handle, "GPURenderPipeline", path).raw
            },
            bindGroup = { handle, path ->
                registry.lookup<WGPUEngineBindGroup>(handle, "GPUBindGroup", path).raw
            },
            buffer = { handle, path ->
                val `object` = registry.lookup<WGPUEngineBuffer>(handle, "GPUBuffer", path)
                if (`object`.isMapped) {
                    throw WGPUError.validation(
                        "GPUBuffer $handle is mapped and cannot be used in queue work " +
                            "(read it with mapAsync, then call unmap())",
                        path,
                    )
                }
                `object`.raw
            },
        )
    }

    private fun createRenderPipeline(command: WGPUCreateCommand<WGPURenderPipelineDescriptor>) {
        val descriptor = command.descriptor
        val vertexModule = registry.lookup<WGPUEngineShaderModule>(
            descriptor.vertex.module, "GPUShaderModule", command.fieldPath("vertex.module")
        )
        val fragmentModule = descriptor.fragment?.let {
            registry.lookup<WGPUEngineShaderModule>(
                it.module, "GPUShaderModule", command.fieldPath("fragment.module")
            )
        }
        val layout = resolvePipelineLayout(descriptor.layout)
        val creation = backend.makeRenderPipeline(
            descriptor, vertexModule.raw, fragmentModule?.raw, layout, command::fieldPath
        )
        register(WGPUEngineRenderPipeline(creation.pipeline, creation.info), command.id)
    }

    private fun createComputePipeline(command: WGPUCreateCommand<WGPUComputePipelineDescriptor>) {
        val descriptor = command.descriptor
        val module = registry.lookup<WGPUEngineShaderModule>(
            descriptor.module, "GPUShaderModule", command.fieldPath("compute.module")
        )
        val layout = resolvePipelineLayout(descriptor.layout)
        val creation = backend.makeComputePipeline(descriptor, module.raw, layout, command::fieldPath)
        register(WGPUEngineComputePipeline(creation.pipeline, creation.info), command.id)
    }

    private fun resolvePipelineLayout(reference: WGPUPipelineLayoutRef): WGPUResolvedPipelineLayout =
        when (reference) {
            WGPUPipelineLayoutRef.Auto -> WGPUResolvedPipelineLayout.Auto
            is WGPUPipelineLayoutRef.Explicit -> WGPUResolvedPipelineLayout.Explicit(
                registry.lookup<WGPUEnginePipelineLayout>(reference.handle, "GPUPipelineLayout").raw
            )
        }

    /** `pipeline.getBindGroupLayout(index)` — pulls out a layout derived by `layout: "auto"` as a handle. */
    private fun getBindGroupLayout(command: WGPUGetBindGroupLayoutCommand) {
        val pipelineHandle = command.pipeline
        val render = registry.peek(pipelineHandle) as? WGPUEngineRenderPipeline
        val pipeline: WGPUResolvedPipeline = if (render != null) {
            WGPUResolvedPipeline.Render(render.raw)
        } else {
            WGPUResolvedPipeline.Compute(
                registry.lookup<WGPUEngineComputePipeline>(
                    pipelineHandle, "GPUPipeline", command.fieldPath("pipeline")
                ).raw
            )
        }
        val creation = backend.bindGroupLayout(pipeline, command.index)
            ?: throw WGPUError.validation("the pipeline has no bind group ${command.index}")
        register(WGPUEngineBindGroupLayout(creation.layout, creation.entries), command.id)
    }

    // --- Canvas (command stream) --------------------------------------------------------------

    /**
     * `context.configure()`. The configuration is **remembered first**: JS configures once, as soon
     * as the page mounts, which is normally before the first platform surface exists — and every
     * later surface (the app coming back from the background) needs it applied again
     * (`setCanvasSurface`). With no surface under the canvas yet there is nothing more to do, and
     * that is not an error.
     *
     * **Nor is a canvas nobody has attached yet.** On Android the element is created on the UI
     * thread (`attachCanvas`) while JS runs its first batch on the JS thread, and nothing orders the
     * two: the gap measured between them was 7 ms, and a scene that flushes a batch right after
     * mount (a `readBuffer` in its setup) wins the race on every run. Refusing the configure there
     * loses it for good — JS will not call `configure()` again — so the surface arrives, nothing is
     * ever applied to it, and the canvas stays unconfigured with one "is not registered" error long
     * scrolled past. So a configure for an unknown canvas makes the entry itself, exactly as
     * `attachCanvas` would, and the element finds its configuration waiting.
     *
     * The price: a misspelled canvas id is no longer caught here. It shows up at `getCurrentTexture`
     * instead, as a canvas that never gets a surface — whose message names the element to look for.
     * (An entry made this way stays until `detachCanvas`, like any other.)
     */
    private fun configureCanvas(configuration: WGPUCanvasConfiguration) {
        val identifier = configuration.canvasId
        val surface = canvasLock.withLock {
            val current = canvases[identifier]
            canvases[identifier] = CanvasEntry(current?.raw, current?.pacesFrames ?: false, configuration)
            current?.raw
        }
        // Recorded before the backend call: a configure can take effect and still throw (Dawn drops an
        // unsupported usage bit, configures with the rest, then reports it), and the batch's `canvases`
        // must still report the canvas.
        touchedCanvases.add(identifier)
        // Before the backend call too, for the same reason — and with or without a surface: what the
        // element's view does with the alpha mode does not depend on either.
        notifyCanvasConfigured(identifier, configuration)
        if (surface == null) return
        backend.configureSurface(surface, configuration)
    }

    @Volatile
    private var canvasConfigurationListener: WGPUCanvasConfigurationListener? = null

    override fun setCanvasConfigurationListener(listener: WGPUCanvasConfigurationListener?) {
        canvasConfigurationListener = listener
    }

    /**
     * A listener is host code: what it throws is its own failure, not the `configure()`'s, so it is
     * logged rather than turned into an error for JS.
     */
    private fun notifyCanvasConfigured(identifier: String, configuration: WGPUCanvasConfiguration) {
        val listener = canvasConfigurationListener ?: return
        try {
            listener.canvasConfigured(identifier, configuration)
        } catch (error: Exception) {
            WGPULog.canvas.error("the canvas configuration listener failed for '$identifier': $error")
        }
    }

    private fun getCurrentTexture(command: WGPUGetCurrentTextureCommand) {
        val handle = command.id
        val canvasId = command.canvas
        val entry = surfaceEntry(canvasId)
            ?: throw WGPUError.validation("canvas '$canvasId' is not registered")
        // Not marked as touched: a canvas with no surface has no size to report (`touchedCanvasReports`).
        //
        // The message names the element because this is now where a misspelled canvas id surfaces:
        // `configureCanvas` takes any id in (see there), so an id no element carries looks exactly
        // like a canvas still waiting for its first surface — forever.
        val surface = entry.raw
            ?: throw WGPUError.validation(
                "canvas '$canvasId' has no surface right now (no <webgpu-canvas canvas-id=\"$canvasId\"> " +
                    "has put one under it yet, or the app is in the background)"
            )
        // If a surface texture obtained in **a previous batch** was never presented and this canvas is
        // asked again, that frame is over — reclaim it here.
        //
        // A batch ending without a submit leaving its texture behind is intentional: the frame may
        // still be going (see `finish()` — Three.js's lazy pipeline creation). The problem is a frame
        // that will **never be drawn**, which is what happens when a validation error hits before the
        // first encoder. Without reclaiming, one piles up per frame and an on-screen surface drains
        // its buffer pool, after which acquisition stalls the JS thread and then fails forever.
        //
        // **Repeat acquisition within one batch is excluded** — that is the same frame (the spec says
        // to return the same texture), and the view already handed out is still in use that frame.
        //
        // The reclaim is **scoped to this canvas** — another canvas's un-presented frame may still
        // legitimately be going (a mid-frame flush), and a global discard would present-or-lose it.
        if (canvasId !in acquiredThisBatch && acquiredFrames.any { it.canvas == canvasId }) {
            try {
                backend.discardAcquiredFrame(canvasId)
            } finally {
                expireFrame(canvasId)
            }
        }
        acquiredThisBatch.add(canvasId)
        touchedCanvases.add(canvasId)
        val acquired = backend.acquireFrameTexture(surface)
            ?: throw WGPUError.validation(
                "could not obtain a drawable for canvas '$canvasId' (size is zero, or drawables are exhausted)"
            )
        // The same frame asked twice may get the same backend object back. It is still one object to
        // release, so it keeps the one wrapper — now under two handles (see `discard`).
        val texture = drawableTexture(canvasId, acquired.texture) ?: WGPUEngineTexture(
            raw = acquired.texture,
            format = acquired.format,
            size = WGPUExtent3D(width = acquired.width, height = acquired.height),
            sampleCount = acquired.sampleCount,
            drawableCanvas = canvasId,
        )
        register(texture, handle)
        acquiredFrames.add(FrameHandle(handle, canvasId))
        frameScopedHandles.add(FrameHandle(handle, canvasId))
    }

    /**
     * The wrapper this canvas's frame already has for a backend surface texture — still registered,
     * or `destroy`ed earlier in this batch and waiting for its release (it is taken back out of the
     * queue: the frame is using it again). Null when the backend handed over an object not seen
     * before, which is the usual case.
     */
    private fun drawableTexture(canvas: String, raw: WGPUBackend.Texture): WGPUEngineTexture? {
        for (entry in frameScopedHandles) {
            if (entry.canvas != canvas) continue
            val candidate = registry.peek(entry.handle) as? WGPUEngineTexture ?: continue
            if (candidate.raw === raw) return candidate
        }
        val waiting = pendingReleases.firstOrNull { it is WGPUEngineTexture && it.raw === raw }
            as? WGPUEngineTexture ?: return null
        pendingReleases.removeAll { it === waiting }
        pendingReleaseSet.remove(waiting)
        return waiting
    }

    // --- Render pass --------------------------------------------------------------------------

    private fun beginRenderPass(descriptor: WGPURenderPassDescriptor) {
        closePass()
        val colorFormats = ArrayList<WGPUTextureFormat>()
        var sampleCount = 1L
        val colors = ArrayList<WGPUResolvedRenderPass.ColorAttachment>()

        // Whoever validates: a backend's pass descriptor holds a fixed number of color attachments,
        // and what it does with one more is its own business.
        val maxColorAttachments = limit("maxColorAttachments", 8)
        if (descriptor.colorAttachments.size > maxColorAttachments) {
            throw WGPUError.validation(
                "a render pass takes at most $maxColorAttachments color attachments " +
                    "(got ${descriptor.colorAttachments.size})",
                "colorAttachments",
            )
        }
        // The pass extent is its first attachment's. (That every attachment shares one extent and
        // one sample count is the validator's to enforce.)
        var extent: PassSize? = null

        for (attachment in descriptor.colorAttachments) {
            val view = textureView(attachment.view)
            requireWritable(view.isShared, "a render pass color attachment", null)
            if (extent == null) extent = PassSize(view.width, view.height)
            colorFormats.add(view.format)
            sampleCount = maxOf(sampleCount, view.sampleCount)
            var resolveTarget: WGPUBackend.TextureView? = null
            attachment.resolveTarget?.let { resolveHandle ->
                val resolveView = textureView(resolveHandle)
                requireWritable(resolveView.isShared, "a render pass resolveTarget", null)
                resolveTarget = resolveView.raw
            }
            colors.add(
                WGPUResolvedRenderPass.ColorAttachment(
                    view = view.raw,
                    resolveTarget = resolveTarget,
                    loadOp = attachment.loadOp,
                    storeOp = attachment.storeOp,
                    clearValue = attachment.clearValue,
                )
            )
        }

        var depthStencilFormat: WGPUTextureFormat? = null
        var depthReadOnly = false
        var stencilReadOnly = false
        var depthStencil: WGPUResolvedRenderPass.DepthStencilAttachment? = null
        descriptor.depthStencilAttachment?.let { depth ->
            val view = textureView(depth.view)
            requireWritable(view.isShared, "a render pass depthStencilAttachment", null)
            if (extent == null) extent = PassSize(view.width, view.height)
            depthStencilFormat = view.format
            // The depth view feeds the pass layout's sampleCount too — an MSAA pass with no color
            // attachment (a shadow map or depth prepass) has nothing else to take it from.
            sampleCount = maxOf(sampleCount, view.sampleCount)
            depthStencil = WGPUResolvedRenderPass.DepthStencilAttachment(
                view = view.raw,
                format = view.format,
                depthLoadOp = depth.depthLoadOp,
                depthStoreOp = depth.depthStoreOp,
                depthClearValue = depth.depthClearValue,
                stencilLoadOp = depth.stencilLoadOp,
                stencilStoreOp = depth.stencilStoreOp,
                stencilClearValue = depth.stencilClearValue,
                depthReadOnly = depth.depthReadOnly,
                stencilReadOnly = depth.stencilReadOnly,
            )
            depthReadOnly = depth.depthReadOnly
            stencilReadOnly = depth.stencilReadOnly
        }

        // An occlusion query set can only be attached **when opening the pass** (WebGPU and the backends agree).
        val occlusionQuerySet = descriptor.occlusionQuerySet?.let { handle ->
            registry.lookup<WGPUEngineQuerySet>(handle, "GPUQuerySet")
        }

        val timestampWrites = descriptor.timestampWrites?.let { resolveTimestampWrites(it) }

        backend.beginRenderPass(
            WGPUResolvedRenderPass(
                label = descriptor.label,
                colorAttachments = colors,
                depthStencil = depthStencil,
                occlusionQuerySet = occlusionQuerySet?.raw,
                timestampWrites = timestampWrites,
            )
        )
        passState = PassState.Render
        passFormats = PassFormats(colorFormats, depthStencilFormat, sampleCount)
        passSize = extent
        passOcclusionQuerySet = occlusionQuerySet
        passDepthReadOnly = depthReadOnly
        passStencilReadOnly = stencilReadOnly
        openOcclusionQuery = null
        usedOcclusionQueries.clear()
        resetPassBindings()
    }

    /** Resolves where timestamps are written (which slots are valid is the validator's to check). */
    private fun resolveTimestampWrites(writes: WGPUPassTimestampWrites): WGPUResolvedTimestampWrites {
        val querySet = registry.lookup<WGPUEngineQuerySet>(writes.querySet, "GPUQuerySet")
        return WGPUResolvedTimestampWrites(
            querySet = querySet.raw,
            beginningOfPassWriteIndex = writes.beginningOfPassWriteIndex,
            endOfPassWriteIndex = writes.endOfPassWriteIndex,
        )
    }

    private fun beginComputePass(descriptor: WGPUComputePassDescriptor) {
        closePass()
        val timestampWrites = descriptor.timestampWrites?.let { resolveTimestampWrites(it) }
        backend.beginComputePass(WGPUResolvedComputePass(descriptor.label, timestampWrites))
        passState = PassState.Compute
        currentComputePipeline = null
        boundGroups.clear()
        dirtyGroups.clear()
    }

    // --- Pipeline and binding state -----------------------------------------------------------

    private fun setPipeline(command: WGPUSetPipelineCommand) {
        val handle = command.pipeline
        when (passState) {
            PassState.Render -> {
                val pipeline = registry.lookup<WGPUEngineRenderPipeline>(
                    handle, "GPURenderPipeline", command.fieldPath("pipeline")
                )
                // A pipeline that writes an attachment declared read-only is stopped here — let the backend
                // just write and the depth buffer marked read-only is genuinely modified. A backend that
                // supplies no metadata (null) validates this itself.
                if (passDepthReadOnly && (pipeline.info.writesDepth ?: false)) {
                    throw WGPUError.validation(
                        "a depthReadOnly pass cannot use a pipeline with depthWriteEnabled: true"
                    )
                }
                if (passStencilReadOnly && (pipeline.info.writesStencil ?: false)) {
                    throw WGPUError.validation(
                        "a stencilReadOnly pass cannot use a pipeline that writes stencil " +
                            "(failOp, depthFailOp and passOp must all be \"keep\")"
                    )
                }
                backend.setRenderPipeline(pipeline.raw)
                currentRenderPipeline = pipeline
            }
            PassState.Compute -> {
                val pipeline = registry.lookup<WGPUEngineComputePipeline>(
                    handle, "GPUComputePipeline", command.fieldPath("pipeline")
                )
                backend.setComputePipeline(pipeline.raw)
                currentComputePipeline = pipeline
            }
            null -> throw WGPUError.validation("setPipeline can only be used inside a pass")
        }
        // A pipeline change can change the layout, so bind groups are applied again.
        dirtyGroups.clear()
        dirtyGroups.addAll(boundGroups.keys)
    }

    private fun setBindGroup(command: WGPUSetBindGroupCommand) {
        val group = registry.lookup<WGPUEngineBindGroup>(
            command.bindGroup, "GPUBindGroup", command.fieldPath("bindGroup")
        )
        boundGroups[command.index] = BoundGroup(group, command.dynamicOffsets)
        dirtyGroups.add(command.index)
    }

    /**
     * Returns pipeline, bind group and vertex/index buffer bindings to "unspecified".
     *
     * Used when opening a pass and after `executeBundles`. The spec states that executing a bundle
     * **invalidates the previous state rather than restoring it** — a bundle does not inherit pass
     * state, and once it finishes the pass does not inherit what the bundle left. (Viewport,
     * scissor, blend constant and stencil reference are not on this list — they persist.)
     */
    private fun resetPassBindings() {
        currentRenderPipeline = null
        boundGroups.clear()
        dirtyGroups.clear()
        indexBinding = null
        vertexBindings.clear()
        dirtyVertexSlots.clear()
    }

    /**
     * Right before a draw or dispatch, verifies every piece of state the pipeline requires and sends it down.
     *
     * Bind groups and vertex buffers are handled in one place because both are **state invalidated at
     * bundle boundaries**, so they must be checked at the same moment. Calling this one function when
     * adding a new draw op brings the isolation contract along automatically.
     *
     * Each draw op raises its own pipeline guard, with its name in the message, **before** this
     * function — the identical check below is a safety net for an op that forgot that guard, which is
     * why its message is generic.
     */
    private fun applyDrawState() {
        val requiredGroups: Set<Long>?
        val layoutGroupCount: Long?
        if (passState == PassState.Render) {
            val pipeline = currentRenderPipeline
                ?: throw WGPUError.validation("setPipeline is required before draw")
            requiredGroups = pipeline.info.requiredGroups
            layoutGroupCount = pipeline.info.layoutGroupCount
        } else {
            val pipeline = currentComputePipeline
                ?: throw WGPUError.validation("setPipeline is required before dispatch")
            requiredGroups = pipeline.info.requiredGroups
            layoutGroupCount = pipeline.info.layoutGroupCount
        }

        // Every group the layout requires must be bound. Without this check a draw silently uses
        // bindings a bundle left behind (or ones the pass set up earlier) — an encoder has no
        // "unbind", so `resetPassBindings()` alone does not actually isolate.
        // (A backend that supplies no metadata validates this itself.)
        if (requiredGroups != null) {
            for (groupIndex in requiredGroups.sorted()) {
                if (boundGroups[groupIndex] == null) {
                    throw WGPUError.validation(
                        "@group($groupIndex) required by the pipeline layout is not bound " +
                            "(bindings are invalidated around bundle execution — call setBindGroup again)"
                    )
                }
            }
        }

        // If a buffer held by a bind group is mapped, this draw is queue work too, so it is rejected.
        // (A group pins its buffers at creation, so a buffer mapped afterwards is caught here.)
        for (bound in boundGroups.values) {
            for (buffer in bound.group.buffers) {
                if (buffer.isMapped) {
                    throw WGPUError.validation(
                        "cannot draw with a bind group holding a mapped buffer (call unmap() first)"
                    )
                }
            }
        }

        // Groups bound beyond the current layout are held back. The spec ignores them (draw validity
        // looks only at the layout's own indices), but a backend that maps groups through the layout
        // has nowhere to put them, so a pass that switched from a 2-group pipeline to a 1-group one
        // would fail every later draw. A held group **stays dirty**, so a later pipeline whose layout
        // reaches it gets it then.
        // Every index inside the layout still goes down, empty slots included, so a non-empty group
        // bound at an empty slot is still rejected by the backend as incompatible. Without
        // `layoutGroupCount` the layout's length is unknown and "beyond" falls back to "above the
        // highest required index" (`requiredGroups` omits empty groups, so a trailing empty slot is
        // then treated as beyond). A group turns clean only once the backend accepted it — after a
        // throw the failed group (and those after it) stay pending, so each later draw sees the same
        // invalid state until setBindGroup/setPipeline fixes it.
        // (Null metadata: the backend validates natively and tolerates extras, so all go down.)
        if (dirtyGroups.isNotEmpty()) {
            val appliedGroupLimit = layoutGroupCount
                ?: requiredGroups?.let { (it.maxOrNull() ?: -1) + 1 }
                ?: Long.MAX_VALUE
            for (groupIndex in dirtyGroups.sorted()) {
                if (groupIndex >= appliedGroupLimit) continue
                val bound = boundGroups[groupIndex]
                if (bound == null) {
                    dirtyGroups.remove(groupIndex)
                    continue
                }
                backend.applyBindGroup(bound.group.raw, groupIndex, bound.offsets)
                dirtyGroups.remove(groupIndex)
            }
        }

        applyVertexBuffers()
    }

    /**
     * Right before a draw, checks the vertex buffers the pipeline requires are present and sends them down.
     *
     * The spec states that "if `vertex.buffers[slot]` is not null, `[[vertex_buffers]]` must contain
     * that slot". Without this check a bundle draws with vertex buffers the pass set up earlier, and
     * the pass draws with what the bundle set — both invalid code in a browser.
     */
    private fun applyVertexBuffers() {
        if (passState != PassState.Render) return
        val pipeline = currentRenderPipeline ?: return
        pipeline.info.requiredVertexSlots?.let { required ->
            for (slot in required.sorted()) {
                if (vertexBindings[slot] == null) {
                    throw WGPUError.validation(
                        "vertex buffer slot $slot required by the pipeline is not bound " +
                            "(bindings are invalidated around bundle execution — call setVertexBuffer again)"
                    )
                }
            }
        }
        if (dirtyVertexSlots.isEmpty()) return
        for (slot in dirtyVertexSlots.sorted()) {
            val binding = vertexBindings[slot] ?: continue
            backend.applyVertexBuffer(binding.buffer.raw, binding.offset, slot)
        }
        dirtyVertexSlots.clear()
    }

    private fun setVertexBuffer(command: WGPUSetVertexBufferCommand) {
        requireRenderPass()
        val slot = command.slot
        val buffer = unmappedBuffer(command.buffer, command.fieldPath("buffer"))
        // Not sent to the backend immediately — sending right before the draw is what makes bundle-boundary invalidation hold.
        vertexBindings[slot] = VertexBinding(buffer, command.offset)
        dirtyVertexSlots.add(slot)
    }

    private fun setIndexBuffer(command: WGPUSetIndexBufferCommand) {
        requireRenderPass()
        val buffer = unmappedBuffer(command.buffer, command.fieldPath("buffer"))
        val offset = command.offset
        // Sign and range whoever validates: at draw time the offset is folded into an unsigned
        // index-buffer offset (`offset + firstIndex × stride`), where a negative wraps.
        if (offset < 0 || offset > buffer.size) {
            throw WGPUError.validation(
                "index buffer offset ($offset) is outside the buffer size (${buffer.size}B)",
                command.fieldPath("offset"),
            )
        }
        // The spec's `size` argument bounds what `drawIndexed` may read; omitted, the rest of the buffer.
        var bytes = buffer.size - offset
        command.size?.let { size ->
            if (size < 0 || size > bytes) {
                throw WGPUError.validation(
                    "index buffer range exceeds the buffer — offset $offset + ${size}B > size ${buffer.size}B",
                    command.fieldPath("size"),
                )
            }
            bytes = size
        }
        indexBinding = IndexBinding(buffer, offset, command.format, command.indexStride, bytes)
    }

    /**
     * `[EnforceRange] GPUSize32` for one draw argument — whoever validates, since a negative count or
     * start crossing into the backend's unsigned draw arguments is 2^64 primitives, not an error.
     *
     * (iOS checks a draw's arguments as one array. Here it is one call per argument, so a draw —
     * there can be thousands in a frame — allocates nothing to be checked.)
     */
    private fun validateDrawArgument(name: String, value: Long, label: String, command: WGPUCommandFields) {
        if (value < 0 || value > maxUnsigned32) {
            throw WGPUError.validation(
                "$label: $name must be a non-negative 32-bit integer (got $value)",
                command.fieldPath(name),
            )
        }
    }

    /**
     * The one `setViewport` check that is not the validator's — finite values. (A NaN turned into an
     * integer downstream is a plausible-looking 0.)
     */
    private fun validateViewport(command: WGPUSetViewportCommand) {
        if (!(command.x.isFinite() && command.y.isFinite() && command.width.isFinite() &&
                command.height.isFinite() && command.minDepth.isFinite() && command.maxDepth.isFinite())
        ) {
            throw WGPUError.validation("setViewport arguments must be finite numbers", command.path)
        }
    }

    /**
     * The one `setScissorRect` check that is not the validator's — sign (the rect becomes unsigned in
     * the backend). The bound against the attachments is the validator's.
     */
    private fun validateScissorRect(command: WGPUSetScissorRectCommand) {
        if (command.x < 0 || command.y < 0 || command.width < 0 || command.height < 0) {
            throw WGPUError.validation(
                "setScissorRect arguments must not be negative " +
                    "(${command.x}, ${command.y}, ${command.width}x${command.height})",
                command.path,
            )
        }
    }

    private fun resolvedIndexBinding(binding: IndexBinding): WGPUResolvedIndexBinding =
        WGPUResolvedIndexBinding(binding.buffer.raw, binding.offset, binding.format, binding.stride)

    // --- Draw / dispatch ----------------------------------------------------------------------
    //
    // A draw or dispatch that does no work (a 0 vertex/index/instance/workgroup count) goes down to
    // the backend like any other: it is valid and a no-op in the spec, and the backend — a complete
    // WebGPU implementation — must see the call so **its** state validation still runs.

    private fun draw(command: WGPUDrawCommand) {
        requireRenderPass()
        // The pipeline guard sits **before** `applyDrawState()` — if the identical check inside it
        // threw first, this op-named message would be dead code that never ships (same for the draw family below).
        if (currentRenderPipeline == null) {
            throw WGPUError.validation("setPipeline is required before draw")
        }
        validateDrawArgument("vertexCount", command.vertexCount, "draw", command)
        validateDrawArgument("instanceCount", command.instanceCount, "draw", command)
        validateDrawArgument("firstVertex", command.firstVertex, "draw", command)
        validateDrawArgument("firstInstance", command.firstInstance, "draw", command)
        applyDrawState()
        backend.draw(command)
    }

    private fun drawIndexed(command: WGPUDrawIndexedCommand) {
        requireRenderPass()
        if (currentRenderPipeline == null) {
            throw WGPUError.validation("setPipeline is required before drawIndexed")
        }
        val indexBinding = indexBinding
            ?: throw WGPUError.validation("setIndexBuffer is required before drawIndexed")
        validateDrawArgument("indexCount", command.indexCount, "drawIndexed", command)
        validateDrawArgument("instanceCount", command.instanceCount, "drawIndexed", command)
        validateDrawArgument("firstIndex", command.firstIndex, "drawIndexed", command)
        validateDrawArgument("firstInstance", command.firstInstance, "drawIndexed", command)
        // `baseVertex` is the one signed argument (`GPUSignedOffset32`).
        if (command.baseVertex < Int.MIN_VALUE || command.baseVertex > Int.MAX_VALUE) {
            throw WGPUError.validation(
                "drawIndexed: baseVertex must be a 32-bit integer (got ${command.baseVertex})",
                command.fieldPath("baseVertex"),
            )
        }
        applyDrawState()
        backend.drawIndexed(command, resolvedIndexBinding(indexBinding))
    }

    private class IndirectArguments(val buffer: WGPUBackend.Buffer, val offset: Long)

    /**
     * Finds the indirect argument buffer.
     *
     * - Device capability is filtered first by the backend with its own context (`ensureIndirectSupported`).
     * - The buffer passes the mapping gate like any other queue use.
     * - Alignment, range and `INDIRECT` usage are the validator's.
     */
    private fun indirectArguments(command: WGPUIndirectCommand): IndirectArguments {
        backend.ensureIndirectSupported()
        val `object` = unmappedBuffer(command.indirectBuffer, command.fieldPath("indirectBuffer"))
        return IndirectArguments(`object`.raw, command.indirectOffset)
    }

    private fun drawIndirect(command: WGPUIndirectCommand) {
        requireRenderPass()
        // The argument buffer is resolved **before** `applyDrawState()` — a command that will be rejected
        // must not have already changed encoder state (all the more so because errors accumulate
        // without killing the frame).
        val arguments = indirectArguments(command)
        if (currentRenderPipeline == null) {
            throw WGPUError.validation("setPipeline is required before drawIndirect")
        }
        applyDrawState()
        backend.drawIndirect(arguments.buffer, arguments.offset)
    }

    private fun drawIndexedIndirect(command: WGPUIndirectCommand) {
        requireRenderPass()
        val arguments = indirectArguments(command)
        if (currentRenderPipeline == null) {
            throw WGPUError.validation("setPipeline is required before drawIndexedIndirect")
        }
        val indexBinding = indexBinding
            ?: throw WGPUError.validation("setIndexBuffer is required before drawIndexedIndirect")
        applyDrawState()
        backend.drawIndexedIndirect(arguments.buffer, arguments.offset, resolvedIndexBinding(indexBinding))
    }

    private fun dispatchWorkgroups(command: WGPUDispatchWorkgroupsCommand) {
        requireComputePass()
        if (currentComputePipeline == null) {
            throw WGPUError.validation("setPipeline is required before dispatchWorkgroups")
        }
        // A zero-sized grid is valid and dispatches nothing, but **the state is still validated** —
        // a missing bind group is an error whether or not any workgroup runs.
        applyDrawState()
        backend.dispatchWorkgroups(command)
    }

    private fun dispatchWorkgroupsIndirect(command: WGPUIndirectCommand) {
        requireComputePass()
        val arguments = indirectArguments(command)
        if (currentComputePipeline == null) {
            throw WGPUError.validation("setPipeline is required before dispatchWorkgroupsIndirect")
        }
        applyDrawState()
        backend.dispatchWorkgroupsIndirect(arguments.buffer, arguments.offset)
    }

    // --- Occlusion queries --------------------------------------------------------------------

    private fun beginOcclusionQuery(command: WGPUBeginOcclusionQueryCommand) {
        requireRenderPass()
        val index = command.queryIndex
        // Range, nesting and reuse within the pass are the validator's — the engine only keeps count.
        usedOcclusionQueries.add(index)
        backend.beginOcclusionQuery(index)
        openOcclusionQuery = index
    }

    private fun endOcclusionQuery() {
        requireRenderPass()
        val index = openOcclusionQuery
            ?: throw WGPUError.validation("endOcclusionQuery: no occlusion query is open")
        backend.endOcclusionQuery(index)
        openOcclusionQuery = null
    }

    // --- Render bundle execution --------------------------------------------------------------

    private fun executeBundles(command: WGPUExecuteBundlesCommand) {
        requireRenderPass()
        if (passFormats == null) {
            throw WGPUError.validation("executeBundles can only be used inside a render pass")
        }
        val bundles = command.bundles.map {
            registry.lookup<WGPUEngineRenderBundle>(it, "GPURenderBundle", command.fieldPath("bundles"))
        }
        try {
            backend.executeBundles(bundles.map { it.native })
        } finally {
            // The spec's "Reset the render pass binding state" (step 4) runs **unconditionally** —
            // including when the bundles throw. Omit it here and the pass commands that follow draw
            // holding the pipeline and bind groups the pass had before, shipping wrong pixels.
            resetPassBindings()
        }
    }

    // --- Copies -------------------------------------------------------------------------------

    private fun copyBufferToBuffer(command: WGPUCopyBufferToBufferCommand) {
        val source = unmappedBuffer(command.source, command.fieldPath("source"))
        val destination = unmappedBuffer(command.destination, command.fieldPath("destination"))
        val sourceOffset = command.sourceOffset
        val destinationOffset = command.destinationOffset
        // The spec's short form `copyBufferToBuffer(src, dst)` means "the rest of the source".
        // The JS shim fills it in, but the same default is given to anyone building the command stream
        // directly (native-only use) — matching the rule of `clearBuffer`.
        val size = command.size ?: maxOf(0, source.size - sourceOffset)
        if (size == 0L) return   // a zero-byte copy is a no-op
        // Negatives are not swallowed quietly — moving a negative into a GPU argument width is where
        // it turns into a huge unsigned value, so this rejection is minimal exception handling
        // whoever validates.
        if (sourceOffset < 0 || destinationOffset < 0 || size <= 0) {
            throw WGPUError.validation(
                "copyBufferToBuffer offsets and size cannot be negative " +
                    "(sourceOffset $sourceOffset, destinationOffset $destinationOffset, size $size)"
            )
        }
        backend.copyBufferToBuffer(source.raw, sourceOffset, destination.raw, destinationOffset, size)
    }

    /**
     * `clearBuffer` — fills a range of a buffer with zeros.
     *
     * The result matches pushing zeros through `writeBuffer`, but **it never builds a zero array on
     * the CPU and ships it across the bridge.** That difference is large on a compute path clearing a
     * big storage buffer every frame.
     */
    private fun clearBuffer(command: WGPUClearBufferCommand) {
        val `object` = unmappedBuffer(command.buffer, command.fieldPath("buffer"))
        val offset = command.offset
        // Spec: omitting size means through the end of the buffer.
        val size = command.size ?: maxOf(0, `object`.size - offset)
        if (size == 0L) return   // no-op
        // The same minimal exception handling as `copyBufferToBuffer`.
        if (offset < 0 || size <= 0) {
            throw WGPUError.validation(
                "clearBuffer's offset and size cannot be negative (got $offset, $size)"
            )
        }
        backend.clearBuffer(`object`.raw, offset, size)
    }

    private fun copyTextureToBuffer(command: WGPUCopyTextureToBufferCommand) {
        val source = command.source
        val destination = command.destination
        val texture = texture(source.texture, source.fieldPath("texture"))
        val buffer = unmappedBuffer(destination.buffer, destination.fieldPath("buffer"))
        val size = command.copySize
        val format = texture.format
        validateTexelCopyRegion(
            origin = source.origin, mipLevel = source.mipLevel, size = size, texture = texture,
            label = "copyTextureToBuffer", end = "source", path = source::fieldPath,
        )
        val layout = resolveLinearLayout(
            bytesPerRow = destination.bytesPerRow, rowsPerImage = destination.rowsPerImage,
            format = format, size = size, label = "copyTextureToBuffer", path = destination::fieldPath,
        )
        validateTexelCopyBufferRange(destination, "copyTextureToBuffer")
        if (size.width == 0L || size.height == 0L || size.depthOrArrayLayers == 0L) return   // no-op
        backend.copyTextureToBuffer(
            texture = texture.raw, slice = source.origin.z, mipLevel = source.mipLevel,
            origin = source.origin, size = size,
            buffer = buffer.raw, offset = destination.offset,
            bytesPerRow = layout.bytesPerRow,
            // Only one slice is copied, so `rowsPerImage` goes unused
            // (a known difference in `docs/COMMAND-STREAM.md`).
            bytesPerImage = checkedMultiply(
                layout.bytesPerRow, format.blockRows(size.height),
                "copyTextureToBuffer", destination.fieldPath("bytesPerRow"),
            ),
        )
    }

    private fun copyBufferToTexture(command: WGPUCopyBufferToTextureCommand) {
        val source = command.source
        val destination = command.destination
        val buffer = unmappedBuffer(source.buffer, source.fieldPath("buffer"))
        val texture = texture(destination.texture, destination.fieldPath("texture"))
        requireWritable(texture.isShared, "copyBufferToTexture", destination.fieldPath("texture"))
        val size = command.copySize
        val format = texture.format
        validateTexelCopyRegion(
            origin = destination.origin, mipLevel = destination.mipLevel, size = size, texture = texture,
            label = "copyBufferToTexture", path = destination::fieldPath,
        )
        val layout = resolveLinearLayout(
            bytesPerRow = source.bytesPerRow, rowsPerImage = source.rowsPerImage,
            format = format, size = size, label = "copyBufferToTexture", path = source::fieldPath,
        )
        validateTexelCopyBufferRange(source, "copyBufferToTexture")
        if (size.width == 0L || size.height == 0L || size.depthOrArrayLayers == 0L) return   // no-op
        backend.copyBufferToTexture(
            buffer = buffer.raw, offset = source.offset,
            bytesPerRow = layout.bytesPerRow,
            bytesPerImage = checkedMultiply(
                layout.bytesPerRow, format.blockRows(size.height),
                "copyBufferToTexture", source.fieldPath("bytesPerRow"),
            ),
            texture = texture.raw, slice = destination.origin.z, mipLevel = destination.mipLevel,
            origin = destination.origin, size = size,
        )
    }

    private fun copyTextureToTexture(command: WGPUCopyTextureToTextureCommand) {
        val source = texture(command.source.texture, command.source.fieldPath("texture"))
        val destination = texture(command.destination.texture, command.destination.fieldPath("texture"))
        requireWritable(destination.isShared, "copyTextureToTexture", command.destination.fieldPath("texture"))
        val size = command.copySize
        // Both ends are checked the same way every other texel copy is.
        validateTexelCopyRegion(
            origin = command.source.origin, mipLevel = command.source.mipLevel, size = size,
            texture = source, label = "copyTextureToTexture", end = "source", path = command.source::fieldPath,
        )
        validateTexelCopyRegion(
            origin = command.destination.origin, mipLevel = command.destination.mipLevel, size = size,
            texture = destination, label = "copyTextureToTexture", path = command.destination::fieldPath,
        )
        if (size.width == 0L || size.height == 0L || size.depthOrArrayLayers == 0L) return   // no-op
        backend.copyTextureToTexture(
            source = source.raw,
            sourceSlice = command.source.origin.z,
            sourceMipLevel = command.source.mipLevel,
            sourceOrigin = command.source.origin,
            destination = destination.raw,
            destinationSlice = command.destination.origin.z,
            destinationMipLevel = command.destination.mipLevel,
            destinationOrigin = command.destination.origin,
            size = command.copySize,
        )
    }

    /** Resolves query results into a buffer. */
    private fun resolveQuerySet(command: WGPUResolveQuerySetCommand) {
        val querySet = registry.lookup<WGPUEngineQuerySet>(
            command.querySet, "GPUQuerySet", command.fieldPath("querySet")
        )
        val destination = unmappedBuffer(command.destination, command.fieldPath("destination"))
        val first = command.firstQuery
        // Omitted means the rest of the query set — that needs its size, so it is filled here.
        val count = command.queryCount ?: (querySet.count - first)
        if (count == 0L) return   // no-op (the backend rejects a zero-byte copy)
        // A negative count passes through — the backend filters it as validation in its safe conversion.
        backend.resolveQuerySet(querySet.raw, first, count, destination.raw, command.destinationOffset)
    }

    // --- Debug markers ------------------------------------------------------------------------

    private fun pushDebugGroup(command: WGPUPushDebugGroupCommand) {
        if (passState != null) {
            backend.pushDebugGroup(command.groupLabel, WGPUDebugScope.Pass)
            encoderDebugDepth += 1
        } else {
            backend.pushDebugGroup(command.groupLabel, WGPUDebugScope.Frame)
            bufferDebugDepth += 1
        }
    }

    /** An unmatched `pop` is passed through — the backend validator raises the error for it. */
    private fun popDebugGroup() {
        if (passState != null) {
            encoderDebugDepth = maxOf(0, encoderDebugDepth - 1)
            backend.popDebugGroup(WGPUDebugScope.Pass)
        } else {
            bufferDebugDepth = maxOf(0, bufferDebugDepth - 1)
            // Call the backend only when there is pending work — otherwise there is nothing to attach to.
            if (backend.hasPendingWork) backend.popDebugGroup(WGPUDebugScope.Frame)
        }
    }

    // --- WebGPURuntime: queries and async -----------------------------------------------------

    /** Once the engine is closed this is the failure shape instead — the shim's `requestAdapter()` reads it as "no adapter". */
    override fun adapterInfo(): Map<String, Any?> = executionLock.withLock {
        if (closed) WGPUAssetLoading.failure(closedError()) else backend.adapterInfo()
    }

    /** `GPUShaderModule.getCompilationInfo()` — that module's compilation diagnostics. */
    override fun shaderCompilationInfo(handle: Long): Map<String, Any?> = executionLock.withLock {
        if (closed) return WGPUAssetLoading.failure(closedError())
        val module = registry.peek(WGPUHandle(handle)) as? WGPUEngineShaderModule
            ?: return WGPUAssetLoading.failure(
                WGPUError.validation("GPUShaderModule #$handle does not exist")
            )
        val messages = try {
            backend.compilationMessages(module.raw)
        } catch (error: Exception) {
            return WGPUAssetLoading.failure(wireError(error))
        }
        mapOf(
            "ok" to true,
            "messages" to messages.map { message ->
                mapOf<String, Any?>(
                    "message" to message.message,
                    "type" to message.type,
                    "lineNum" to message.lineNum,
                    "linePos" to message.linePos,
                    "offset" to message.offset,
                    "length" to message.length,
                )
            },
        )
    }

    /**
     * Reads buffer contents (corresponding to `GPUBuffer.mapAsync` + `getMappedRange`).
     *
     * While reading, this buffer is "unavailable" — if a write from the next frame overlaps the same
     * memory, which frame's values JS receives is not guaranteed (`WGPUEngineBuffer.isMapped`).
     *
     * A `MAP_WRITE` buffer is mapped **for writing** instead (`mapAsync(GPUMapMode.WRITE)` — the
     * backend's `mapBufferForWrite`): the result is its current contents, and `unmapBuffer`'s `data`
     * writes the mapping back.
     */
    override fun readBuffer(handle: Long, offset: Long, size: Long?, completion: (Map<String, Any?>) -> Unit) {
        // A rejection is delivered with the lock released; a result is delivered by the completion
        // wrapper, whenever the backend calls it.
        //
        // The handle is resolved **under the lock**, like a command's. (iOS resolves it first: there
        // the wrapper keeps its buffer alive. Here a `reset()` or `close()` on another thread releases
        // the buffer under this lock, and a wrapper looked up before it would reach the backend dead.)
        val rejection = executionLock.withLock {
            if (closed) return@withLock closedError()
            val target = try {
                registry.lookup<WGPUEngineBuffer>(WGPUHandle(handle), "GPUBuffer")
            } catch (error: WGPUError) {
                return@withLock error
            }
            beginMapping(target, WGPUHandle(handle), offset, size, completion)
        }
        if (rejection != null) completion(WGPUAssetLoading.failure(rejection))
    }

    /**
     * Sets up the mapping and hands the read to the backend — under the execution lock. Returns the
     * reason when the mapping was not set up (a failed mapAsync leaves the buffer unmapped in the
     * spec too), null once the backend owns delivering the result.
     */
    private fun beginMapping(
        target: WGPUEngineBuffer,
        handle: WGPUHandle,
        offset: Long,
        size: Long?,
        completion: (Map<String, Any?>) -> Unit,
    ): WGPUError? {
        if (target.isMapped) {
            return WGPUError.validation("GPUBuffer $handle is already mapped (call unmap() first)")
        }

        // These two arrive from the host as they are, so the arithmetic is exact rather than trusting
        // them to be wire-sized.
        val length: Long
        val end: Long
        try {
            length = size ?: Math.subtractExact(target.size, offset)
            end = Math.addExact(offset, length)
        } catch (_: ArithmeticException) {
            return WGPUError.validation(
                "readBuffer out of range — offset $offset + ${size ?: "the rest"} overflows " +
                    "(buffer size ${target.size}B)"
            )
        }
        if (offset < 0 || length < 0 || end > target.size) {
            return WGPUError.validation(
                "readBuffer out of range — offset $offset + ${length}B > buffer size ${target.size}B"
            )
        }
        // A MAP_WRITE buffer cannot also be MAP_READ (spec), so its only mapping is a write mapping —
        // its contents come back at unmap (`unmapBuffer`'s `data`). The JS shim rejects a READ on it.
        val forWrite = target.usage.contains(WGPUBufferUsage.MapWrite)
        if (forWrite) {
            if (offset % 8 != 0L || length % 4 != 0L) {
                return WGPUError.validation(
                    "mapAsync(GPUMapMode.WRITE)'s offset must be a multiple of 8 and its size a multiple of 4 " +
                        "(got $offset, ${length}B)"
                )
            }
            target.writeMappedRange = WGPUByteRange(offset, end)
        }
        target.isMapped = true
        target.mapGeneration += 1
        val generation = target.mapGeneration

        // Waiting on previously submitted GPU work is the backend's job. Completion arrives on an
        // arbitrary thread, so the wrapper retakes the lock — safe even when it arrives synchronously
        // during registration, because the lock is reentrant.
        noteReadbackStarted()
        // Read and written under the lock. One mapping is settled once, however often the backend
        // calls back — a second `noteReadbackFinished` would leave the outstanding count one short,
        // and the self-pump would stop with a readback still waiting.
        var settled = false
        val deliver: (WGPUResult<ByteArray>) -> Unit = deliver@{ result ->
            executionLock.withLock {
                if (settled) return@deliver
                settled = true
                noteReadbackFinished()
                // A mapping unmapped while pending is over: its completion may arrive after a newer mapping
                // began, so it must leave that one's state alone, and it reports failure whatever the backend
                // returned (the spec rejects it with an AbortError) — on every backend alike.
                if (target.mapGeneration != generation) {
                    val error = (result as? WGPUResult.Failure)?.error
                        ?: WGPUError.backend("mapAsync was aborted by unmap() before it completed")
                    completion(WGPUAssetLoading.failure(error))
                    return@deliver
                }
                when (result) {
                    is WGPUResult.Failure -> {
                        target.isMapped = false
                        target.writeMappedRange = null
                        completion(WGPUAssetLoading.failure(result.error))
                    }
                    // Carry the bytes straight through — Lynx turns a `ByteArray` into a JS `ArrayBuffer`.
                    // base64 would add 33% inflation plus a decoding loop on the JS side.
                    is WGPUResult.Success -> completion(
                        mapOf("ok" to true, "data" to result.value, "byteLength" to result.value.size.toLong())
                    )
                }
            }
        }
        try {
            if (forWrite) {
                backend.mapBufferForWrite(target.raw, offset, length, deliver)
            } else {
                backend.readBuffer(target.raw, offset, length, deliver)
            }
        } catch (error: Exception) {
            // The backend threw instead of delivering. Had it delivered first, the result already went out.
            if (settled) return null
            settled = true
            noteReadbackFinished()
            if (target.mapGeneration == generation) {
                target.isMapped = false
                target.writeMappedRange = null
            }
            return wireError(error)
        }
        return null
    }

    // --- Readback self-pump -------------------------------------------------------------------

    /** Outstanding readback count — read and written only under `executionLock`. */
    private var pendingReadbacks = 0
    private var readbackPumpRunning = false

    /**
     * For backends whose completions come only from `pumpEvents()` (Dawn), runs a self-pump while
     * readbacks are outstanding.
     *
     * The host's frame ticker runs **only in scenes where JS started the frame loop.** When a scene
     * without animation (a static check screen) issues `mapAsync`, nobody steps the pump and the
     * completion never arrived — not an error but **an endless wait**, with nothing happening on
     * screen. This is the discharge of what `WebGPURuntime.processEvents` requires: "completions must
     * arrive even with no ticker — have your own waiting mechanism". (A backend whose completions
     * arrive on their own has `needsEventPump` false and this whole path drops out at no cost.)
     *
     * Called under `executionLock`.
     */
    private fun noteReadbackStarted() {
        if (!backend.capabilities.needsEventPump) return
        pendingReadbacks += 1
        if (readbackPumpRunning) return
        readbackPumpRunning = true
        val pump = Thread({ runReadbackPump() }, "LynxWebGPU-readback-pump")
        pump.isDaemon = true
        try {
            pump.start()
        } catch (error: Throwable) {
            // No thread to be had. The readback stays registered; the next one tries the pump again.
            readbackPumpRunning = false
            WGPULog.runtime.error("Could not start the readback self-pump — ${describe(error)}")
        }
    }

    private fun runReadbackPump() {
        var spins = 0
        while (true) {
            val outstanding: Int
            val exhausted: Boolean
            val ended: Boolean
            executionLock.withLock {
                outstanding = pendingReadbacks
                spins += 1
                exhausted = spins >= readbackPumpMaxSpins
                // A closed engine has nothing left to pump: the backend settled what was waiting on
                // its way out, and no verb may follow `close()`.
                ended = closed
                if (outstanding > 0 && !exhausted && !ended) {
                    reportingLater { backend.pumpEvents() }
                } else {
                    // We put it down here — the outstanding counter is **deliberately left alone.**
                    // The next `readBuffer` stands the pump back up, so this is recoverable, and
                    // faking the counter to 0 would hide whether anything is really outstanding.
                    readbackPumpRunning = false
                }
            }
            if (outstanding == 0 || ended) return
            if (exhausted) {
                WGPULog.runtime.error(
                    "Stopping the readback self-pump — $outstanding outstanding completion(s) did not " +
                        "arrive within 30s (device loss, or the backend is dropping completion callbacks)"
                )
                return
            }
            // Rest with the lock released — it competes with the JS thread's execute only at 1ms intervals.
            try {
                Thread.sleep(1)
            } catch (_: InterruptedException) {
                // Nobody interrupts this thread on purpose; if it happens, step down the same
                // recoverable way a spin cap does rather than leave the flag claiming a pump runs.
                executionLock.withLock { readbackPumpRunning = false }
                return
            }
        }
    }

    /** Called under `executionLock` (inside the completion wrapper). */
    private fun noteReadbackFinished() {
        if (!backend.capabilities.needsEventPump) return
        pendingReadbacks -= 1
    }

    /**
     * Registers a texture made **outside the command stream** — a shared texture whose owner is
     * **outside this engine** — under a JS-issued handle, the same way `decodeImage` registers its result.
     *
     * The entry is marked shared: every write to it (copies into it, `writeTexture`, render attachments,
     * write-access storage bindings, format-changing views) is a validation error. Its removal —
     * `destroy`, `reset` — drops only this context's hold; the backend texture is shared and outlives
     * it while other contexts hold it, so the engine **never calls `release()` on it**
     * (`WGPUEngineTexture.release`). Whoever registered it owns releasing it.
     *
     * The engine's own `importSharedTexture` does not come through here — it shares a texture between
     * handles of this engine and counts their holds itself (`WGPUEngineSharedTexture`). This entry is
     * what iOS's runtime uses for its process-wide cache, and stays for a caller that shares a
     * texture some other way.
     *
     * @throws WGPUError when the engine is closed — nothing is registered.
     */
    fun registerSharedTexture(raw: WGPUBackend.Texture, handle: Long, format: WGPUTextureFormat, size: WGPUExtent3D) {
        executionLock.withLock {
            if (closed) throw closedError()
            register(
                WGPUEngineTexture(raw = raw, format = format, size = size, sampleCount = 1, isShared = true),
                WGPUHandle(handle),
            )
            releaseDiscarded()
        }
    }

    // --- importSharedTexture ------------------------------------------------------------------
    //
    // iOS keeps this outside the engine: its Metal runtime owns a process-wide cache keyed by
    // (device, key), fills a texture on a queue of its own, and only registers the result here
    // (`registerSharedTexture`). That works because every context there can be given the same
    // `MTLDevice`, and Metal is safe to call from any thread.
    //
    // Neither holds on Android. A runtime here creates its own Dawn device, a texture belongs to its
    // device, and nothing may touch that device outside this engine's execution lock. So the table
    // lives here, one per engine, and **"once per (device, key)" comes out as once per runtime**: two
    // views that import the same key each decode and upload their own copy. That is a limit of this
    // platform's device model, not a choice — what it costs and what would lift it are in
    // `docs/ANDROID.md` §5-1.
    //
    // The rest is the same contract as iOS: the first request decides the pixels, concurrent requests
    // for a key wait on the one decode, a failure reaches every waiter and leaves no entry, and the
    // texture goes with the last handle that holds it.

    /** Someone waiting for a key's texture — the handle to register it under, and who to tell. */
    private class SharedTextureWaiter(val handle: Long, val settle: (Map<String, Any?>) -> Unit)

    private sealed class SharedTextureSlot {
        /** The first request (which decides the pixels) and everyone waiting for it. */
        class Loading(val request: WGPUSharedTextureRequest) : SharedTextureSlot() {
            val waiters = ArrayList<SharedTextureWaiter>()
        }

        class Ready(val texture: WGPUEngineSharedTexture) : SharedTextureSlot()
    }

    /** Key → the texture some handle still holds, or the request making it. Under `executionLock`. */
    private val sharedTextures = HashMap<String, SharedTextureSlot>()
    private var sharedTextureMakeRuns = 0

    /** Shared textures some handle still holds. Requests in flight are not counted. */
    val liveSharedTextureCount: Int
        get() = executionLock.withLock { sharedTextures.values.count { it is SharedTextureSlot.Ready } }

    /** How many times a shared texture was actually made — the test probe for "decoded once". */
    internal val sharedTextureMakeCount: Int get() = executionLock.withLock { sharedTextureMakeRuns }

    /**
     * Called when a key comes back asking for different pixels than the request that made its entry
     * (`describesSamePixels`). The first texture is returned either way — this only makes the broken
     * key contract visible. Logs a warning; tests swap it. (iOS logs in debug builds only; this
     * module has no such switch.)
     */
    internal var warnSharedTextureConflict: (String) -> Unit = { WGPULog.runtime.warning(it) }

    /**
     * `importSharedTexture()` — the shared texture for `request.key`, registered read-only under
     * `handle` (see `WebGPURuntime.importSharedTexture`).
     *
     * `request.name` goes through `provider` on every call, before the table is consulted: a hit must
     * not skip the provider's access scope. On a miss those same bytes are decoded on the background
     * executor — straight to the target size, so the source never has to exist at full size in
     * memory (`WGPUImageDecoding.decodeAtSize`) — and the texture is created and filled under the
     * execution lock, like every other use of the backend. The upload is an ordinary queue write on
     * this engine's own device, so whatever batch samples the texture afterwards is ordered behind it.
     *
     * Alpha comes out **premultiplied**, as on iOS — the same bundle blends the same way on both.
     *
     * **`completion` is called exactly once on every path**, for every waiter: a decoder or a provider
     * that throws, an engine closed while the image was decoding, a waiter whose callback throws.
     */
    override fun importSharedTexture(
        handle: Long,
        request: WGPUSharedTextureRequest,
        provider: WGPUAssetProvider?,
        completion: (Map<String, Any?>) -> Unit,
    ) {
        val settled = AtomicBoolean(false)
        val settle = { payload: Map<String, Any?> ->
            if (settled.compareAndSet(false, true)) completion(payload)
        }
        val fail = { error: WGPUError -> settle(WGPUAssetLoading.failure(error)) }

        if (imageDecoder == null) {
            return fail(
                WGPUError.unsupported(
                    "this runtime was given no image decoder — importSharedTexture is not available " +
                        "(upload decoded pixels with writeTexture instead)"
                )
            )
        }
        if (provider == null) {
            return fail(WGPUError.validation("no asset provider — importSharedTexture resolves its url through one"))
        }
        // A provider that calls back twice starts one import, not two.
        val loaded = AtomicBoolean(false)
        try {
            provider.loadAsset(request.name) { result ->
                if (loaded.compareAndSet(false, true)) {
                    when (result) {
                        is WGPUResult.Success -> acquireSharedTexture(handle, request, result.value, settle)
                        is WGPUResult.Failure -> fail(result.error)
                    }
                }
            }
        } catch (error: Exception) {
            // Thrown after it called back: the import is already under way and answers for itself.
            if (loaded.compareAndSet(false, true)) fail(wireError(error))
        }
    }

    /** The table lookup — a hit registers on the spot, a miss starts the one decode for the key. */
    private fun acquireSharedTexture(
        handle: Long, request: WGPUSharedTextureRequest, data: ByteArray, settle: (Map<String, Any?>) -> Unit,
    ) {
        // What the locked section decided — answered, or started, with the lock given up.
        var answer: Map<String, Any?>? = null
        var started: SharedTextureSlot.Loading? = null
        var maxDimension = 0L
        try {
            executionLock.withLock {
                if (closed) throw closedError()
                when (val slot = sharedTextures[request.key]) {
                    is SharedTextureSlot.Ready -> {
                        warnIfConflicting(slot.texture.request, request)
                        registerSharedHold(slot.texture, handle)
                        releaseDiscarded()
                        answer = sharedTexturePayload(slot.texture)
                    }
                    is SharedTextureSlot.Loading -> {
                        warnIfConflicting(slot.request, request)
                        slot.waiters += SharedTextureWaiter(handle, settle)
                    }
                    null -> {
                        // Read before the slot exists — if the backend cannot say, nothing is left behind.
                        maxDimension = limit("maxTextureDimension2D", 8192)
                        val loading = SharedTextureSlot.Loading(request)
                        loading.waiters += SharedTextureWaiter(handle, settle)
                        sharedTextures[request.key] = loading
                        sharedTextureMakeRuns += 1
                        started = loading
                    }
                }
            }
        } catch (error: Exception) {
            settle(WGPUAssetLoading.failure(wireError(error)))
            return
        }
        answer?.let(settle)
        val loading = started ?: return
        try {
            backgroundExecutor.execute { makeSharedTexture(loading, data, maxDimension) }
        } catch (error: Exception) {
            // The executor refused the task.
            failSharedTexture(loading, wireError(error))
        }
    }

    /** The miss path, on the background executor: decode with the lock free, then create and fill under it. */
    private fun makeSharedTexture(loading: SharedTextureSlot.Loading, data: ByteArray, maxDimension: Long) {
        val request = loading.request
        val bitmap = try {
            decodeSharedTexture(request, data, maxDimension)
        } catch (error: Throwable) {
            // `Throwable` on purpose: an image too large for the heap is an `OutOfMemoryError`, and
            // the promises waiting on this must still settle.
            failSharedTexture(loading, wireError(error))
            return
        }

        val waiters: List<SharedTextureWaiter>
        val answer: Map<String, Any?>
        executionLock.withLock {
            waiters = ArrayList(loading.waiters)
            answer = try {
                // The engine may have been closed while this was decoding.
                if (closed) throw closedError()
                val texture = uploadSharedTexture(request, bitmap)
                sharedTextures[request.key] = SharedTextureSlot.Ready(texture)
                for (waiter in waiters) registerSharedHold(texture, waiter.handle)
                sharedTexturePayload(texture)
            } catch (error: Throwable) {
                // No entry — the next request decodes again.
                if (sharedTextures[request.key] === loading) sharedTextures.remove(request.key)
                WGPUAssetLoading.failure(wireError(error))
            }
            releaseDiscarded()
        }
        settleSharedTexture(waiters, answer)
    }

    /** A decode that never produced a texture — the same error for every waiter, and no entry left. */
    private fun failSharedTexture(loading: SharedTextureSlot.Loading, error: WGPUError) {
        val waiters = executionLock.withLock {
            // No entry — the next request decodes again (a missing file may have arrived since).
            if (sharedTextures[loading.request.key] === loading) sharedTextures.remove(loading.request.key)
            ArrayList(loading.waiters)
        }
        settleSharedTexture(waiters, WGPUAssetLoading.failure(error))
    }

    /** Outside the lock, and one waiter's callback throwing does not cost the others their answer. */
    private fun settleSharedTexture(waiters: List<SharedTextureWaiter>, answer: Map<String, Any?>) {
        for (waiter in waiters) {
            try {
                waiter.settle(answer)
            } catch (error: Exception) {
                WGPULog.runtime.error("An importSharedTexture callback threw — ${describe(error)}")
            }
        }
    }

    /**
     * The CPU half — the checks iOS's `WGPUSharedTextureUpload` makes, in the same order and with the
     * same text, then the decode at the target size. No lock is held.
     */
    private fun decodeSharedTexture(
        request: WGPUSharedTextureRequest, data: ByteArray, limit: Long,
    ): WGPUImageBitmapObject {
        val decoder = imageDecoder ?: throw WGPUError.unsupported("this runtime was given no image decoder")
        if (data.isEmpty()) {
            throw WGPUError.validation("importSharedTexture: '${request.name}' is empty")
        }
        val undecodable = {
            WGPUError.validation(
                "importSharedTexture could not decode '${request.name}' " +
                    "(${data.size}B — unsupported format or corrupt data)"
            )
        }
        val source = try {
            decoder.pixelSize(data)
        } catch (error: WGPUError) {
            // The decoder's own wording does not say which asset it was.
            throw if (error.kind == WGPUError.Kind.Validation) undecodable() else error
        }
        if (source.width <= 0 || source.height <= 0) throw undecodable()
        // A requested axis is checked before anything is derived from it: bounded by the limit, the
        // derived axis stays inside `Long` (`targetSize`), and the error names the axis the caller gave.
        for ((field, value) in listOf("resizeWidth" to request.resizeWidth, "resizeHeight" to request.resizeHeight)) {
            if (value != null && (value < 1 || value > limit)) {
                throw WGPUError.validation(
                    "importSharedTexture: $field must be between 1 and maxTextureDimension2D ($limit) — got $value"
                )
            }
        }
        val target = request.targetSize(source.width, source.height)
        if (target.width > limit || target.height > limit) {
            throw WGPUError.validation(
                "importSharedTexture: ${target.width}x${target.height} exceeds maxTextureDimension2D ($limit) " +
                    "— pass resizeWidth/resizeHeight"
            )
        }
        val bitmap = decoder.decodeAtSize(data, target.width, target.height)
        // What comes back is taken at its word only as far as it can be checked: these numbers size a
        // texture and an upload.
        val rowBytes = bitmap.width * 4
        val validSize = bitmap.width in 1..limit && bitmap.height in 1..limit
        if (!validSize || bitmap.bytesPerRow < rowBytes ||
            bitmap.pixels.size.toLong() < bitmap.bytesPerRow * (bitmap.height - 1) + rowBytes
        ) {
            throw WGPUError.backend(
                "importSharedTexture: the image decoder returned a ${bitmap.width}x${bitmap.height} image " +
                    "with ${bitmap.pixels.size}B at ${bitmap.bytesPerRow}B per row"
            )
        }
        // The texture's contract is premultiplied alpha, whatever the decoder chose to hand back.
        if (!bitmap.premultiplied) WGPUAlphaConversion.Premultiply.apply(bitmap.pixels)
        return bitmap
    }

    /** The GPU half — one texture, filled once. Under `executionLock`, with the engine open. */
    private fun uploadSharedTexture(
        request: WGPUSharedTextureRequest, bitmap: WGPUImageBitmapObject,
    ): WGPUEngineSharedTexture {
        val size = WGPUExtent3D(bitmap.width, bitmap.height)
        // `COPY_DST` is for the one upload below. JS is told `TEXTURE_BINDING | COPY_SRC`, and every
        // write through a handle is refused whatever the usage says (`requireWritable`).
        val usage = WGPUTextureUsage.TextureBinding or WGPUTextureUsage.CopySrc or WGPUTextureUsage.CopyDst
        val descriptor = WGPUTextureDescriptor(
            WGPUValueReader(
                mapOf(
                    "size" to listOf(bitmap.width, bitmap.height),
                    "format" to WGPUTextureFormat.Rgba8unorm.rawValue,
                    "usage" to usage.rawValue,
                    "label" to (request.label ?: "shared:${request.key}"),
                )
            )
        )
        // What the validator raised before this (a resize, a readback) is not this import's — it
        // keeps its way to the next batch's `errors`.
        for (earlier in backend.drainImmediateDiagnostics()) gpuFailures.report(earlier)
        val raw = backend.makeTexture(descriptor)
        try {
            backend.writeTexture(
                raw, bitmap.pixels, 0, WGPUOrigin3D(), size,
                mipLevel = 0, bytesPerRow = bitmap.bytesPerRow, rowsPerImage = bitmap.height,
            )
            // A natively validating backend reports through its sink, not by throwing.
            backend.drainImmediateDiagnostics().firstOrNull()?.let { throw it }
        } catch (error: Throwable) {
            release(raw)
            throw error
        }
        return WGPUEngineSharedTexture(raw, request, size, ::forgetSharedTexture)
    }

    /** One more handle on a shared texture, with the hold that handle gives back. Under `executionLock`. */
    private fun registerSharedHold(texture: WGPUEngineSharedTexture, handle: Long) {
        texture.retain()
        register(
            WGPUEngineTexture(
                raw = texture.raw, format = WGPUTextureFormat.Rgba8unorm, size = texture.size,
                sampleCount = 1, isShared = true, sharedHold = texture,
            ),
            WGPUHandle(handle),
        )
    }

    /** The last handle let go — the key is free, and the next request for it decodes again. Under `executionLock`. */
    private fun forgetSharedTexture(texture: WGPUEngineSharedTexture) {
        val slot = sharedTextures[texture.request.key]
        if (slot is SharedTextureSlot.Ready && slot.texture === texture) sharedTextures.remove(texture.request.key)
    }

    private fun sharedTexturePayload(texture: WGPUEngineSharedTexture): Map<String, Any?> = mapOf(
        "ok" to true, "width" to texture.size.width, "height" to texture.size.height,
        "format" to WGPUTextureFormat.Rgba8unorm.rawValue,
    )

    private fun warnIfConflicting(existing: WGPUSharedTextureRequest, incoming: WGPUSharedTextureRequest) {
        if (existing.describesSamePixels(incoming)) return
        fun describe(request: WGPUSharedTextureRequest): String =
            "'${request.name}' at ${request.resizeWidth ?: "auto"}x${request.resizeHeight ?: "auto"}"
        warnSharedTextureConflict(
            "importSharedTexture: key '${incoming.key}' was made from ${describe(existing)} and is now asked " +
                "for ${describe(incoming)} — the first texture is returned. Put everything that changes " +
                "the pixels (source, version, size) into the key."
        )
    }

    /**
     * Decodes an encoded image and registers it as the object standing in for `ImageBitmap` (JS `createImageBitmap`).
     *
     * **The handle is issued by JS** — the same rule as the command stream. Decoding is slow, so it
     * happens on the background executor and only registration runs inside the execution lock.
     *
     * **`completion` is called exactly once on every path** — a decoder that throws something other
     * than a `WGPUError`, an `OutOfMemoryError` from a huge image, an asset provider that calls back
     * twice or throws after calling back. Slipping out would leave the JS `createImageBitmap()`
     * promise unsettled forever, stopping the app there without even an error.
     */
    override fun decodeImage(
        handle: Long,
        data: ByteArray?,
        name: String?,
        options: WGPUImageDecodeOptions,
        provider: WGPUAssetProvider?,
        completion: (Map<String, Any?>) -> Unit,
    ) {
        val settled = AtomicBoolean(false)
        val settle = { payload: Map<String, Any?> ->
            if (settled.compareAndSet(false, true)) completion(payload)
        }
        val fail = { error: WGPUError -> settle(WGPUAssetLoading.failure(error)) }

        val decoder = imageDecoder
            ?: return fail(
                WGPUError.unsupported(
                    "this runtime was given no image decoder — createImageBitmap is not available " +
                        "(upload decoded pixels with writeTexture instead)"
                )
            )
        // The decoded size is capped at what a texture can hold — a resize to 2^31 overflows the
        // row arithmetic, and a decoder-bomb header asks for an allocation no heap can give.
        val maxDimension = try {
            executionLock.withLock {
                if (closed) throw closedError()
                limit("maxTextureDimension2D", 8192)
            }
        } catch (error: Exception) {
            return fail(wireError(error))
        }
        val resizeWidth = options.resizeWidth
        val resizeHeight = options.resizeHeight
        if (resizeWidth != null && (resizeWidth <= 0 || resizeWidth > maxDimension) ||
            resizeHeight != null && (resizeHeight <= 0 || resizeHeight > maxDimension)
        ) {
            return fail(
                WGPUError.validation(
                    "resizeWidth/resizeHeight must be between 1 and $maxDimension " +
                        "(got ${resizeWidth ?: "-"}x${resizeHeight ?: "-"})"
                )
            )
        }
        val decodeOptions = options.withMaxDimension(maxDimension)
        val finish = { bytes: ByteArray ->
            try {
                backgroundExecutor.execute {
                    val outcome = try {
                        val bitmap = decoder.decode(bytes, decodeOptions)
                        executionLock.withLock {
                            // The engine may have been closed while this was decoding.
                            if (closed) throw closedError()
                            register(bitmap, WGPUHandle(handle))
                            releaseDiscarded()
                        }
                        mapOf<String, Any?>("ok" to true, "width" to bitmap.width, "height" to bitmap.height)
                    } catch (error: Throwable) {
                        // `Throwable` on purpose: an image too large for the heap is an
                        // `OutOfMemoryError`, and the promise waiting on this must still settle.
                        WGPUAssetLoading.failure(wireError(error))
                    }
                    settle(outcome)
                }
            } catch (error: Exception) {
                // The executor refused the task.
                fail(wireError(error))
            }
        }

        if (data != null) {
            finish(data)
        } else if (name != null) {
            if (provider == null) {
                return fail(WGPUError.validation("no asset provider — pass the image bytes directly"))
            }
            try {
                provider.loadAsset(name) { result ->
                    when (result) {
                        is WGPUResult.Success -> finish(result.value)
                        is WGPUResult.Failure -> fail(result.error)
                    }
                }
            } catch (error: Exception) {
                fail(wireError(error))
            }
        } else {
            fail(WGPUError.validation("createImageBitmap needs image bytes or an asset name"))
        }
    }

    // --- WebGPURuntime: canvas ----------------------------------------------------------------
    //
    // iOS has one registration here (`attachCanvas(identifier:layer:)`): the element owns its layer
    // from first to last. On Android the canvas — the name JS addresses, and what JS configured — and
    // the platform surface under it have different lifetimes. The surface appears a frame or two
    // after the element, and is destroyed and recreated every time the app is backgrounded; JS
    // meanwhile calls `configure()` once, right after mount, usually **before the first surface**.
    // So an entry can exist with no surface, and keeps its configuration across surfaces. It can
    // even exist before its element does: whichever of `attachCanvas`, `setCanvasSurface` and the
    // `configureCanvas` op arrives first makes it.
    //
    // Every backend call below takes the execution lock like every other verb (the `WGPUBackend`
    // contract — "a backend needs no lock of its own"). They arrive from the main thread while
    // `execute` may be mid-batch on the JS thread. Because the engine releases surfaces explicitly,
    // the lock is taken **before** the entry is read wherever a surface goes to the backend — an
    // entry read first could name a surface another thread releases in between.
    //
    // Lock order: `executionLock`, then `canvasLock` — never the reverse — and no backend call is
    // made with `canvasLock` held. An entry is immutable; a change replaces it in one critical
    // section, so a surface is taken out of the table by exactly one caller.

    private class CanvasEntry(
        /** The backend surface — null while the canvas has no platform surface under it. */
        val raw: WGPUBackend.Surface?,
        val pacesFrames: Boolean,
        /** What JS last passed to `configure()` — applied again to every new surface. */
        val configuration: WGPUCanvasConfiguration?,
    )

    private val canvases = HashMap<String, CanvasEntry>()

    /**
     * The element exists. An entry may already be there — made by a `configureCanvas` that outran the
     * element (see there) — and is left as it is, configuration included.
     */
    override fun attachCanvas(identifier: String) {
        // Read without the execution lock, so this never waits out a batch. An attach that slips past
        // a `close()` leaves an entry nothing will use — every call that would is turned away there.
        if (closed) return
        canvasLock.withLock {
            if (identifier !in canvases) canvases[identifier] = CanvasEntry(null, false, null)
        }
    }

    /**
     * Puts a platform surface under a canvas — the first one, or the next after the app came back.
     *
     * **A negative size is ignored silently**, like `resizeCanvas`: there is no channel to return an
     * error here, and the next callback comes back with a proper value.
     */
    override fun setCanvasSurface(identifier: String, surface: Any, width: Long, height: Long) {
        if (!isUsableDrawableSize(width, height)) return
        executionLock.withLock {
            // No device to build a surface on. The platform surface stays the element's, untouched.
            if (closed) return
            // Take the surface that was there, leaving the canvas and what JS configured in place.
            // A surface can arrive for a canvas nobody attached; it is taken in all the same.
            val previous = canvasLock.withLock {
                val entry = canvases[identifier]
                canvases[identifier] = CanvasEntry(null, entry?.pacesFrames ?: false, entry?.configuration)
                entry?.raw
            }
            if (previous != null) retireSurface(previous, identifier)

            val creation = try {
                backend.makeSurface(identifier, surface, width, height)
            } catch (error: Exception) {
                // Nowhere to return it — it rides out in the next batch's `errors`. The canvas stays
                // without a surface, which `getCurrentTexture` reports in its own words.
                gpuFailures.report(wireError(error))
                return
            }
            // Read in the same critical section that stores the surface, so it is the configuration
            // of this moment. A canvas detached while the surface was being built is not brought back.
            var stored = false
            val configuration = canvasLock.withLock {
                val entry = canvases[identifier] ?: return@withLock null
                canvases[identifier] = CanvasEntry(creation.surface, creation.pacesFrames, entry.configuration)
                stored = true
                entry.configuration
            }
            if (!stored) {
                release(creation.surface)
                return
            }
            // Only surfaces with a swapchain are paced — an offscreen one cannot fall behind.
            if (creation.pacesFrames) frameCoordinator.track(identifier)
            // JS configured this canvas once and will not do it again for a new surface.
            if (configuration != null) {
                reportingLater { backend.configureSurface(creation.surface, configuration) }
            }
        }
    }

    /**
     * The platform surface is going away. Its backend surface is released **before this returns** —
     * the platform frees the window right after — together with the frame acquired from it, if one
     * was still waiting to be presented. The canvas and its configuration stay.
     */
    override fun releaseCanvasSurface(identifier: String) {
        executionLock.withLock {
            // `close()` already released every surface — the promise above is kept.
            if (closed) return
            val surface = canvasLock.withLock {
                val entry = canvases[identifier] ?: return@withLock null
                canvases[identifier] = CanvasEntry(null, entry.pacesFrames, entry.configuration)
                entry.raw
            }
            // A canvas with nothing to draw on must not hold frame ticks back; the next surface
            // starts its count again.
            frameCoordinator.forget(identifier)
            if (surface != null) retireSurface(surface, identifier)
        }
    }

    /**
     * Stops every use of a canvas's surface and releases it **now**, not at the end of a batch: the
     * frame acquired from it is handed back and its handles expire first, then the surface goes.
     */
    private fun retireSurface(surface: WGPUBackend.Surface, identifier: String) {
        abandonFrame(identifier)
        releaseDiscarded()
        release(surface)
    }

    /**
     * Gives up a canvas's acquired, never-presented frame — outside a batch, so a failure waits for
     * the next batch's `errors`.
     */
    private fun abandonFrame(canvas: String) {
        reportingLater { backend.discardAcquiredFrame(canvas) }
        expireFrame(canvas)
    }

    override fun attachOffscreenCanvas(identifier: String, width: Long, height: Long) {
        if (!isUsableDrawableSize(width, height)) {
            throw WGPUError.validation("the offscreen canvas size is not valid (${width}x$height)")
        }
        executionLock.withLock {
            if (closed) throw closedError()
            val creation = backend.makeOffscreenSurface(identifier, width, height)
            registerSurface(creation.surface, identifier, creation.pacesFrames)
        }
    }

    /**
     * Whether a value is usable as a surface size — **non-negative.** (iOS also has NaN and infinity
     * to turn away; an integer size has only its sign.)
     *
     * Sizes come from UI layout, so the moment an app leaks a strange value is a crash — not
     * something to guard per backend, so it is guarded once here.
     */
    private fun isUsableDrawableSize(width: Long, height: Long): Boolean = width >= 0 && height >= 0

    /**
     * Registers a backend-built surface directly — the channel for custom surfaces (test doubles, …).
     *
     * It replaces the whole entry, as on iOS: a surface registered this way starts unconfigured. A
     * surface that was there before is released, after the frame acquired from it is given up.
     *
     * @throws WGPUError when the engine is closed — the surface is not taken, and stays the caller's
     *   to release.
     */
    fun registerSurface(surface: WGPUBackend.Surface, identifier: String, pacesFrames: Boolean) {
        executionLock.withLock {
            if (closed) throw closedError()
            val previous = canvasLock.withLock {
                canvases.put(identifier, CanvasEntry(surface, pacesFrames, null))?.raw
            }
            if (previous != null && previous !== surface) {
                abandonFrame(identifier)
                discard(previous)
                releaseDiscarded()
            }
            // Only surfaces with a swapchain are paced — an offscreen one cannot fall behind.
            if (pacesFrames) frameCoordinator.track(identifier)
        }
    }

    override fun detachCanvas(identifier: String) {
        val removed = canvasLock.withLock { canvases.remove(identifier) }
        // Leaving a dead canvas's counter behind would block frame ticks forever.
        frameCoordinator.forget(identifier)
        // A frame acquired but never presented would otherwise be held **for good**: the reclaim in
        // `getCurrentTexture` only fires when the same canvas asks again, which a detached canvas
        // never does — the texture sits in the backend (worse, the next global present would put an
        // undrawn frame on a dead surface) and its handle stays in the registry. Detach is the last
        // moment this canvas can clean up after itself.
        // Under the execution lock: this can come from any thread (the element's teardown), while the
        // frame bookkeeping and the backend are otherwise only touched by `execute`.
        executionLock.withLock {
            // A canvas that outlived `close()` (an element torn down after its runtime) held nothing:
            // every surface went then.
            if (closed) return
            abandonFrame(identifier)
            discard(removed?.raw)
            releaseDiscarded()
        }
    }

    /**
     * Updates the drawable size — **unusable values are ignored silently**, and so is a canvas with
     * no surface under it (the next surface arrives with its own size).
     *
     * Negatives are common during layout (a frame before measurement, say). There is no channel to
     * return an error here either (no return value), so ignoring is the only right handling — the
     * next layout comes back with a proper value.
     */
    override fun resizeCanvas(identifier: String, width: Long, height: Long) {
        if (!isUsableDrawableSize(width, height)) return
        executionLock.withLock {
            if (closed) return
            val surface = surfaceEntry(identifier)?.raw ?: return
            reportingLater { backend.resizeSurface(surface, width, height) }
        }
    }

    /**
     * The backend surface under a canvas right now, or null. Only safe to use while nothing can
     * release it — a test, or a caller that owns the canvas's lifetime.
     */
    fun surface(identifier: String): WGPUBackend.Surface? = surfaceEntry(identifier)?.raw

    private fun surfaceEntry(identifier: String): CanvasEntry? = canvasLock.withLock { canvases[identifier] }

    /** Only the canvas lock — never the execution lock — so the main thread does not wait out a batch. */
    override fun canvasConfiguration(identifier: String): WGPUCanvasConfiguration? =
        surfaceEntry(identifier)?.configuration

    /** Every attached canvas, with or without a surface. */
    val registeredSurfaceIdentifiers: List<String>
        get() = canvasLock.withLock { canvases.keys.sorted() }

    override fun canvasInfo(identifier: String): Map<String, Any?> = executionLock.withLock {
        if (closed) return WGPUAssetLoading.failure(closedError())
        val entry = surfaceEntry(identifier)
            ?: return WGPUAssetLoading.failure(
                WGPUError.validation(
                    "canvas '$identifier' does not exist (registered: " +
                        "${registeredSurfaceIdentifiers.joinToString(", ")})"
                )
            )
        try {
            val surface = entry.raw
            if (surface == null) {
                // No surface yet (or not right now): a size a frame loop already has to skip, and the
                // format JS asked for — or, before any `configure()`, the one it would be told to ask for.
                val format = entry.configuration?.format?.rawValue
                    ?: backend.adapterInfo()["preferredCanvasFormat"] as? String
                    ?: WGPUTextureFormat.Bgra8unorm.rawValue
                return mapOf("ok" to true, "width" to 0L, "height" to 0L, "format" to format)
            }
            val report = backend.surfaceReport(surface)
            mapOf(
                "ok" to true,
                "width" to report.width,
                "height" to report.height,
                "format" to report.format.rawValue,
            )
        } catch (error: Exception) {
            WGPUAssetLoading.failure(wireError(error))
        }
    }

    override fun readCanvasPixels(identifier: String): WGPUPixelReadback = executionLock.withLock {
        if (closed) throw closedError()
        val surface = surfaceEntry(identifier)?.raw
            ?: throw WGPUError.validation(
                "canvas '$identifier' is not an offscreen surface — its pixels cannot be read"
            )
        backend.readPixels(surface, identifier)
    }

    // --- WebGPURuntime: frames and lifetime ---------------------------------------------------

    /** Whether every registered surface can take a new frame — `frameCoordinator` does the accounting. */
    override val isReadyForNextFrame: Boolean get() = frameCoordinator.isReadyForNextFrame

    /**
     * Asynchronous completion pump — the frame ticker calls it **every tick, on the main thread.**
     *
     * **Using `tryLock` is the point.** The backend API may not be thread-safe, so it has to be
     * serialized under the same lock as `execute` (see `WebGPURuntime`); but taking the lock outright
     * makes the main thread wait for the JS thread's entire batch encode — a UI hitch on any heavy
     * frame. The contract states the pump is "not something correctness depends on, only a way to
     * narrow the latency bound" (same document), so a held lock means skipping this tick. `execute`
     * is driving the backend at that moment anyway, and the next tick is close behind.
     *
     * Readback starvation in a configuration with no ticker at all is prevented not by this path but
     * by the self-pump in `noteReadbackStarted()`.
     */
    override fun processEvents() {
        if (!executionLock.tryLock()) return
        try {
            // A frame loop the leaving page restarted can still tick after `close()`.
            if (!closed) reportingLater { backend.pumpEvents() }
        } finally {
            executionLock.unlock()
        }
    }

    /**
     * Discards every GPU object (leaving the page, and so on).
     *
     * Canvases belong to the UI tree, so a canvas with a surface stays, surface and all. What goes is
     * what the page that is leaving put there: **every stored configuration** (it was made with a
     * device that no longer exists, and the next page calls `configure()` again), and **every entry
     * with no surface** — among them the ownerless ones a `configureCanvas` makes when it arrives
     * after its element was already detached (the same two-thread race as at mount, at teardown).
     * Nothing else would ever remove those, and the next page using the same canvas id would get
     * the old page's configuration applied to its first surface. An element that is still alive
     * loses nothing: its next `setCanvasSurface` makes the entry again.
     *
     * (A batch that arrives after this `reset()` can still leave such an entry behind — that much is
     * not closed here.)
     */
    override fun reset() {
        executionLock.withLock {
            // Nothing is left to discard, and the backend may not be called.
            if (closed) return
            for (`object` in registry.removeAll()) {
                if (pendingReleaseSet.add(`object`)) pendingReleases.add(`object`)
            }
            canvasLock.withLock {
                val entries = canvases.entries.iterator()
                while (entries.hasNext()) {
                    val entry = entries.next()
                    val canvas = entry.value
                    if (canvas.raw == null) {
                        entries.remove()
                    } else if (canvas.configuration != null) {
                        entry.setValue(CanvasEntry(canvas.raw, canvas.pacesFrames, null))
                    }
                }
            }
            errorScopes.discardAll()
            // Mid-frame state goes too — leaving it would make the next device's first frame try to
            // present a dead surface texture.
            acquiredFrames.clear()
            frameScopedHandles.clear()
            drawnCanvases.clear()
            gpuFailures.drain()
            reportingLater { backend.reset() }
            releaseDiscarded()
        }
    }

    /**
     * Ends the engine's life: every canvas is detached, every GPU object discarded, and then the
     * backend itself is closed (`WGPUBackend.close`) — **in one critical section**, so a batch running
     * on another thread finishes first and one that arrives afterwards finds the engine closed.
     *
     * **From then on every entry turns its caller away without touching the backend**: a batch answers
     * with a top-level failure, a query or an asynchronous call with the same error, and the calls
     * that return nothing do nothing. That is this engine's to guarantee, not the caller's to arrange.
     * The page whose runtime this is can still be calling: Lynx stops a view's JS thread some time
     * after `LynxView.destroy()` returns, so batches keep arriving on the host's GPU thread — and
     * behind the bindings a closed device is a dead pointer, not a validation error. (0.8.0-rc2 had
     * no such state; a `createShaderModule` that arrived after the close ended the process.)
     *
     * **The canvases go first.** `reset()` deliberately leaves them alone — a canvas belongs to the UI
     * tree, not to the page's GPU objects — so a surface still held here would never get its
     * `release()` once the device under it is gone: its swapchain and its hold on the native window
     * would simply be abandoned. Elements normally detach themselves before this is called (the view
     * is destroyed first); this covers the ones that have not, and an offscreen canvas has no element
     * to do it at all.
     *
     * Called from inside a running batch — out of a callback that batch itself ran — it takes effect
     * when the batch has made its last backend call.
     *
     * Idempotent. No iOS counterpart: there nothing is closed — the backend goes with its last
     * reference, and a batch still queued holds one.
     */
    fun close() {
        executionLock.withLock {
            if (closed || closeRequested) return
            if (batchDepth > 0) {
                closeRequested = true
                return
            }
            shutDown()
        }
    }

    /** [close] itself — under `executionLock`, with no batch running. */
    private fun shutDown() {
        closeRequested = false
        try {
            for (identifier in registeredSurfaceIdentifiers) detachCanvas(identifier)
            reset()
        } finally {
            // Whatever the teardown above ran into, the backend is closed and nothing follows it.
            closed = true
            try {
                backend.close()
            } catch (error: Exception) {
                WGPULog.runtime.error("Closing the backend failed — ${describe(error)}")
            }
        }
    }

    val liveObjectCount: Int get() = registry.count

    companion object {
        /** The largest `GPUSize32` / `GPUIntegerCoordinate` — WebIDL `[EnforceRange] unsigned long`. */
        private const val maxUnsigned32: Long = 0xFFFF_FFFFL

        /**
         * The largest value a `GPUSize32`/`GPUIntegerCoordinate` can carry. Anything JS sends above it
         * is a validation error (WebIDL `[EnforceRange] unsigned long`) — and it is also what keeps the
         * products of the copy arithmetic small: two values at most 2^32 multiply to at most 2^64,
         * which the exact multiplication catches, while 2^53 × 2^53 would not even be representable.
         */
        private const val maxCopyValue: Long = 0xFFFF_FFFFL

        /**
         * Spin cap for the self-pump (1ms per turn × this count = about 30 seconds).
         *
         * A safeguard so the pump thread does not spin forever when a completion **never arrives**
         * (device loss, or a backend dropping the callback). Without a cap that thread burns CPU and
         * takes `executionLock` every turn, slowing the JS thread too — the cause is elsewhere but the
         * symptom spreads.
         */
        private const val readbackPumpMaxSpins = 30_000

        private val backgroundThreadNumber = AtomicInteger(0)

        /**
         * Where images are decoded unless the host supplies an executor — daemon threads, made on
         * demand and let go when idle, shared by every engine in the process.
         */
        private val defaultBackgroundExecutor: Executor by lazy {
            Executors.newCachedThreadPool { task ->
                Thread(task, "LynxWebGPU-background-${backgroundThreadNumber.incrementAndGet()}").apply {
                    isDaemon = true
                }
            }
        }
    }
}
