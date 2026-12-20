package org.lynxwebgpu.core

/**
 * The composite objects the engine stores in the registry — **a backend object plus the metadata
 * the engine's bookkeeping needs.**
 *
 * Facts such as size, usage and format are carved in here at creation time rather than asked of the
 * backend object — a backend may have no query API at all, and the contracts differ where one exists.
 *
 * Mutable state such as `isMapped` is read and written **only under the engine's execution lock.**
 *
 * The Kotlin counterpart of iOS's `WGPUEngineObjects.swift`, with one addition forced by the JVM:
 * [WGPUEngineObject.release]. On iOS, dropping the wrapper drops the backend reference (ARC). Here
 * nothing does that implicitly, so the engine releases a wrapper explicitly when its handle is
 * destroyed, displaced, expires with its frame, or the device is reset.
 */
interface WGPUEngineObject {
    /** Releases the backend object this wrapper owns. Called by the engine exactly once. */
    fun release()
}

class WGPUEngineBuffer(
    val raw: WGPUBackend.Buffer,
    val size: Long,
    val usage: WGPUBufferUsage,
) : WGPUEngineObject {
    /**
     * Whether it is currently mapped to the CPU (between `mapAsync` and `unmap`) — the spec's
     * "unavailable". The engine's mapping gate is what keeps such a buffer out of queue work.
     */
    var isMapped = false

    /**
     * The buffer range `[writeMappedStart, writeMappedEnd)` of the current **write** mapping
     * (`mapAsync(GPUMapMode.WRITE)` or `mappedAtCreation`) — the only range `unmapBuffer`'s `data` may
     * be written back into. Null while unmapped or mapped for reading. (iOS: `writeMappedRange`.)
     */
    var writeMappedRange: WGPUByteRange? = null

    /**
     * Bumped at every mapping request and every unmap — a `readBuffer` completion carrying an older
     * value belongs to a mapping that was already released (unmap while pending, then mapped again),
     * so it must not touch the current mapping's state.
     */
    var mapGeneration = 0L

    override fun release() = raw.release()
}

/** A half-open byte range `[lowerBound, upperBound)` — iOS's `Range<Int>`. */
data class WGPUByteRange(val lowerBound: Long, val upperBound: Long)

class WGPUEngineTexture(
    val raw: WGPUBackend.Texture,
    val format: WGPUTextureFormat,
    val size: WGPUExtent3D,
    val sampleCount: Long,
    /** Needed to bound a copy's `mipLevel` and its per-level extent before the backend sees it. */
    val mipLevelCount: Long = 1,
    val dimension: WGPUTextureDimension = WGPUTextureDimension.TwoD,
    /**
     * The canvas this surface texture came from — null for a regular texture. Non-null means the
     * handle expires once the frame is presented, and views of it inherit the same canvas scope (so a
     * per-canvas expiry can pick them out).
     */
    val drawableCanvas: String? = null,
    /**
     * A shared texture (`importSharedTexture`) — **read-only** in this context, and **not owned by
     * this handle**: releasing the handle must not tear the texture down.
     */
    val isShared: Boolean = false,
    /**
     * This handle's hold on a texture the engine itself shares between handles (the hold was taken
     * on this wrapper's behalf) — given back at `release()`. Null for a shared texture whose owner is
     * outside the engine (`registerSharedTexture`), and for every texture that is not shared.
     */
    val sharedHold: WGPUEngineSharedTexture? = null,
) : WGPUEngineObject {
    val isDrawable: Boolean get() = drawableCanvas != null

    override fun release() {
        when {
            sharedHold != null -> sharedHold.release()
            !isShared -> raw.release()
        }
    }
}

/**
 * One texture behind `importSharedTexture` — decoded and uploaded once for its key, and held by
 * every handle that imported that key from the same engine.
 *
 * iOS keeps the equivalent (`WGPUSharedTexture`) alive by reference: each registry entry holds it
 * strongly, the cache holds it weakly, and it goes with the last entry. Nothing counts references
 * here, so the holds are counted: one per handle — the texture's, and each view made from it —
 * taken with [retain] when the handle is registered and given back when the engine releases that
 * handle's wrapper. The last one to go releases the backend texture and tells the engine, which
 * forgets the key — the next request decodes again.
 *
 * Read and written only under the engine's execution lock, like every other piece of its bookkeeping.
 */
class WGPUEngineSharedTexture internal constructor(
    val raw: WGPUBackend.Texture,
    /**
     * The request that made it. Later requests under the same key get this texture whatever they
     * asked for (the key contract — `WGPUSharedTextureRequest`).
     */
    val request: WGPUSharedTextureRequest,
    val size: WGPUExtent3D,
    private val onLastRelease: (WGPUEngineSharedTexture) -> Unit,
) {
    var holders = 0
        private set

    fun retain() {
        holders += 1
    }

    fun release() {
        if (holders == 0) return
        holders -= 1
        if (holders > 0) return
        // The table entry goes first: whatever the backend release runs into, no later request may
        // be handed a texture that is on its way out.
        onLastRelease(this)
        raw.release()
    }
}

class WGPUEngineTextureView(
    val raw: WGPUBackend.TextureView,
    val format: WGPUTextureFormat,
    val sampleCount: Long,
    /**
     * The extent of the view's base mip level — what a render pass measures its attachments, viewport
     * and scissor against. Zero when unknown.
     */
    val width: Long = 0,
    val height: Long = 0,
    /** A view of a shared texture — inherits its read-only rule. */
    val isShared: Boolean = false,
    /**
     * A view of a texture the engine shares between handles holds it as well (taken on this
     * wrapper's behalf) — as on iOS, where a view outlives its texture's `destroy` and keeps the
     * cache entry with it, so a re-import does not put a second copy in memory.
     */
    val sharedHold: WGPUEngineSharedTexture? = null,
) : WGPUEngineObject {
    override fun release() {
        try {
            raw.release()
        } finally {
            sharedHold?.release()
        }
    }
}

class WGPUEngineSampler(val raw: WGPUBackend.Sampler) : WGPUEngineObject {
    override fun release() = raw.release()
}

class WGPUEngineShaderModule(val raw: WGPUBackend.ShaderModule) : WGPUEngineObject {
    override fun release() = raw.release()
}

class WGPUEngineBindGroupLayout(
    val raw: WGPUBackend.BindGroupLayout,
    entries: List<WGPUBindGroupLayoutEntry>?,
) : WGPUEngineObject {
    /**
     * For a layout whose entries we know, kept sorted by binding. Null for a native derived layout (a
     * backend whose `getBindGroupLayout` cannot hand back entries) — entry matching is then skipped
     * and left to backend validation.
     */
    val entries: List<WGPUBindGroupLayoutEntry>? = entries?.sortedBy { it.binding }

    fun entry(binding: Long): WGPUBindGroupLayoutEntry? = entries?.firstOrNull { it.binding == binding }

    override fun release() = raw.release()
}

class WGPUEnginePipelineLayout(
    val raw: WGPUBackend.PipelineLayout,
    /** Each group's layout entries (null where they are unknown). */
    val groupEntries: List<List<WGPUBindGroupLayoutEntry>?> = emptyList(),
) : WGPUEngineObject {
    override fun release() = raw.release()
}

class WGPUEngineBindGroup(
    val raw: WGPUBackend.BindGroup,
    /**
     * Buffers this group holds — needed to check "is it mapped?" right before a draw (the group pins
     * its buffers at creation, so a buffer mapped afterwards is caught there).
     */
    val buffers: List<WGPUEngineBuffer>,
) : WGPUEngineObject {
    override fun release() = raw.release()
}

class WGPUEngineRenderPipeline(
    val raw: WGPUBackend.RenderPipeline,
    val info: WGPURenderPipelineInfo,
) : WGPUEngineObject {
    override fun release() = raw.release()
}

class WGPUEngineComputePipeline(
    val raw: WGPUBackend.ComputePipeline,
    val info: WGPUComputePipelineInfo,
) : WGPUEngineObject {
    override fun release() = raw.release()
}

class WGPUEngineQuerySet(
    val raw: WGPUBackend.QuerySet,
    val type: WGPUQueryType,
    val count: Long,
) : WGPUEngineObject {
    override fun release() = raw.release()

    companion object {
        /** Size of one result — both kinds are `u64` (spec and backends agree). */
        const val resultStride: Long = 8
    }
}

/**
 * `GPURenderBundle` — a bundle the backend recorded natively at creation.
 *
 * iOS also keeps the command list for backends that have to replay it (Metal has no bundle object).
 * This engine assumes native bundles (`WGPUBackendCapabilities.supportsNativeRenderBundles`), so only
 * the native object and the descriptor it was declared with are kept.
 */
class WGPUEngineRenderBundle(
    val native: WGPUBackend.RenderBundle,
    val descriptor: WGPURenderBundleDescriptor,
) : WGPUEngineObject {
    override fun release() = native.release()

    companion object {
        /**
         * Commands allowed inside a bundle, exactly as the spec lists them — viewport, scissor, blend
         * constant, stencil reference, copies and nested bundles cannot go in a bundle.
         *
         * Debug markers **can** — the spec's `GPURenderBundleEncoder` includes `GPUDebugCommandsMixin`.
         * Omit them and a single marker rejects the whole bundle, with the user unlikely to guess that
         * the marker was the cause.
         */
        val allowedOps: Set<String> = setOf(
            "setPipeline", "setBindGroup", "setVertexBuffer", "setIndexBuffer",
            "draw", "drawIndexed", "drawIndirect", "drawIndexedIndirect",
            "pushDebugGroup", "popDebugGroup", "insertDebugMarker",
        )

        /**
         * Checks the command list against the ops a bundle may contain (the spec's
         * `GPURenderBundleEncoder` op set). Run **before** decoding the commands for native recording.
         */
        fun validateOps(commands: List<WGPUValueReader>) {
            for (command in commands) {
                val op = command.requiredString("op")
                if (op !in allowedOps) {
                    throw WGPUError.validation(
                        "'$op' cannot go in a render bundle (allowed: ${allowedOps.sorted().joinToString(", ")})",
                        command.fieldPath("op"),
                    )
                }
            }
        }
    }
}
