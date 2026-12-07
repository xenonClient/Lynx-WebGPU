package org.lynxwebgpu.core

/**
 * The **decoded result** of one command-stream op.
 *
 * Where `WGPUDescriptors.kt` carries the spec's `GPU*Descriptor` dictionaries, this file
 * carries **the op's own arguments** (`draw`'s `vertexCount`, `copyBufferToBuffer`'s offsets, …).
 *
 * Why they are separate — if the interpreter read fields straight from the reader, **decoding and
 * backend encoding would fuse into one function.** Swapping the backend would then mean rewriting the
 * decoding too, and the field names shared by JS and native would scatter across the code, so fixing
 * one side still compiles on both — silent drift (`CLAUDE.md`: "type checking does not catch
 * command-stream field names"). Gathered here, names have a single source and the backend receives
 * **values only**.
 *
 * Two rules:
 * - **Defaults that depend on an object are not filled here.** Anything needing a registry lookup
 *   — `copyBufferToBuffer`'s `size` (the rest of the source), say — stays `null` for the interpreter.
 * - **Value conversions the spec mandates happen here.** Backend-independent rules such as WebIDL's
 *   `u32` modulo conversion or rejecting a negative workgroup count must be identical on every
 *   backend.
 *
 * The Kotlin counterpart of iOS's `WGPUCommands.swift` — the field names read off the wire are the
 * same strings, in the same order.
 */
interface WGPUCommandFields {
    /** Position within the command stream (`commands[3]`). The root of the path a late validation attaches. */
    val path: String

    /** Path of one field under this command (`commands[3].size`). */
    fun fieldPath(key: String): String = if (path.isEmpty()) key else "$path.$key"
}

// --- Object creation -------------------------------------------------------------------------

/**
 * One `create*` op — a **JS-issued handle** paired with the spec descriptor.
 *
 * Client-issued handles are the premise of this design (see `WGPUHandle`), so every creation op
 * carries an extra `id` field the spec does not have — and that name lives in **this one place**.
 *
 * `decode` builds the descriptor from the same reader (`::WGPUBufferDescriptor`). It is all this type
 * knows about a descriptor — which is why adding a `create*` op needs no interpreter change. (iOS
 * states the same requirement as the `WGPUDecodableDescriptor` protocol; a Kotlin interface cannot
 * require a constructor, so the decoder is passed in.)
 */
class WGPUCreateCommand<Descriptor> : WGPUCommandFields {
    val id: WGPUHandle
    val descriptor: Descriptor
    override val path: String

    constructor(reader: WGPUValueReader, decode: (WGPUValueReader) -> Descriptor) {
        id = reader.requiredHandle("id")
        descriptor = decode(reader)
        path = reader.path
    }
}

/** `device.createTextureView()` — the source texture handle rides outside the descriptor. */
class WGPUCreateTextureViewCommand : WGPUCommandFields {
    val id: WGPUHandle
    val texture: WGPUHandle
    val descriptor: WGPUTextureViewDescriptor
    override val path: String

    constructor(reader: WGPUValueReader) {
        id = reader.requiredHandle("id")
        texture = reader.requiredHandle("texture")
        descriptor = WGPUTextureViewDescriptor(reader)
        path = reader.path
    }
}

/**
 * `bundleEncoder.finish()` — **stores the command list as values** and replays it into a render pass.
 *
 * This is the only place holding readers directly. The bundle contract is "same result as encoding
 * directly", so what must be stored is **the commands themselves**, not decoded values. Readers are
 * immutable, so replaying never changes the original.
 */
class WGPUCreateRenderBundleCommand : WGPUCommandFields {
    val id: WGPUHandle
    val commands: List<WGPUValueReader>
    val descriptor: WGPURenderBundleDescriptor
    override val path: String

    constructor(reader: WGPUValueReader) {
        id = reader.requiredHandle("id")
        commands = reader.requiredObjects("commands")
        descriptor = WGPURenderBundleDescriptor(reader)
        path = reader.path
    }
}

// --- Shared copy arguments -------------------------------------------------------------------

/** Spec `GPUTexelCopyTextureInfo` — the texture end of a copy. */
class WGPUTexelCopyTextureInfo : WGPUCommandFields {
    val texture: WGPUHandle
    val mipLevel: Long
    val origin: WGPUOrigin3D
    override val path: String

    constructor(reader: WGPUValueReader) {
        texture = reader.requiredHandle("texture")
        mipLevel = reader.int("mipLevel", 0)
        origin = reader.origin("origin")
        path = reader.path
    }
}

/**
 * Spec `GPUTexelCopyBufferInfo` — the buffer end of a copy.
 *
 * `bytesPerRow` and `rowsPerImage` may be omitted, and their defaults **require knowing the texture
 * format** (in block formats a row is blocks, not pixels). So they stay null here.
 */
class WGPUTexelCopyBufferInfo : WGPUCommandFields {
    val buffer: WGPUHandle
    val offset: Long
    val bytesPerRow: Long?
    val rowsPerImage: Long?
    override val path: String

    constructor(reader: WGPUValueReader) {
        buffer = reader.requiredHandle("buffer")
        offset = reader.int("offset", 0)
        bytesPerRow = reader.optionalInt("bytesPerRow")
        rowsPerImage = reader.optionalInt("rowsPerImage")
        path = reader.path
    }
}

// --- Resources and queue ---------------------------------------------------------------------

/** `queue.writeBuffer()`. */
class WGPUWriteBufferCommand : WGPUCommandFields {
    val buffer: WGPUHandle
    val data: ByteArray
    val bufferOffset: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        buffer = reader.requiredHandle("buffer")
        data = reader.requiredData("data")
        bufferOffset = reader.int("bufferOffset", 0)
        path = reader.path
    }
}

/** `queue.writeTexture()`. */
class WGPUWriteTextureCommand : WGPUCommandFields {
    val texture: WGPUHandle
    val data: ByteArray

    /** `GPUTexelCopyBufferLayout.offset` — the byte in `data` the upload starts at. */
    val offset: Long
    val mipLevel: Long
    val origin: WGPUOrigin3D
    val size: WGPUExtent3D
    val bytesPerRow: Long?
    val rowsPerImage: Long?
    override val path: String

    constructor(reader: WGPUValueReader) {
        texture = reader.requiredHandle("texture")
        data = reader.requiredData("data")
        offset = reader.int("offset", 0)
        mipLevel = reader.int("mipLevel", 0)
        origin = reader.origin("origin")
        size = reader.requiredExtent("size")
        bytesPerRow = reader.optionalInt("bytesPerRow")
        rowsPerImage = reader.optionalInt("rowsPerImage")
        path = reader.path
    }
}

/**
 * The source of `queue.copyExternalImageToTexture()` (spec `GPUCopyExternalImageSourceInfo`).
 *
 * `flipY` here flips at **copy time** — separate from `createImageBitmap`'s `flipY` (decode time).
 */
class WGPUExternalImageSource : WGPUCommandFields {
    val image: WGPUHandle
    val origin: WGPUOrigin3D
    val flipY: Boolean
    override val path: String

    constructor(reader: WGPUValueReader) {
        image = reader.requiredHandle("source")
        origin = reader.origin("origin")
        flipY = reader.bool("flipY", false)
        path = reader.path
    }
}

/**
 * `queue.copyExternalImageToTexture()`.
 *
 * The spec's destination is `GPUCopyExternalImageDestInfo` — `GPUTexelCopyTextureInfo` plus two members.
 * The texture end is decoded as the shared `WGPUTexelCopyTextureInfo` and the two extra members sit on
 * the command, read from the same `destination` object.
 */
class WGPUCopyExternalImageCommand : WGPUCommandFields {
    val source: WGPUExternalImageSource
    val destination: WGPUTexelCopyTextureInfo

    /**
     * Spec `GPUCopyExternalImageDestInfo.premultipliedAlpha` (default false) — whether the texels
     * **written** carry premultiplied alpha. The bitmap carries its own state; the copy converts when
     * the two differ.
     */
    val premultipliedAlpha: Boolean

    /**
     * Spec `GPUCopyExternalImageDestInfo.colorSpace` (default `srgb`). Decoded over the whole spec enum;
     * the engine carries out only `srgb`.
     */
    val colorSpace: WGPUPredefinedColorSpace

    /** Omitted means **the whole remainder of the image** — that needs the image size, so it stays null. */
    val copySize: WGPUExtent3D?
    override val path: String

    constructor(reader: WGPUValueReader) {
        source = WGPUExternalImageSource(reader.requiredObject("source"))
        val destinationReader = reader.requiredObject("destination")
        destination = WGPUTexelCopyTextureInfo(destinationReader)
        premultipliedAlpha = destinationReader.bool("premultipliedAlpha", false)
        colorSpace = destinationReader.enumValue("colorSpace", WGPUPredefinedColorSpace.Srgb)
        copySize = reader.extent("copySize")
        path = reader.path
    }
}

/** An op taking just one handle (`destroy`). */
class WGPUDestroyCommand : WGPUCommandFields {
    val id: WGPUHandle
    override val path: String

    constructor(reader: WGPUValueReader) {
        id = reader.requiredHandle("id")
        path = reader.path
    }
}

/**
 * `buffer.unmap()`.
 *
 * A write mapping (`mapAsync(GPUMapMode.WRITE)`) carries its bytes back here — the JS mapping is a copy,
 * so `data` is what the app wrote, to be stored at buffer offset `offset` (the mapping's start when omitted).
 */
class WGPUUnmapBufferCommand : WGPUCommandFields {
    val buffer: WGPUHandle
    val offset: Long?
    val data: ByteArray?
    override val path: String

    constructor(reader: WGPUValueReader) {
        buffer = reader.requiredHandle("buffer")
        offset = reader.optionalInt("offset")
        data = reader.optionalData("data")
        path = reader.path
    }
}

/** `pipeline.getBindGroupLayout(index)`. */
class WGPUGetBindGroupLayoutCommand : WGPUCommandFields {
    val id: WGPUHandle
    val pipeline: WGPUHandle
    val index: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        id = reader.requiredHandle("id")
        pipeline = reader.requiredHandle("pipeline")
        index = reader.requiredInt("index")
        path = reader.path
    }
}

// --- Error scopes ----------------------------------------------------------------------------

/** `device.pushErrorScope(filter)`. */
class WGPUPushErrorScopeCommand : WGPUCommandFields {
    val filter: WGPUErrorFilter
    override val path: String

    constructor(reader: WGPUValueReader) {
        path = reader.path
        filter = reader.requiredEnum<WGPUErrorFilter>("filter")
    }
}

// --- Canvas ----------------------------------------------------------------------------------

/** `context.getCurrentTexture()`. */
class WGPUGetCurrentTextureCommand : WGPUCommandFields {
    val id: WGPUHandle
    val canvas: String
    override val path: String

    constructor(reader: WGPUValueReader) {
        id = reader.requiredHandle("id")
        canvas = reader.requiredString("canvas")
        path = reader.path
    }
}

// --- Pass state ------------------------------------------------------------------------------

/** `pass.setPipeline()` — shared by render and compute (the open pass decides which). */
class WGPUSetPipelineCommand : WGPUCommandFields {
    val pipeline: WGPUHandle
    override val path: String

    constructor(reader: WGPUValueReader) {
        pipeline = reader.requiredHandle("pipeline")
        path = reader.path
    }
}

/** `pass.setBindGroup()`. */
class WGPUSetBindGroupCommand : WGPUCommandFields {
    val index: Long
    val bindGroup: WGPUHandle
    val dynamicOffsets: List<Long>
    override val path: String

    constructor(reader: WGPUValueReader) {
        index = reader.requiredInt("index")
        bindGroup = reader.requiredHandle("bindGroup")
        // Absent means empty — the shim omits the field when there are no offsets. A present but
        // unreadable array is an error (WebIDL `[EnforceRange]`): reading it as empty would hide a
        // NaN/Infinity offset behind a misleading "too few dynamic offsets" later.
        dynamicOffsets = if (reader.has("dynamicOffsets")) reader.integers("dynamicOffsets") else emptyList()
        path = reader.path
    }
}

/** `pass.setVertexBuffer()`. */
class WGPUSetVertexBufferCommand : WGPUCommandFields {
    val slot: Long
    val buffer: WGPUHandle
    val offset: Long

    /** The spec's fourth argument — the bytes bound from `offset`; null means the rest of the buffer. */
    val size: Long?
    override val path: String

    constructor(reader: WGPUValueReader) {
        slot = reader.requiredInt("slot")
        buffer = reader.requiredHandle("buffer")
        offset = reader.int("offset", 0)
        size = reader.optionalInt("size")
        path = reader.path
    }
}

/** `pass.setIndexBuffer()`. */
class WGPUSetIndexBufferCommand : WGPUCommandFields {
    val buffer: WGPUHandle
    val format: WGPUIndexFormat
    val offset: Long

    /**
     * The spec's fourth argument — the bytes bound from `offset`; null means the rest of the buffer.
     * Bounds what `drawIndexed` may read.
     */
    val size: Long?
    override val path: String

    /** Bytes per index — used to turn `firstIndex` into a byte offset. */
    val indexStride: Long get() = if (format == WGPUIndexFormat.Uint16) 2 else 4

    constructor(reader: WGPUValueReader) {
        buffer = reader.requiredHandle("buffer")
        format = reader.requiredEnum<WGPUIndexFormat>("format")
        offset = reader.int("offset", 0)
        size = reader.optionalInt("size")
        path = reader.path
    }
}

/** `pass.setViewport()`. */
class WGPUSetViewportCommand : WGPUCommandFields {
    val x: Double
    val y: Double
    val width: Double
    val height: Double
    val minDepth: Double
    val maxDepth: Double
    override val path: String

    constructor(reader: WGPUValueReader) {
        x = reader.double("x", 0.0)
        y = reader.double("y", 0.0)
        width = reader.requiredDouble("width")
        height = reader.requiredDouble("height")
        minDepth = reader.double("minDepth", 0.0)
        maxDepth = reader.double("maxDepth", 1.0)
        path = reader.path
    }
}

/** `pass.setScissorRect()`. */
class WGPUSetScissorRectCommand : WGPUCommandFields {
    val x: Long
    val y: Long
    val width: Long
    val height: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        x = reader.int("x", 0)
        y = reader.int("y", 0)
        width = reader.requiredInt("width")
        height = reader.requiredInt("height")
        path = reader.path
    }
}

/** `pass.setBlendConstant()`. */
class WGPUSetBlendConstantCommand : WGPUCommandFields {
    val color: WGPUColor
    override val path: String

    constructor(reader: WGPUValueReader) {
        color = reader.color("color", WGPUColor.transparent)
        path = reader.path
    }
}

/** `pass.setStencilReference()`. */
class WGPUSetStencilReferenceCommand : WGPUCommandFields {
    /**
     * A `u32`, always within 0...0xFFFFFFFF — **WebIDL's `u32` conversion (modulo) is completed here.**
     * Left to each backend, a single `setStencilReference(-1)` becomes whatever that backend's
     * narrowing does with a negative (on iOS a non-truncating conversion trapped the runtime —
     * violating this library's contract that "bad arguments never kill the process", `WGPUError.kt`).
     */
    val reference: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        reference = reader.int("reference", 0) and 0xFFFF_FFFFL
        path = reader.path
    }
}

// --- Draw and dispatch -----------------------------------------------------------------------

/** `pass.draw()`. */
class WGPUDrawCommand : WGPUCommandFields {
    val vertexCount: Long
    val instanceCount: Long
    val firstVertex: Long
    val firstInstance: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        vertexCount = reader.requiredInt("vertexCount")
        instanceCount = reader.int("instanceCount", 1)
        firstVertex = reader.int("firstVertex", 0)
        firstInstance = reader.int("firstInstance", 0)
        path = reader.path
    }
}

/** `pass.drawIndexed()`. */
class WGPUDrawIndexedCommand : WGPUCommandFields {
    val indexCount: Long
    val instanceCount: Long
    val firstIndex: Long
    val baseVertex: Long
    val firstInstance: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        indexCount = reader.requiredInt("indexCount")
        instanceCount = reader.int("instanceCount", 1)
        firstIndex = reader.int("firstIndex", 0)
        baseVertex = reader.int("baseVertex", 0)
        firstInstance = reader.int("firstInstance", 0)
        path = reader.path
    }
}

/**
 * Shared arguments of the three indirect ops (`drawIndirect`, `drawIndexedIndirect`,
 * `dispatchWorkgroupsIndirect`). The actual argument values live in a GPU buffer, invisible here.
 */
class WGPUIndirectCommand : WGPUCommandFields {
    val indirectBuffer: WGPUHandle
    val indirectOffset: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        indirectBuffer = reader.requiredHandle("indirectBuffer")
        indirectOffset = reader.int("indirectOffset", 0)
        path = reader.path
    }
}

/** `pass.dispatchWorkgroups()`. */
class WGPUDispatchWorkgroupsCommand : WGPUCommandFields {
    val x: Long
    val y: Long
    val z: Long
    override val path: String

    /** Whether this dispatch launches no workgroup at all. */
    val isEmpty: Boolean get() = x == 0L || y == 0L || z == 0L

    constructor(reader: WGPUValueReader) {
        // Values are kept as given — **0 is valid and dispatches nothing** (only an omitted count
        // defaults to 1). Raising 0 to 1 would run the shader once for `ceil(n / 64)` with n = 0.
        // Skipping an empty grid (some backends assert on one — Metal does) is the engine's job, after
        // state validation. The spec types these `GPUSize32` (`[EnforceRange] unsigned long`), so a
        // negative never reaches a browser's encoder; the per-device upper bound
        // (`maxComputeWorkgroupsPerDimension`) is the engine's.
        x = reader.int("x", 1)
        y = reader.int("y", 1)
        z = reader.int("z", 1)
        path = reader.path
        for ((key, value) in listOf("x" to x, "y" to y, "z" to z)) {
            if (value < 0) {
                throw WGPUError.validation(
                    "a workgroup count must be >= 0 (got $value)", reader.fieldPath(key)
                )
            }
        }
    }
}

/** `pass.executeBundles()`. */
class WGPUExecuteBundlesCommand : WGPUCommandFields {
    val bundles: List<WGPUHandle>
    override val path: String

    constructor(reader: WGPUValueReader) {
        bundles = reader.handles("bundles")
        path = reader.path
    }
}

// --- Queries ---------------------------------------------------------------------------------

/** `pass.beginOcclusionQuery()`. */
class WGPUBeginOcclusionQueryCommand : WGPUCommandFields {
    val queryIndex: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        queryIndex = reader.requiredInt("queryIndex")
        path = reader.path
    }
}

/** `encoder.resolveQuerySet()`. */
class WGPUResolveQuerySetCommand : WGPUCommandFields {
    val querySet: WGPUHandle
    val firstQuery: Long

    /** Omitted means **the rest of the query set** — that needs its size, so it stays null. */
    val queryCount: Long?
    val destination: WGPUHandle
    val destinationOffset: Long
    override val path: String

    constructor(reader: WGPUValueReader) {
        querySet = reader.requiredHandle("querySet")
        firstQuery = reader.int("firstQuery", 0)
        queryCount = reader.optionalInt("queryCount")
        destination = reader.requiredHandle("destination")
        destinationOffset = reader.int("destinationOffset", 0)
        path = reader.path
    }
}

// --- Copies ----------------------------------------------------------------------------------

/** `encoder.copyBufferToBuffer()`. */
class WGPUCopyBufferToBufferCommand : WGPUCommandFields {
    val source: WGPUHandle
    val sourceOffset: Long
    val destination: WGPUHandle
    val destinationOffset: Long

    /** Omitted means **the rest of the source** (the spec's short overload). Needs the buffer size, so null. */
    val size: Long?
    override val path: String

    constructor(reader: WGPUValueReader) {
        source = reader.requiredHandle("source")
        sourceOffset = reader.int("sourceOffset", 0)
        destination = reader.requiredHandle("destination")
        destinationOffset = reader.int("destinationOffset", 0)
        size = reader.optionalInt("size")
        path = reader.path
    }
}

/** `encoder.clearBuffer()`. */
class WGPUClearBufferCommand : WGPUCommandFields {
    val buffer: WGPUHandle
    val offset: Long

    /** Omitted means **through the end of the buffer**. */
    val size: Long?
    override val path: String

    constructor(reader: WGPUValueReader) {
        buffer = reader.requiredHandle("buffer")
        offset = reader.int("offset", 0)
        size = reader.optionalInt("size")
        path = reader.path
    }
}

/** `encoder.copyTextureToBuffer()`. */
class WGPUCopyTextureToBufferCommand : WGPUCommandFields {
    val source: WGPUTexelCopyTextureInfo
    val destination: WGPUTexelCopyBufferInfo
    val copySize: WGPUExtent3D
    override val path: String

    constructor(reader: WGPUValueReader) {
        source = WGPUTexelCopyTextureInfo(reader.requiredObject("source"))
        destination = WGPUTexelCopyBufferInfo(reader.requiredObject("destination"))
        copySize = reader.requiredExtent("copySize")
        path = reader.path
    }
}

/** `encoder.copyBufferToTexture()`. */
class WGPUCopyBufferToTextureCommand : WGPUCommandFields {
    val source: WGPUTexelCopyBufferInfo
    val destination: WGPUTexelCopyTextureInfo
    val copySize: WGPUExtent3D
    override val path: String

    constructor(reader: WGPUValueReader) {
        source = WGPUTexelCopyBufferInfo(reader.requiredObject("source"))
        destination = WGPUTexelCopyTextureInfo(reader.requiredObject("destination"))
        copySize = reader.requiredExtent("copySize")
        path = reader.path
    }
}

/** `encoder.copyTextureToTexture()`. */
class WGPUCopyTextureToTextureCommand : WGPUCommandFields {
    val source: WGPUTexelCopyTextureInfo
    val destination: WGPUTexelCopyTextureInfo
    val copySize: WGPUExtent3D
    override val path: String

    constructor(reader: WGPUValueReader) {
        source = WGPUTexelCopyTextureInfo(reader.requiredObject("source"))
        destination = WGPUTexelCopyTextureInfo(reader.requiredObject("destination"))
        copySize = reader.requiredExtent("copySize")
        path = reader.path
    }
}

// --- Debug markers ---------------------------------------------------------------------------

/** `pushDebugGroup()`. */
class WGPUPushDebugGroupCommand : WGPUCommandFields {
    val groupLabel: String
    override val path: String

    constructor(reader: WGPUValueReader) {
        groupLabel = reader.requiredString("groupLabel")
        path = reader.path
    }
}

/** `insertDebugMarker()`. */
class WGPUInsertDebugMarkerCommand : WGPUCommandFields {
    val markerLabel: String
    override val path: String

    constructor(reader: WGPUValueReader) {
        markerLabel = reader.requiredString("markerLabel")
        path = reader.path
    }
}
