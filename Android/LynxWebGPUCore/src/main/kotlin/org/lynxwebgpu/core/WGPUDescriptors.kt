package org.lynxwebgpu.core

// The WebGPU spec's dictionaries (descriptors) carried over as Kotlin types.
// Each type is built straight from the command stream's `Map<String, Any?>` via `constructor(reader)`,
// and defaults follow the spec (only fields the spec gives no default are required).
//
// The Kotlin counterpart of iOS's `WGPUDescriptors.swift` — same field names, same defaults, same
// error text, and **the same validation at decode time**: these rules come from the spec, not from a
// backend, so a stream that one platform rejects here must be rejected here on the other too.

// --- Resources -------------------------------------------------------------------------------

class WGPUBufferDescriptor(
    val size: Long,
    val usage: WGPUBufferUsage,
    val mappedAtCreation: Boolean = false,
    val label: String? = null,
    /**
     * Extension beyond the spec: initial data to fill at creation. Collapses the
     * `mappedAtCreation` + `getMappedRange` round trip into one command (the JS shim's
     * `mappedAtCreation` arrives through this field).
     */
    val initialData: ByteArray? = null,
) {
    constructor(reader: WGPUValueReader) : this(reader, reader.optionalData("data"))

    /** The initial data is read first — the size default below depends on it. */
    private constructor(reader: WGPUValueReader, initialData: ByteArray?) : this(
        // With size omitted, infer it from the initial data length.
        size = reader.optionalInt("size") ?: (initialData?.size?.toLong() ?: 0L),
        usage = WGPUBufferUsage(reader.requiredFlags("usage")),
        mappedAtCreation = reader.bool("mappedAtCreation", false),
        label = reader.optionalString("label"),
        initialData = initialData,
    ) {
        if (size <= 0) {
            throw WGPUError.validation("buffer size must be at least 1", reader.path)
        }
        if (initialData != null && initialData.size > size) {
            throw WGPUError.validation(
                "initial data (${initialData.size}B) exceeds the buffer size (${size}B)", reader.path
            )
        }
        // Mapping usage may combine only with copies. A backend may well accept more (Metal covers
        // everything with `.storageModeShared`), but unchecked here a combination like
        // `QUERY_RESOLVE | MAP_READ` is rejected only in a browser.
        validateMapUsage(usage, reader.path)
    }

    private class MapUsageRule(
        val flag: WGPUBufferUsage,
        val name: String,
        val allowed: WGPUBufferUsage,
        val allowedName: String,
    )

    companion object {
        private val mapUsageRules = listOf(
            MapUsageRule(WGPUBufferUsage.MapRead, "MAP_READ", WGPUBufferUsage.CopyDst, "COPY_DST"),
            MapUsageRule(WGPUBufferUsage.MapWrite, "MAP_WRITE", WGPUBufferUsage.CopySrc, "COPY_SRC"),
        )

        /** The spec's mapping-usage exclusivity — `MAP_READ` only with `COPY_DST`, `MAP_WRITE` only with `COPY_SRC`. */
        internal fun validateMapUsage(usage: WGPUBufferUsage, path: String?) {
            for (rule in mapUsageRules) {
                if (!usage.contains(rule.flag)) continue
                val extra = usage.subtracting(rule.flag or rule.allowed)
                if (!extra.isEmpty) {
                    throw WGPUError.validation(
                        "${rule.name} cannot combine with usages other than ${rule.allowedName} " +
                            "— for readback, copyBufferToBuffer into a ${rule.allowedName} buffer and map that",
                        path,
                    )
                }
            }
        }
    }
}

class WGPUTextureDescriptor {
    val size: WGPUExtent3D
    val format: WGPUTextureFormat
    val usage: WGPUTextureUsage
    val dimension: WGPUTextureDimension
    val mipLevelCount: Long
    val sampleCount: Long
    val label: String?

    constructor(reader: WGPUValueReader) {
        size = reader.requiredExtent("size")
        format = reader.requiredEnum<WGPUTextureFormat>("format")
        usage = WGPUTextureUsage(reader.requiredFlags("usage"))
        dimension = reader.enumValue("dimension", WGPUTextureDimension.TwoD)
        mipLevelCount = reader.int("mipLevelCount", 1)
        sampleCount = reader.int("sampleCount", 1)
        label = reader.optionalString("label")
        if (size.width <= 0 || size.height <= 0 || size.depthOrArrayLayers <= 0) {
            throw WGPUError.validation("every component of a texture size must be at least 1", reader.path)
        }
    }
}

class WGPUTextureViewDescriptor {
    val format: WGPUTextureFormat?
    val dimension: WGPUTextureViewDimension?
    val aspect: WGPUTextureAspect
    val baseMipLevel: Long
    val mipLevelCount: Long?
    val baseArrayLayer: Long
    val arrayLayerCount: Long?
    val label: String?

    constructor(reader: WGPUValueReader) {
        format = reader.optionalEnum<WGPUTextureFormat>("format")
        dimension = reader.optionalEnum<WGPUTextureViewDimension>("dimension")
        aspect = reader.enumValue("aspect", WGPUTextureAspect.All)
        baseMipLevel = reader.int("baseMipLevel", 0)
        mipLevelCount = reader.optionalInt("mipLevelCount")
        baseArrayLayer = reader.int("baseArrayLayer", 0)
        arrayLayerCount = reader.optionalInt("arrayLayerCount")
        label = reader.optionalString("label")
    }
}

class WGPUSamplerDescriptor {
    val addressModeU: WGPUAddressMode
    val addressModeV: WGPUAddressMode
    val addressModeW: WGPUAddressMode
    val magFilter: WGPUFilterMode
    val minFilter: WGPUFilterMode
    val mipmapFilter: WGPUFilterMode
    val lodMinClamp: Double
    val lodMaxClamp: Double
    val compare: WGPUCompareFunction?
    val maxAnisotropy: Long
    val label: String?

    constructor(reader: WGPUValueReader) {
        addressModeU = reader.enumValue("addressModeU", WGPUAddressMode.ClampToEdge)
        addressModeV = reader.enumValue("addressModeV", WGPUAddressMode.ClampToEdge)
        addressModeW = reader.enumValue("addressModeW", WGPUAddressMode.ClampToEdge)
        magFilter = reader.enumValue("magFilter", WGPUFilterMode.Nearest)
        minFilter = reader.enumValue("minFilter", WGPUFilterMode.Nearest)
        mipmapFilter = reader.enumValue("mipmapFilter", WGPUFilterMode.Nearest)
        lodMinClamp = reader.double("lodMinClamp", 0.0)
        lodMaxClamp = reader.double("lodMaxClamp", 32.0)
        compare = reader.optionalEnum<WGPUCompareFunction>("compare")
        maxAnisotropy = reader.int("maxAnisotropy", 1)
        label = reader.optionalString("label")
    }
}

class WGPUShaderModuleDescriptor(
    val code: String,
    val language: WGPUShaderLanguage = WGPUShaderLanguage.Wgsl,
    val label: String? = null,
) {
    constructor(reader: WGPUValueReader) : this(
        code = reader.requiredString("code"),
        language = reader.enumValue("language", WGPUShaderLanguage.Wgsl),
        label = reader.optionalString("label"),
    )
}

// --- Bindings --------------------------------------------------------------------------------

data class WGPUBufferBindingLayout(
    val type: WGPUBufferBindingType = WGPUBufferBindingType.Uniform,
    val hasDynamicOffset: Boolean = false,
    val minBindingSize: Long = 0,
)

data class WGPUSamplerBindingLayout(
    val type: WGPUSamplerBindingType = WGPUSamplerBindingType.Filtering,
)

data class WGPUTextureBindingLayout(
    val sampleType: WGPUTextureSampleType = WGPUTextureSampleType.Float,
    val viewDimension: WGPUTextureViewDimension = WGPUTextureViewDimension.TwoD,
    val multisampled: Boolean = false,
)

data class WGPUStorageTextureBindingLayout(
    val access: WGPUStorageTextureAccess = WGPUStorageTextureAccess.WriteOnly,
    val format: WGPUTextureFormat,
    val viewDimension: WGPUTextureViewDimension = WGPUTextureViewDimension.TwoD,
)

/**
 * The resource kind one binding slot takes. Per spec exactly one of `buffer`/`sampler`/`texture`/`storageTexture`.
 *
 * iOS additionally derives a `metalSlotKind` from this (which Metal argument table the binding lands
 * in). That is Metal's index model and has no counterpart here.
 */
sealed class WGPUBindingLayout {
    data class Buffer(val layout: WGPUBufferBindingLayout) : WGPUBindingLayout()
    data class Sampler(val layout: WGPUSamplerBindingLayout) : WGPUBindingLayout()
    data class Texture(val layout: WGPUTextureBindingLayout) : WGPUBindingLayout()
    data class StorageTexture(val layout: WGPUStorageTextureBindingLayout) : WGPUBindingLayout()
}

data class WGPUBindGroupLayoutEntry(
    val binding: Long,
    val visibility: WGPUShaderStage,
    val layout: WGPUBindingLayout,
) {
    constructor(reader: WGPUValueReader) : this(
        binding = reader.requiredInt("binding"),
        visibility = WGPUShaderStage(reader.requiredFlags("visibility")),
        layout = decodeLayout(reader),
    )

    private companion object {
        fun decodeLayout(reader: WGPUValueReader): WGPUBindingLayout {
            reader.optionalObject("buffer")?.let { buffer ->
                return WGPUBindingLayout.Buffer(
                    WGPUBufferBindingLayout(
                        type = buffer.enumValue("type", WGPUBufferBindingType.Uniform),
                        hasDynamicOffset = buffer.bool("hasDynamicOffset", false),
                        minBindingSize = buffer.int("minBindingSize", 0),
                    )
                )
            }
            reader.optionalObject("sampler")?.let { sampler ->
                return WGPUBindingLayout.Sampler(
                    WGPUSamplerBindingLayout(
                        type = sampler.enumValue("type", WGPUSamplerBindingType.Filtering),
                    )
                )
            }
            reader.optionalObject("texture")?.let { texture ->
                return WGPUBindingLayout.Texture(
                    WGPUTextureBindingLayout(
                        sampleType = texture.enumValue("sampleType", WGPUTextureSampleType.Float),
                        viewDimension = texture.enumValue("viewDimension", WGPUTextureViewDimension.TwoD),
                        multisampled = texture.bool("multisampled", false),
                    )
                )
            }
            reader.optionalObject("storageTexture")?.let { storage ->
                return WGPUBindingLayout.StorageTexture(
                    WGPUStorageTextureBindingLayout(
                        access = storage.enumValue("access", WGPUStorageTextureAccess.WriteOnly),
                        format = storage.requiredEnum<WGPUTextureFormat>("format"),
                        viewDimension = storage.enumValue("viewDimension", WGPUTextureViewDimension.TwoD),
                    )
                )
            }
            throw WGPUError.validation(
                "specify exactly one of buffer / sampler / texture / storageTexture", reader.path
            )
        }
    }
}

class WGPUBindGroupLayoutDescriptor(
    val entries: List<WGPUBindGroupLayoutEntry>,
    val label: String? = null,
) {
    constructor(reader: WGPUValueReader) : this(
        entries = reader.requiredObjects("entries").map { WGPUBindGroupLayoutEntry(it) },
        label = reader.optionalString("label"),
    )
}

/** The resource a bind group actually plugs in. */
sealed class WGPUBindingResource {
    class Buffer(val handle: WGPUHandle, val offset: Long, val size: Long?) : WGPUBindingResource()
    class Sampler(val handle: WGPUHandle) : WGPUBindingResource()
    class TextureView(val handle: WGPUHandle) : WGPUBindingResource()
}

class WGPUBindGroupEntry {
    val binding: Long
    val resource: WGPUBindingResource

    constructor(reader: WGPUValueReader) {
        binding = reader.requiredInt("binding")
        resource = decodeResource(reader.requiredObject("resource"))
    }

    private companion object {
        fun decodeResource(resourceReader: WGPUValueReader): WGPUBindingResource {
            resourceReader.optionalHandle("buffer")?.let { buffer ->
                val offset = resourceReader.int("offset", 0)
                val size = resourceReader.optionalInt("size")
                // On iOS a negative value traps the UInt32 conversion when filling the size table for
                // `arrayLength()` — filtering here is what keeps the "bad arguments never kill the
                // process" contract. The rule itself is the spec's, so it holds on every backend.
                if (offset < 0 || (size != null && size <= 0)) {
                    throw WGPUError.validation(
                        "a binding's offset must be >= 0 and its size >= 1", resourceReader.path
                    )
                }
                return WGPUBindingResource.Buffer(handle = buffer, offset = offset, size = size)
            }
            resourceReader.optionalHandle("sampler")?.let { sampler ->
                return WGPUBindingResource.Sampler(sampler)
            }
            resourceReader.optionalHandle("textureView")?.let { view ->
                return WGPUBindingResource.TextureView(view)
            }
            throw WGPUError.validation(
                "a handle for one of buffer / sampler / textureView is required", resourceReader.path
            )
        }
    }
}

class WGPUBindGroupDescriptor {
    val layout: WGPUHandle
    val entries: List<WGPUBindGroupEntry>
    val label: String?

    constructor(reader: WGPUValueReader) {
        layout = reader.requiredHandle("layout")
        entries = reader.requiredObjects("entries").map { WGPUBindGroupEntry(it) }
        label = reader.optionalString("label")
    }
}

/** The layout a pipeline uses. `"auto"` derives it from shader reflection. */
sealed class WGPUPipelineLayoutRef {
    data object Auto : WGPUPipelineLayoutRef()
    class Explicit(val handle: WGPUHandle) : WGPUPipelineLayoutRef()

    companion object {
        /** iOS spells this `WGPUPipelineLayoutRef(from:key:)`; a sealed class cannot be constructed directly. */
        fun decode(reader: WGPUValueReader, key: String = "layout"): WGPUPipelineLayoutRef {
            reader.optionalHandle(key)?.let { handle -> return Explicit(handle) }
            val string = reader.optionalString(key)
            if (string != null && string != "auto") {
                throw WGPUError.validation("layout must be \"auto\" or a GPUPipelineLayout handle", reader.path)
            }
            return Auto
        }
    }
}

class WGPUPipelineLayoutDescriptor {
    val bindGroupLayouts: List<WGPUHandle>
    val label: String?

    constructor(reader: WGPUValueReader) {
        bindGroupLayouts = reader.handles("bindGroupLayouts")
        label = reader.optionalString("label")
    }
}

// --- Pipelines -------------------------------------------------------------------------------

data class WGPUVertexAttribute(
    val format: WGPUVertexFormat,
    val offset: Long,
    val shaderLocation: Long,
) {
    constructor(reader: WGPUValueReader) : this(
        format = reader.requiredEnum<WGPUVertexFormat>("format"),
        offset = reader.int("offset", 0),
        shaderLocation = reader.requiredInt("shaderLocation"),
    )
}

data class WGPUVertexBufferLayout(
    val arrayStride: Long,
    val stepMode: WGPUVertexStepMode,
    val attributes: List<WGPUVertexAttribute>,
) {
    constructor(reader: WGPUValueReader) : this(
        arrayStride = reader.requiredInt("arrayStride"),
        stepMode = reader.enumValue("stepMode", WGPUVertexStepMode.Vertex),
        attributes = reader.requiredObjects("attributes").map { WGPUVertexAttribute(it) },
    )
}

class WGPUVertexState {
    val module: WGPUHandle

    /** May be omitted — then **the stage's only entry point** is used (the spec's "get the entry point"). */
    val entryPoint: String?
    val buffers: List<WGPUVertexBufferLayout>

    /** Pipeline constant (`override`) values. */
    val constants: Map<String, Double>

    constructor(reader: WGPUValueReader) {
        module = reader.requiredHandle("module")
        entryPoint = reader.optionalString("entryPoint")
        buffers = reader.objects("buffers").map { WGPUVertexBufferLayout(it) }
        constants = reader.numberMap("constants")
    }
}

data class WGPUBlendComponent(
    val operation: WGPUBlendOperation,
    val srcFactor: WGPUBlendFactor,
    val dstFactor: WGPUBlendFactor,
) {
    /** A null reader — the component was omitted — gives the spec default (add / one / zero). */
    constructor(reader: WGPUValueReader?) : this(
        operation = reader?.enumValue("operation", WGPUBlendOperation.Add) ?: WGPUBlendOperation.Add,
        srcFactor = reader?.enumValue("srcFactor", WGPUBlendFactor.One) ?: WGPUBlendFactor.One,
        dstFactor = reader?.enumValue("dstFactor", WGPUBlendFactor.Zero) ?: WGPUBlendFactor.Zero,
    )
}

data class WGPUBlendState(
    val color: WGPUBlendComponent,
    val alpha: WGPUBlendComponent,
) {
    constructor(reader: WGPUValueReader) : this(
        color = WGPUBlendComponent(reader.optionalObject("color")),
        alpha = WGPUBlendComponent(reader.optionalObject("alpha")),
    )
}

class WGPUColorTargetState {
    val format: WGPUTextureFormat
    val blend: WGPUBlendState?
    val writeMask: WGPUColorWriteMask

    constructor(reader: WGPUValueReader) {
        format = reader.requiredEnum<WGPUTextureFormat>("format")
        blend = reader.optionalObject("blend")?.let { WGPUBlendState(it) }
        writeMask = WGPUColorWriteMask(reader.flags("writeMask", WGPUColorWriteMask.All.rawValue))
    }
}

class WGPUFragmentState {
    val module: WGPUHandle

    /** May be omitted — same rule as `WGPUVertexState.entryPoint`. */
    val entryPoint: String?
    val targets: List<WGPUColorTargetState>

    /** Pipeline constant (`override`) values. */
    val constants: Map<String, Double>

    constructor(reader: WGPUValueReader) {
        module = reader.requiredHandle("module")
        entryPoint = reader.optionalString("entryPoint")
        targets = reader.requiredObjects("targets").map { WGPUColorTargetState(it) }
        constants = reader.numberMap("constants")
    }
}

class WGPUPrimitiveState {
    val topology: WGPUPrimitiveTopology
    val stripIndexFormat: WGPUIndexFormat?
    val frontFace: WGPUFrontFace
    val cullMode: WGPUCullMode

    constructor(reader: WGPUValueReader?) {
        if (reader == null) {
            topology = WGPUPrimitiveTopology.TriangleList
            stripIndexFormat = null
            frontFace = WGPUFrontFace.Ccw
            cullMode = WGPUCullMode.None
        } else {
            topology = reader.enumValue("topology", WGPUPrimitiveTopology.TriangleList)
            stripIndexFormat = reader.optionalEnum<WGPUIndexFormat>("stripIndexFormat")
            frontFace = reader.enumValue("frontFace", WGPUFrontFace.Ccw)
            cullMode = reader.enumValue("cullMode", WGPUCullMode.None)
        }
    }
}

/**
 * Per-face stencil behaviour (`GPUStencilFaceState`).
 *
 * The spec default is "do nothing" — compare `always` (always passes) and all three ops `keep`.
 * So omitting `stencilFront`/`stencilBack` leaves stencil with no effect on the result.
 */
data class WGPUStencilFaceState(
    val compare: WGPUCompareFunction = WGPUCompareFunction.Always,
    val failOp: WGPUStencilOperation = WGPUStencilOperation.Keep,
    val depthFailOp: WGPUStencilOperation = WGPUStencilOperation.Keep,
    val passOp: WGPUStencilOperation = WGPUStencilOperation.Keep,
) {
    /** A null reader — the face was omitted — gives the spec default. */
    constructor(reader: WGPUValueReader?) : this(
        compare = reader?.enumValue("compare", WGPUCompareFunction.Always) ?: WGPUCompareFunction.Always,
        failOp = reader?.enumValue("failOp", WGPUStencilOperation.Keep) ?: WGPUStencilOperation.Keep,
        depthFailOp = reader?.enumValue("depthFailOp", WGPUStencilOperation.Keep) ?: WGPUStencilOperation.Keep,
        passOp = reader?.enumValue("passOp", WGPUStencilOperation.Keep) ?: WGPUStencilOperation.Keep,
    )

    /**
     * Whether this state never **writes** stencil — the condition a `stencilReadOnly` pass allows.
     * (Comparing is reading, so `compare` is not consulted.)
     */
    val isWriteFree: Boolean
        get() = failOp == WGPUStencilOperation.Keep && depthFailOp == WGPUStencilOperation.Keep &&
            passOp == WGPUStencilOperation.Keep

    /** Whether it neither touches nor reads stencil — at the default there is no state to build. */
    val isNoOp: Boolean get() = this == WGPUStencilFaceState()
}

class WGPUDepthStencilState {
    val format: WGPUTextureFormat
    val depthWriteEnabled: Boolean
    val depthCompare: WGPUCompareFunction
    val depthBias: Long
    val depthBiasSlopeScale: Double
    val depthBiasClamp: Double
    val stencilFront: WGPUStencilFaceState
    val stencilBack: WGPUStencilFaceState

    /** A `u32` mask — all bits set by default. */
    val stencilReadMask: Long

    /** A `u32` mask — all bits set by default. */
    val stencilWriteMask: Long

    constructor(reader: WGPUValueReader) {
        format = reader.requiredEnum<WGPUTextureFormat>("format")
        depthWriteEnabled = reader.bool("depthWriteEnabled", false)
        depthCompare = reader.enumValue("depthCompare", WGPUCompareFunction.Always)
        depthBias = reader.int("depthBias", 0)
        depthBiasSlopeScale = reader.double("depthBiasSlopeScale", 0.0)
        depthBiasClamp = reader.double("depthBiasClamp", 0.0)
        stencilFront = WGPUStencilFaceState(reader.optionalObject("stencilFront"))
        stencilBack = WGPUStencilFaceState(reader.optionalObject("stencilBack"))
        stencilReadMask = reader.int("stencilReadMask", 0xFFFF_FFFFL)
        stencilWriteMask = reader.int("stencilWriteMask", 0xFFFF_FFFFL)
        if (!format.isDepthOrStencil) {
            throw WGPUError.validation("depthStencil.format must be a depth/stencil format", reader.path)
        }
        // Give stencil state on a format with no stencil aspect and a backend may ignore it silently
        // (Metal does) — a pipeline with a stencil test but no stencil attachment is created without
        // error, leaving you to debug "why isn't stencil masking working" with no clue at all.
        if (usesStencil && !format.hasStencil) {
            throw WGPUError.validation(
                "to give stencilFront/stencilBack beyond their defaults, format must have a stencil aspect " +
                    "(got: ${format.rawValue})",
                reader.path,
            )
        }
    }

    /** Whether stencil testing is actually used — any non-default face means we build stencil state. */
    val usesStencil: Boolean get() = !stencilFront.isNoOp || !stencilBack.isNoOp
}

class WGPUMultisampleState {
    val count: Long

    /** A `u32` sample mask — all bits set by default. */
    val mask: Long
    val alphaToCoverageEnabled: Boolean

    constructor(reader: WGPUValueReader?) {
        count = reader?.int("count", 1) ?: 1
        mask = reader?.int("mask", 0xFFFF_FFFFL) ?: 0xFFFF_FFFFL
        alphaToCoverageEnabled = reader?.bool("alphaToCoverageEnabled", false) ?: false
    }
}

class WGPURenderPipelineDescriptor {
    val layout: WGPUPipelineLayoutRef
    val vertex: WGPUVertexState
    val primitive: WGPUPrimitiveState
    val depthStencil: WGPUDepthStencilState?
    val multisample: WGPUMultisampleState
    val fragment: WGPUFragmentState?
    val label: String?

    constructor(reader: WGPUValueReader) {
        layout = WGPUPipelineLayoutRef.decode(reader)
        vertex = WGPUVertexState(reader.requiredObject("vertex"))
        primitive = WGPUPrimitiveState(reader.optionalObject("primitive"))
        depthStencil = reader.optionalObject("depthStencil")?.let { WGPUDepthStencilState(it) }
        multisample = WGPUMultisampleState(reader.optionalObject("multisample"))
        fragment = reader.optionalObject("fragment")?.let { WGPUFragmentState(it) }
        label = reader.optionalString("label")
    }
}

class WGPUComputePipelineDescriptor {
    val layout: WGPUPipelineLayoutRef
    val module: WGPUHandle

    /** May be omitted — same rule as `WGPUVertexState.entryPoint`. */
    val entryPoint: String?

    /** Pipeline constant (`override`) values. */
    val constants: Map<String, Double>
    val label: String?

    constructor(reader: WGPUValueReader) {
        layout = WGPUPipelineLayoutRef.decode(reader)
        val compute = reader.requiredObject("compute")
        module = compute.requiredHandle("module")
        entryPoint = compute.optionalString("entryPoint")
        constants = compute.numberMap("constants")
        label = reader.optionalString("label")
    }
}

// --- Render pass -----------------------------------------------------------------------------

class WGPURenderPassColorAttachment {
    val view: WGPUHandle
    val resolveTarget: WGPUHandle?
    val clearValue: WGPUColor
    val loadOp: WGPULoadOp
    val storeOp: WGPUStoreOp

    constructor(reader: WGPUValueReader) {
        view = reader.requiredHandle("view")
        resolveTarget = reader.optionalHandle("resolveTarget")
        clearValue = reader.color("clearValue", WGPUColor.transparent)
        loadOp = reader.enumValue("loadOp", WGPULoadOp.Clear)
        storeOp = reader.enumValue("storeOp", WGPUStoreOp.Store)
    }
}

class WGPURenderPassDepthStencilAttachment {
    val view: WGPUHandle
    val depthClearValue: Double
    val depthLoadOp: WGPULoadOp?
    val depthStoreOp: WGPUStoreOp?
    val depthReadOnly: Boolean
    val stencilClearValue: Long
    val stencilLoadOp: WGPULoadOp?
    val stencilStoreOp: WGPUStoreOp?
    val stencilReadOnly: Boolean

    constructor(reader: WGPUValueReader) {
        view = reader.requiredHandle("view")
        depthClearValue = reader.double("depthClearValue", 1.0)
        depthLoadOp = reader.optionalEnum<WGPULoadOp>("depthLoadOp")
        depthStoreOp = reader.optionalEnum<WGPUStoreOp>("depthStoreOp")
        depthReadOnly = reader.bool("depthReadOnly", false)
        stencilClearValue = reader.int("stencilClearValue", 0)
        stencilLoadOp = reader.optionalEnum<WGPULoadOp>("stencilLoadOp")
        stencilStoreOp = reader.optionalEnum<WGPUStoreOp>("stencilStoreOp")
        stencilReadOnly = reader.bool("stencilReadOnly", false)
        // The spec forbids giving readOnly together with load/store ops — they contradict each other
        // (declaring "I will not write" while specifying how to store).
        if (depthReadOnly && (depthLoadOp != null || depthStoreOp != null)) {
            throw WGPUError.validation(
                "depthReadOnly cannot be combined with depthLoadOp/depthStoreOp", reader.path
            )
        }
        if (stencilReadOnly && (stencilLoadOp != null || stencilStoreOp != null)) {
            throw WGPUError.validation(
                "stencilReadOnly cannot be combined with stencilLoadOp/stencilStoreOp", reader.path
            )
        }
    }
}

/**
 * Where timestamps are taken at pass boundaries (`GPURenderPassTimestampWrites`).
 *
 * Either index may be omitted — sampling only the start or only the end is valid per spec.
 */
class WGPUPassTimestampWrites {
    val querySet: WGPUHandle
    val beginningOfPassWriteIndex: Long?
    val endOfPassWriteIndex: Long?

    constructor(reader: WGPUValueReader) {
        querySet = reader.requiredHandle("querySet")
        beginningOfPassWriteIndex = reader.optionalInt("beginningOfPassWriteIndex")
        endOfPassWriteIndex = reader.optionalInt("endOfPassWriteIndex")
    }
}

class WGPURenderPassDescriptor {
    val colorAttachments: List<WGPURenderPassColorAttachment>
    val depthStencilAttachment: WGPURenderPassDepthStencilAttachment?
    val occlusionQuerySet: WGPUHandle?
    val timestampWrites: WGPUPassTimestampWrites?
    val label: String?

    constructor(reader: WGPUValueReader) {
        colorAttachments = reader.requiredObjects("colorAttachments")
            .map { WGPURenderPassColorAttachment(it) }
        depthStencilAttachment = reader.optionalObject("depthStencilAttachment")
            ?.let { WGPURenderPassDepthStencilAttachment(it) }
        occlusionQuerySet = reader.optionalHandle("occlusionQuerySet")
        timestampWrites = reader.optionalObject("timestampWrites")?.let { WGPUPassTimestampWrites(it) }
        label = reader.optionalString("label")
    }
}

class WGPUComputePassDescriptor {
    val timestampWrites: WGPUPassTimestampWrites?
    val label: String?

    constructor(reader: WGPUValueReader?) {
        timestampWrites = reader?.optionalObject("timestampWrites")?.let { WGPUPassTimestampWrites(it) }
        label = reader?.optionalString("label")
    }
}

// --- Queries ---------------------------------------------------------------------------------

class WGPUQuerySetDescriptor {
    val type: WGPUQueryType
    val count: Long
    val label: String?

    constructor(reader: WGPUValueReader) {
        type = reader.requiredEnum<WGPUQueryType>("type")
        count = reader.requiredInt("count")
        label = reader.optionalString("label")
        // The cap comes from the spec. A backend may accept far larger query sets (Metal does), but
        // unchecked here code ships that breaks only in a browser (same standard as
        // `INDIRECT`/`QUERY_RESOLVE` usage).
        if (count <= 0 || count > maxCount) {
            throw WGPUError.validation(
                "query count must be between 1 and $maxCount (got $count)",
                reader.fieldPath("count"),
            )
        }
    }

    companion object {
        /** The spec's cap on query set size (`GPUQuerySetDescriptor.count` <= 4096). */
        const val maxCount: Long = 4096
    }
}

// --- Render bundles --------------------------------------------------------------------------

/**
 * Descriptor for `GPURenderBundleEncoder`.
 *
 * A bundle declares up front **what shape of pass it will run in**. A mismatch with the actual pass
 * is a spec error — and since this implementation replays a bundle as a command list, the GPU API
 * underneath will not catch it, so `executeBundles` checks directly.
 */
class WGPURenderBundleDescriptor {
    /** Format per color attachment. `null` means "that slot is empty". */
    val colorFormats: List<WGPUTextureFormat?>
    val depthStencilFormat: WGPUTextureFormat?
    val sampleCount: Long

    /**
     * Whether this bundle declared it will **not write** depth/stencil.
     * Running in a read-only pass requires the bundle to be read-only too (spec requirement).
     */
    val depthReadOnly: Boolean
    val stencilReadOnly: Boolean
    val label: String?

    constructor(reader: WGPUValueReader) {
        colorFormats = reader.strings("colorFormats").map { raw ->
            if (raw == null) {
                null
            } else {
                WGPUTextureFormat.fromRawValue(raw) ?: throw WGPUError.validation(
                    "unknown color format \"$raw\"", reader.fieldPath("colorFormats")
                )
            }
        }
        depthStencilFormat = reader.optionalEnum<WGPUTextureFormat>("depthStencilFormat")
        sampleCount = reader.int("sampleCount", 1)
        depthReadOnly = reader.bool("depthReadOnly", false)
        stencilReadOnly = reader.bool("stencilReadOnly", false)
        label = reader.optionalString("label")
        // The spec requires at least one attachment. Without one the bundle eventually fails when it
        // is replayed into a pass too, but the error lands frames later somewhere unrelated.
        if (colorFormats.none { it != null } && depthStencilFormat == null) {
            throw WGPUError.validation(
                "a bundle needs at least one attachment " +
                    "(one non-null entry in colorFormats, or depthStencilFormat)",
                reader.path,
            )
        }
    }
}

/** `<webgpu-canvas>` surface configuration (`GPUCanvasContext.configure`). */
class WGPUCanvasConfiguration {
    val canvasId: String
    val format: WGPUTextureFormat
    val usage: WGPUTextureUsage
    val alphaMode: WGPUCanvasAlphaMode
    val colorSpace: WGPUPredefinedColorSpace
    val toneMappingMode: WGPUCanvasToneMappingMode

    constructor(reader: WGPUValueReader) {
        canvasId = reader.requiredString("canvas")
        format = reader.enumValue("format", WGPUTextureFormat.Bgra8unorm)
        usage = WGPUTextureUsage(reader.flags("usage", WGPUTextureUsage.RenderAttachment.rawValue))
        alphaMode = reader.enumValue("alphaMode", WGPUCanvasAlphaMode.Opaque)
        colorSpace = reader.enumValue("colorSpace", WGPUPredefinedColorSpace.Srgb)
        // In the spec toneMapping is a nested object of the form `{mode: …}`.
        val toneMapping = reader.optionalObject("toneMapping")
        toneMappingMode = toneMapping?.enumValue("mode", WGPUCanvasToneMappingMode.Standard)
            ?: WGPUCanvasToneMappingMode.Standard
    }
}
