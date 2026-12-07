package org.lynxwebgpu.core

// WebGPU spec enums arrive from JS as **strings** ("rgba8unorm", "triangle-list", …).
// Raw values keep the spec spelling exactly — renaming one here breaks JS code.
// Converting to the GPU API's own types is the backend's job; Core stays free of any GPU API.
//
// The Kotlin counterpart of iOS's `WGPUEnums.swift`. Constant names are the Swift case names with the
// first letter capitalized, **in the same order** — `requiredEnum` lists the allowed values in
// declaration order, so the order is part of the error text both platforms return.
//
// Sizes and counts are `Long` even where they are small constants: they are only ever combined with
// integers that came off the wire, and those are `Long` (see `WGPUValueReader`).

enum class WGPUTextureFormat(override val rawValue: String) : WGPUWireEnum {
    // 8-bit
    R8unorm("r8unorm"), R8snorm("r8snorm"), R8uint("r8uint"), R8sint("r8sint"),

    // 16-bit
    R16uint("r16uint"), R16sint("r16sint"), R16float("r16float"),
    Rg8unorm("rg8unorm"), Rg8snorm("rg8snorm"), Rg8uint("rg8uint"), Rg8sint("rg8sint"),

    // 32-bit
    R32uint("r32uint"), R32sint("r32sint"), R32float("r32float"),
    Rg16uint("rg16uint"), Rg16sint("rg16sint"), Rg16float("rg16float"),
    Rgba8unorm("rgba8unorm"),
    Rgba8unormSRGB("rgba8unorm-srgb"),
    Rgba8snorm("rgba8snorm"), Rgba8uint("rgba8uint"), Rgba8sint("rgba8sint"),
    Bgra8unorm("bgra8unorm"),
    Bgra8unormSRGB("bgra8unorm-srgb"),
    Rgb10a2unorm("rgb10a2unorm"),
    Rgb10a2uint("rgb10a2uint"),
    Rg11b10ufloat("rg11b10ufloat"),

    /**
     * Shared-exponent HDR — 9 mantissa bits per channel plus a 5-bit shared exponent. Cannot be a
     * render target; used as a **read-only HDR source** (same dynamic range at half the size of `rgba16float`).
     */
    Rgb9e5ufloat("rgb9e5ufloat"),

    // 64-bit
    Rg32uint("rg32uint"), Rg32sint("rg32sint"), Rg32float("rg32float"),
    Rgba16uint("rgba16uint"), Rgba16sint("rgba16sint"), Rgba16float("rgba16float"),

    // 128-bit
    Rgba32uint("rgba32uint"), Rgba32sint("rgba32sint"), Rgba32float("rgba32float"),

    // depth / stencil
    Stencil8("stencil8"),
    Depth16unorm("depth16unorm"),
    Depth24plus("depth24plus"),
    Depth24plusStencil8("depth24plus-stencil8"),
    Depth32float("depth32float"),
    Depth32floatStencil8("depth32float-stencil8"),

    // --- Block compression (BC / ETC2 / ASTC) --------------------------------
    //
    // Stored in **blocks**, not pixels. Compute sizes with `blockWidth`/`blockHeight`/
    // `bytesPerBlock` — `bytesPerPixel` is meaningless for these formats.
    //
    // All three are **optional features** in the spec (`texture-compression-bc` / `-etc2` / `-astc`).
    // Check device support through `adapter.features`.

    // BC (desktop) — 4x4 blocks
    Bc1RGBAUnorm("bc1-rgba-unorm"),
    Bc1RGBAUnormSRGB("bc1-rgba-unorm-srgb"),
    Bc2RGBAUnorm("bc2-rgba-unorm"),
    Bc2RGBAUnormSRGB("bc2-rgba-unorm-srgb"),
    Bc3RGBAUnorm("bc3-rgba-unorm"),
    Bc3RGBAUnormSRGB("bc3-rgba-unorm-srgb"),
    Bc4RUnorm("bc4-r-unorm"),
    Bc4RSnorm("bc4-r-snorm"),
    Bc5RGUnorm("bc5-rg-unorm"),
    Bc5RGSnorm("bc5-rg-snorm"),
    Bc6hRGBUfloat("bc6h-rgb-ufloat"),
    Bc6hRGBFloat("bc6h-rgb-float"),
    Bc7RGBAUnorm("bc7-rgba-unorm"),
    Bc7RGBAUnormSRGB("bc7-rgba-unorm-srgb"),

    // ETC2 / EAC — 4x4 blocks
    Etc2RGB8Unorm("etc2-rgb8unorm"),
    Etc2RGB8UnormSRGB("etc2-rgb8unorm-srgb"),
    Etc2RGB8A1Unorm("etc2-rgb8a1unorm"),
    Etc2RGB8A1UnormSRGB("etc2-rgb8a1unorm-srgb"),
    Etc2RGBA8Unorm("etc2-rgba8unorm"),
    Etc2RGBA8UnormSRGB("etc2-rgba8unorm-srgb"),
    EacR11Unorm("eac-r11unorm"),
    EacR11Snorm("eac-r11snorm"),
    EacRG11Unorm("eac-rg11unorm"),
    EacRG11Snorm("eac-rg11snorm"),

    // ASTC — the block size is part of the format name (4x4 through 12x12), all 16 bytes/block
    Astc4x4Unorm("astc-4x4-unorm"),
    Astc4x4UnormSRGB("astc-4x4-unorm-srgb"),
    Astc5x4Unorm("astc-5x4-unorm"),
    Astc5x4UnormSRGB("astc-5x4-unorm-srgb"),
    Astc5x5Unorm("astc-5x5-unorm"),
    Astc5x5UnormSRGB("astc-5x5-unorm-srgb"),
    Astc6x5Unorm("astc-6x5-unorm"),
    Astc6x5UnormSRGB("astc-6x5-unorm-srgb"),
    Astc6x6Unorm("astc-6x6-unorm"),
    Astc6x6UnormSRGB("astc-6x6-unorm-srgb"),
    Astc8x5Unorm("astc-8x5-unorm"),
    Astc8x5UnormSRGB("astc-8x5-unorm-srgb"),
    Astc8x6Unorm("astc-8x6-unorm"),
    Astc8x6UnormSRGB("astc-8x6-unorm-srgb"),
    Astc8x8Unorm("astc-8x8-unorm"),
    Astc8x8UnormSRGB("astc-8x8-unorm-srgb"),
    Astc10x5Unorm("astc-10x5-unorm"),
    Astc10x5UnormSRGB("astc-10x5-unorm-srgb"),
    Astc10x6Unorm("astc-10x6-unorm"),
    Astc10x6UnormSRGB("astc-10x6-unorm-srgb"),
    Astc10x8Unorm("astc-10x8-unorm"),
    Astc10x8UnormSRGB("astc-10x8-unorm-srgb"),
    Astc10x10Unorm("astc-10x10-unorm"),
    Astc10x10UnormSRGB("astc-10x10-unorm-srgb"),
    Astc12x10Unorm("astc-12x10-unorm"),
    Astc12x10UnormSRGB("astc-12x10-unorm-srgb"),
    Astc12x12Unorm("astc-12x12-unorm"),
    Astc12x12UnormSRGB("astc-12x12-unorm-srgb");

    /** Whether the format can only be a depth/stencil attachment. */
    val isDepthOrStencil: Boolean
        get() = when (this) {
            Stencil8, Depth16unorm, Depth24plus, Depth24plusStencil8, Depth32float, Depth32floatStencil8 -> true
            else -> false
        }

    val hasDepth: Boolean
        get() = when (this) {
            Depth16unorm, Depth24plus, Depth24plusStencil8, Depth32float, Depth32floatStencil8 -> true
            else -> false
        }

    val hasStencil: Boolean
        get() = when (this) {
            Stencil8, Depth24plusStencil8, Depth32floatStencil8 -> true
            else -> false
        }

    /** Whether this is a block-compressed format — stored in **blocks**, not pixels. */
    val isCompressed: Boolean get() = blockWidth > 1 || blockHeight > 1

    /**
     * The area one texel block covers. Uncompressed formats are (1, 1).
     *
     * ASTC carries its block size in the name (`astc-8x6-unorm` → 8×6); BC and ETC2 are all 4×4.
     */
    val blockSize: WGPUBlockSize
        get() {
            if (!rawValue.startsWith("astc-")) {
                return when (this) {
                    Bc1RGBAUnorm, Bc1RGBAUnormSRGB, Bc2RGBAUnorm, Bc2RGBAUnormSRGB,
                    Bc3RGBAUnorm, Bc3RGBAUnormSRGB, Bc4RUnorm, Bc4RSnorm,
                    Bc5RGUnorm, Bc5RGSnorm, Bc6hRGBUfloat, Bc6hRGBFloat,
                    Bc7RGBAUnorm, Bc7RGBAUnormSRGB,
                    Etc2RGB8Unorm, Etc2RGB8UnormSRGB, Etc2RGB8A1Unorm, Etc2RGB8A1UnormSRGB,
                    Etc2RGBA8Unorm, Etc2RGBA8UnormSRGB,
                    EacR11Unorm, EacR11Snorm, EacRG11Unorm, EacRG11Snorm -> WGPUBlockSize(4, 4)
                    else -> WGPUBlockSize(1, 1)
                }
            }
            // "astc-<W>x<H>-unorm[-srgb]" — the name is the block size.
            val dimensions = rawValue.removePrefix("astc-").substringBefore('-').split('x')
            val width = dimensions.getOrNull(0)?.toLongOrNull()
            val height = dimensions.getOrNull(1)?.toLongOrNull()
            if (dimensions.size != 2 || width == null || height == null) return WGPUBlockSize(1, 1)
            return WGPUBlockSize(width, height)
        }

    val blockWidth: Long get() = blockSize.width
    val blockHeight: Long get() = blockSize.height

    /**
     * Bytes in one block. **For uncompressed formats this equals the bytes in one pixel.**
     *
     * Every size calculation uses this value — `bytesPerPixel` on a compressed format is silently wrong.
     */
    val bytesPerBlock: Long
        get() = when (this) {
            R8unorm, R8snorm, R8uint, R8sint, Stencil8 -> 1
            R16uint, R16sint, R16float, Rg8unorm, Rg8snorm, Rg8uint, Rg8sint, Depth16unorm -> 2
            R32uint, R32sint, R32float, Rg16uint, Rg16sint, Rg16float,
            Rgba8unorm, Rgba8unormSRGB, Rgba8snorm, Rgba8uint, Rgba8sint,
            Bgra8unorm, Bgra8unormSRGB, Rgb10a2unorm, Rgb10a2uint, Rg11b10ufloat,
            Rgb9e5ufloat, Depth24plus, Depth32float -> 4
            Rg32uint, Rg32sint, Rg32float, Rgba16uint, Rgba16sint, Rgba16float,
            Depth24plusStencil8, Depth32floatStencil8 -> 8
            Rgba32uint, Rgba32sint, Rgba32float -> 16
            // BC1/BC4 and the ETC2 RGB8 family are 8 bytes per block; every other compressed format is 16.
            Bc1RGBAUnorm, Bc1RGBAUnormSRGB, Bc4RUnorm, Bc4RSnorm,
            Etc2RGB8Unorm, Etc2RGB8UnormSRGB, Etc2RGB8A1Unorm, Etc2RGB8A1UnormSRGB,
            EacR11Unorm, EacR11Snorm -> 8
            // BC2, BC3, BC5, BC6H, BC7, ETC2 RGBA8, EAC RG11 and every ASTC variant.
            else -> 16
        }

    /** Bytes in one pixel. **Meaningful only for uncompressed formats** (use `bytesPerBlock` otherwise). */
    val bytesPerPixel: Long get() = bytesPerBlock

    /** Bytes in one row holding `width` pixels (rounded up to whole blocks). */
    fun bytesPerRow(width: Long): Long = (width + blockWidth - 1) / blockWidth * bytesPerBlock

    /** Number of **block rows** covering `height` pixels. */
    fun blockRows(height: Long): Long = (height + blockHeight - 1) / blockHeight

    companion object {
        private val byRawValue: Map<String, WGPUTextureFormat> = entries.associateBy { it.rawValue }

        /** The format with this wire spelling, or null — iOS's `WGPUTextureFormat(rawValue:)`. */
        fun fromRawValue(rawValue: String): WGPUTextureFormat? = byRawValue[rawValue]
    }
}

/** The area one texel block covers — iOS returns it as a `(width, height)` tuple. */
data class WGPUBlockSize(val width: Long, val height: Long)

enum class WGPUTextureDimension(override val rawValue: String) : WGPUWireEnum {
    OneD("1d"),
    TwoD("2d"),
    ThreeD("3d"),
}

enum class WGPUTextureViewDimension(override val rawValue: String) : WGPUWireEnum {
    OneD("1d"),
    TwoD("2d"),
    TwoDArray("2d-array"),
    Cube("cube"),
    CubeArray("cube-array"),
    ThreeD("3d"),
}

enum class WGPUTextureAspect(override val rawValue: String) : WGPUWireEnum {
    All("all"),
    StencilOnly("stencil-only"),
    DepthOnly("depth-only"),
}

enum class WGPUAddressMode(override val rawValue: String) : WGPUWireEnum {
    ClampToEdge("clamp-to-edge"),
    RepeatMode("repeat"),
    MirrorRepeat("mirror-repeat"),
}

enum class WGPUFilterMode(override val rawValue: String) : WGPUWireEnum {
    Nearest("nearest"), Linear("linear"),
}

enum class WGPUCompareFunction(override val rawValue: String) : WGPUWireEnum {
    Never("never"),
    Less("less"),
    Equal("equal"),
    LessEqual("less-equal"),
    Greater("greater"),
    NotEqual("not-equal"),
    GreaterEqual("greater-equal"),
    Always("always"),
}

/**
 * How to change the stencil value based on the stencil and depth test results.
 *
 * `-clamp` stops at 0/255 while `-wrap` wraps around to the other end — when counting overlaps,
 * as with shadow volumes, that difference decides the result.
 */
enum class WGPUStencilOperation(override val rawValue: String) : WGPUWireEnum {
    Keep("keep"),
    Zero("zero"),
    Replace("replace"),
    Invert("invert"),
    IncrementClamp("increment-clamp"),
    DecrementClamp("decrement-clamp"),
    IncrementWrap("increment-wrap"),
    DecrementWrap("decrement-wrap"),
}

enum class WGPUPrimitiveTopology(override val rawValue: String) : WGPUWireEnum {
    PointList("point-list"),
    LineList("line-list"),
    LineStrip("line-strip"),
    TriangleList("triangle-list"),
    TriangleStrip("triangle-strip"),
}

enum class WGPUFrontFace(override val rawValue: String) : WGPUWireEnum {
    Ccw("ccw"), Cw("cw"),
}

enum class WGPUCullMode(override val rawValue: String) : WGPUWireEnum {
    None("none"), Front("front"), Back("back"),
}

enum class WGPUIndexFormat(override val rawValue: String) : WGPUWireEnum {
    Uint16("uint16"), Uint32("uint32"),
}

enum class WGPUVertexStepMode(override val rawValue: String) : WGPUWireEnum {
    Vertex("vertex"), Instance("instance"),
}

enum class WGPUVertexFormat(override val rawValue: String) : WGPUWireEnum {
    Uint8x2("uint8x2"), Uint8x4("uint8x4"),
    Sint8x2("sint8x2"), Sint8x4("sint8x4"),
    Unorm8x2("unorm8x2"), Unorm8x4("unorm8x4"),
    Snorm8x2("snorm8x2"), Snorm8x4("snorm8x4"),
    Uint16x2("uint16x2"), Uint16x4("uint16x4"),
    Sint16x2("sint16x2"), Sint16x4("sint16x4"),
    Unorm16x2("unorm16x2"), Unorm16x4("unorm16x4"),
    Snorm16x2("snorm16x2"), Snorm16x4("snorm16x4"),
    Float16x2("float16x2"), Float16x4("float16x4"),
    Float32("float32"), Float32x2("float32x2"), Float32x3("float32x3"), Float32x4("float32x4"),
    Uint32("uint32"), Uint32x2("uint32x2"), Uint32x3("uint32x3"), Uint32x4("uint32x4"),
    Sint32("sint32"), Sint32x2("sint32x2"), Sint32x3("sint32x3"), Sint32x4("sint32x4");

    val byteSize: Long
        get() = when (this) {
            Uint8x2, Sint8x2, Unorm8x2, Snorm8x2 -> 2
            Uint8x4, Sint8x4, Unorm8x4, Snorm8x4,
            Uint16x2, Sint16x2, Unorm16x2, Snorm16x2, Float16x2,
            Float32, Uint32, Sint32 -> 4
            Uint16x4, Sint16x4, Unorm16x4, Snorm16x4, Float16x4,
            Float32x2, Uint32x2, Sint32x2 -> 8
            Float32x3, Uint32x3, Sint32x3 -> 12
            Float32x4, Uint32x4, Sint32x4 -> 16
        }
}

/**
 * `GPUQuerySet.type`.
 *
 * The two behave very differently. `occlusion` ("how many samples survived") is **deterministic**,
 * while `timestamp` is a GPU clock whose value differs on identical input. Never assert on the latter.
 */
enum class WGPUQueryType(override val rawValue: String) : WGPUWireEnum {
    Occlusion("occlusion"),
    Timestamp("timestamp"),
}

enum class WGPULoadOp(override val rawValue: String) : WGPUWireEnum {
    Load("load"), Clear("clear"),
}

enum class WGPUStoreOp(override val rawValue: String) : WGPUWireEnum {
    Store("store"), Discard("discard"),
}

enum class WGPUBlendFactor(override val rawValue: String) : WGPUWireEnum {
    Zero("zero"),
    One("one"),
    Src("src"),
    OneMinusSrc("one-minus-src"),
    SrcAlpha("src-alpha"),
    OneMinusSrcAlpha("one-minus-src-alpha"),
    Dst("dst"),
    OneMinusDst("one-minus-dst"),
    DstAlpha("dst-alpha"),
    OneMinusDstAlpha("one-minus-dst-alpha"),
    SrcAlphaSaturated("src-alpha-saturated"),
    Constant("constant"),
    OneMinusConstant("one-minus-constant"),
}

enum class WGPUBlendOperation(override val rawValue: String) : WGPUWireEnum {
    Add("add"),
    Subtract("subtract"),
    ReverseSubtract("reverse-subtract"),
    Min("min"),
    Max("max"),
}

enum class WGPUBufferBindingType(override val rawValue: String) : WGPUWireEnum {
    Uniform("uniform"),
    Storage("storage"),
    ReadOnlyStorage("read-only-storage"),
}

enum class WGPUSamplerBindingType(override val rawValue: String) : WGPUWireEnum {
    Filtering("filtering"),
    NonFiltering("non-filtering"),
    Comparison("comparison"),
}

enum class WGPUTextureSampleType(override val rawValue: String) : WGPUWireEnum {
    Float("float"),
    UnfilterableFloat("unfilterable-float"),
    Depth("depth"),
    Sint("sint"),
    Uint("uint"),
}

enum class WGPUStorageTextureAccess(override val rawValue: String) : WGPUWireEnum {
    WriteOnly("write-only"),
    ReadOnly("read-only"),
    ReadWrite("read-write"),
}

enum class WGPUCanvasAlphaMode(override val rawValue: String) : WGPUWireEnum {
    Opaque("opaque"),
    Premultiplied("premultiplied"),
}

/**
 * `PredefinedColorSpace` — the two the spec defines. `GPUCanvasConfiguration.colorSpace` and
 * `GPUCopyExternalImageDestInfo.colorSpace` take it.
 */
enum class WGPUPredefinedColorSpace(override val rawValue: String) : WGPUWireEnum {
    Srgb("srgb"),
    DisplayP3("display-p3"),
}

/**
 * `GPUCanvasToneMappingMode`.
 *
 * `standard` clips to the SDR range (0...1) on display. `extended` passes values through up to the
 * headroom (EDR) a display can push beyond SDR white.
 *
 * Using `extended` requires two things to line up:
 * - the canvas format must hold values above 1.0 (`rgba16float`);
 * - the shader must emit **linear** values — the extended space is linear, so no sRGB encoding.
 */
enum class WGPUCanvasToneMappingMode(override val rawValue: String) : WGPUWireEnum {
    Standard("standard"),
    Extended("extended"),
}

/**
 * Shader source language. The WebGPU spec defines only WGSL; `msl` is the escape hatch the iOS
 * implementation offers to hand Metal Shading Language over directly (`docs/WGSL.md` §5).
 *
 * The constant stays here so the wire enum decodes the same on every platform — whether a backend
 * can take the language is the backend's call, not the decoder's.
 */
enum class WGPUShaderLanguage(override val rawValue: String) : WGPUWireEnum {
    Wgsl("wgsl"),
    Msl("msl"),
}

// --- Bitmask flags ---------------------------------------------------------------------------
//
// iOS models these as `OptionSet`s. Here each is an inline class over the raw bitmask, with the
// handful of set operations the engine actually uses. Build one from the wire with
// `WGPUBufferUsage(reader.requiredFlags("usage"))`, and combine constants with `or`.

/** `GPUBufferUsage` — values must match the JS constants. */
@JvmInline
value class WGPUBufferUsage(val rawValue: Long) {
    val isEmpty: Boolean get() = rawValue == 0L

    /** Whether every bit of `other` is set here. */
    fun contains(other: WGPUBufferUsage): Boolean = (rawValue and other.rawValue) == other.rawValue

    fun union(other: WGPUBufferUsage): WGPUBufferUsage = WGPUBufferUsage(rawValue or other.rawValue)

    infix fun or(other: WGPUBufferUsage): WGPUBufferUsage = union(other)

    fun intersection(other: WGPUBufferUsage): WGPUBufferUsage = WGPUBufferUsage(rawValue and other.rawValue)

    fun subtracting(other: WGPUBufferUsage): WGPUBufferUsage = WGPUBufferUsage(rawValue and other.rawValue.inv())

    fun isDisjoint(with: WGPUBufferUsage): Boolean = (rawValue and with.rawValue) == 0L

    fun isSubset(of: WGPUBufferUsage): Boolean = (rawValue and of.rawValue) == rawValue

    companion object {
        val MapRead = WGPUBufferUsage(0x0001)
        val MapWrite = WGPUBufferUsage(0x0002)
        val CopySrc = WGPUBufferUsage(0x0004)
        val CopyDst = WGPUBufferUsage(0x0008)
        val Index = WGPUBufferUsage(0x0010)
        val Vertex = WGPUBufferUsage(0x0020)
        val Uniform = WGPUBufferUsage(0x0040)
        val Storage = WGPUBufferUsage(0x0080)
        val Indirect = WGPUBufferUsage(0x0100)
        val QueryResolve = WGPUBufferUsage(0x0200)
    }
}

/** `GPUTextureUsage`. */
@JvmInline
value class WGPUTextureUsage(val rawValue: Long) {
    val isEmpty: Boolean get() = rawValue == 0L

    /** Whether every bit of `other` is set here. */
    fun contains(other: WGPUTextureUsage): Boolean = (rawValue and other.rawValue) == other.rawValue

    fun union(other: WGPUTextureUsage): WGPUTextureUsage = WGPUTextureUsage(rawValue or other.rawValue)

    infix fun or(other: WGPUTextureUsage): WGPUTextureUsage = union(other)

    fun intersection(other: WGPUTextureUsage): WGPUTextureUsage = WGPUTextureUsage(rawValue and other.rawValue)

    fun subtracting(other: WGPUTextureUsage): WGPUTextureUsage = WGPUTextureUsage(rawValue and other.rawValue.inv())

    fun isDisjoint(with: WGPUTextureUsage): Boolean = (rawValue and with.rawValue) == 0L

    fun isSubset(of: WGPUTextureUsage): Boolean = (rawValue and of.rawValue) == rawValue

    companion object {
        val CopySrc = WGPUTextureUsage(0x01)
        val CopyDst = WGPUTextureUsage(0x02)
        val TextureBinding = WGPUTextureUsage(0x04)
        val StorageBinding = WGPUTextureUsage(0x08)
        val RenderAttachment = WGPUTextureUsage(0x10)
    }
}

/** `GPUShaderStage` — the `visibility` of a bind group layout entry. */
@JvmInline
value class WGPUShaderStage(val rawValue: Long) {
    val isEmpty: Boolean get() = rawValue == 0L

    /** Whether every bit of `other` is set here. */
    fun contains(other: WGPUShaderStage): Boolean = (rawValue and other.rawValue) == other.rawValue

    fun union(other: WGPUShaderStage): WGPUShaderStage = WGPUShaderStage(rawValue or other.rawValue)

    infix fun or(other: WGPUShaderStage): WGPUShaderStage = union(other)

    fun intersection(other: WGPUShaderStage): WGPUShaderStage = WGPUShaderStage(rawValue and other.rawValue)

    fun subtracting(other: WGPUShaderStage): WGPUShaderStage = WGPUShaderStage(rawValue and other.rawValue.inv())

    fun isDisjoint(with: WGPUShaderStage): Boolean = (rawValue and with.rawValue) == 0L

    fun isSubset(of: WGPUShaderStage): Boolean = (rawValue and of.rawValue) == rawValue

    companion object {
        val Vertex = WGPUShaderStage(0x1)
        val Fragment = WGPUShaderStage(0x2)
        val Compute = WGPUShaderStage(0x4)
    }
}

/** `GPUColorWrite`. */
@JvmInline
value class WGPUColorWriteMask(val rawValue: Long) {
    val isEmpty: Boolean get() = rawValue == 0L

    /** Whether every bit of `other` is set here. */
    fun contains(other: WGPUColorWriteMask): Boolean = (rawValue and other.rawValue) == other.rawValue

    fun union(other: WGPUColorWriteMask): WGPUColorWriteMask = WGPUColorWriteMask(rawValue or other.rawValue)

    infix fun or(other: WGPUColorWriteMask): WGPUColorWriteMask = union(other)

    fun intersection(other: WGPUColorWriteMask): WGPUColorWriteMask = WGPUColorWriteMask(rawValue and other.rawValue)

    fun subtracting(other: WGPUColorWriteMask): WGPUColorWriteMask =
        WGPUColorWriteMask(rawValue and other.rawValue.inv())

    fun isDisjoint(with: WGPUColorWriteMask): Boolean = (rawValue and with.rawValue) == 0L

    fun isSubset(of: WGPUColorWriteMask): Boolean = (rawValue and of.rawValue) == rawValue

    companion object {
        val Red = WGPUColorWriteMask(0x1)
        val Green = WGPUColorWriteMask(0x2)
        val Blue = WGPUColorWriteMask(0x4)
        val Alpha = WGPUColorWriteMask(0x8)
        val All = Red or Green or Blue or Alpha
    }
}
