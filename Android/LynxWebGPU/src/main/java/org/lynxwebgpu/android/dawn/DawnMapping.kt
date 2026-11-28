package org.lynxwebgpu.android.dawn

import androidx.webgpu.AddressMode
import androidx.webgpu.BlendFactor
import androidx.webgpu.BlendOperation
import androidx.webgpu.BufferBindingType
import androidx.webgpu.CompareFunction
import androidx.webgpu.CompositeAlphaMode
import androidx.webgpu.CullMode
import androidx.webgpu.ErrorType
import androidx.webgpu.FeatureName
import androidx.webgpu.FilterMode
import androidx.webgpu.FrontFace
import androidx.webgpu.GPUColor
import androidx.webgpu.GPUExtent3D
import androidx.webgpu.GPUOrigin3D
import androidx.webgpu.IndexFormat
import androidx.webgpu.LoadOp
import androidx.webgpu.MipmapFilterMode
import androidx.webgpu.PrimitiveTopology
import androidx.webgpu.QueryType
import androidx.webgpu.SamplerBindingType
import androidx.webgpu.StencilOperation
import androidx.webgpu.StorageTextureAccess
import androidx.webgpu.StoreOp
import androidx.webgpu.TextureAspect
import androidx.webgpu.TextureDimension
import androidx.webgpu.TextureFormat
import androidx.webgpu.TextureSampleType
import androidx.webgpu.TextureViewDimension
import androidx.webgpu.VertexFormat
import androidx.webgpu.VertexStepMode
import org.lynxwebgpu.core.WGPUAddressMode
import org.lynxwebgpu.core.WGPUBlendFactor
import org.lynxwebgpu.core.WGPUBlendOperation
import org.lynxwebgpu.core.WGPUBufferBindingType
import org.lynxwebgpu.core.WGPUCanvasAlphaMode
import org.lynxwebgpu.core.WGPUColor
import org.lynxwebgpu.core.WGPUCompareFunction
import org.lynxwebgpu.core.WGPUCullMode
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUExtent3D
import org.lynxwebgpu.core.WGPUFilterMode
import org.lynxwebgpu.core.WGPUFrontFace
import org.lynxwebgpu.core.WGPUIndexFormat
import org.lynxwebgpu.core.WGPULoadOp
import org.lynxwebgpu.core.WGPUOrigin3D
import org.lynxwebgpu.core.WGPUPrimitiveTopology
import org.lynxwebgpu.core.WGPUQueryType
import org.lynxwebgpu.core.WGPUSamplerBindingType
import org.lynxwebgpu.core.WGPUStencilOperation
import org.lynxwebgpu.core.WGPUStorageTextureAccess
import org.lynxwebgpu.core.WGPUStoreOp
import org.lynxwebgpu.core.WGPUTextureAspect
import org.lynxwebgpu.core.WGPUTextureDimension
import org.lynxwebgpu.core.WGPUTextureFormat
import org.lynxwebgpu.core.WGPUTextureSampleType
import org.lynxwebgpu.core.WGPUTextureViewDimension
import org.lynxwebgpu.core.WGPUVertexFormat
import org.lynxwebgpu.core.WGPUVertexStepMode

// Core's string enums (spec spelling) → Dawn constants.
//
// The Kotlin counterpart of iOS's `DawnMapping.swift`. The bindings model every `webgpu.h` enum as
// `Int` constants on a companion (`TextureFormat.RGBA8Unorm`), so each mapping returns an `Int`.
// Every `when` over a Core enum is an **expression with no `else`**: a constant added to Core breaks
// the compile here instead of quietly falling into a default — substituting something similar for a
// value with no mapping turns into a bug whose cause cannot be found.
internal object DawnEnum {

    fun textureFormat(format: WGPUTextureFormat): Int =
        // Move every Core constant across — with no else, a format added to Core is caught at compile time.
        when (format) {
            WGPUTextureFormat.R8unorm -> TextureFormat.R8Unorm
            WGPUTextureFormat.R8snorm -> TextureFormat.R8Snorm
            WGPUTextureFormat.R8uint -> TextureFormat.R8Uint
            WGPUTextureFormat.R8sint -> TextureFormat.R8Sint
            WGPUTextureFormat.R16uint -> TextureFormat.R16Uint
            WGPUTextureFormat.R16sint -> TextureFormat.R16Sint
            WGPUTextureFormat.R16float -> TextureFormat.R16Float
            WGPUTextureFormat.Rg8unorm -> TextureFormat.RG8Unorm
            WGPUTextureFormat.Rg8snorm -> TextureFormat.RG8Snorm
            WGPUTextureFormat.Rg8uint -> TextureFormat.RG8Uint
            WGPUTextureFormat.Rg8sint -> TextureFormat.RG8Sint
            WGPUTextureFormat.R32uint -> TextureFormat.R32Uint
            WGPUTextureFormat.R32sint -> TextureFormat.R32Sint
            WGPUTextureFormat.R32float -> TextureFormat.R32Float
            WGPUTextureFormat.Rg16uint -> TextureFormat.RG16Uint
            WGPUTextureFormat.Rg16sint -> TextureFormat.RG16Sint
            WGPUTextureFormat.Rg16float -> TextureFormat.RG16Float
            WGPUTextureFormat.Rgba8unorm -> TextureFormat.RGBA8Unorm
            WGPUTextureFormat.Rgba8unormSRGB -> TextureFormat.RGBA8UnormSrgb
            WGPUTextureFormat.Rgba8snorm -> TextureFormat.RGBA8Snorm
            WGPUTextureFormat.Rgba8uint -> TextureFormat.RGBA8Uint
            WGPUTextureFormat.Rgba8sint -> TextureFormat.RGBA8Sint
            WGPUTextureFormat.Bgra8unorm -> TextureFormat.BGRA8Unorm
            WGPUTextureFormat.Bgra8unormSRGB -> TextureFormat.BGRA8UnormSrgb
            WGPUTextureFormat.Rgb10a2unorm -> TextureFormat.RGB10A2Unorm
            WGPUTextureFormat.Rgb10a2uint -> TextureFormat.RGB10A2Uint
            WGPUTextureFormat.Rg11b10ufloat -> TextureFormat.RG11B10Ufloat
            WGPUTextureFormat.Rgb9e5ufloat -> TextureFormat.RGB9E5Ufloat
            WGPUTextureFormat.Rg32uint -> TextureFormat.RG32Uint
            WGPUTextureFormat.Rg32sint -> TextureFormat.RG32Sint
            WGPUTextureFormat.Rg32float -> TextureFormat.RG32Float
            WGPUTextureFormat.Rgba16uint -> TextureFormat.RGBA16Uint
            WGPUTextureFormat.Rgba16sint -> TextureFormat.RGBA16Sint
            WGPUTextureFormat.Rgba16float -> TextureFormat.RGBA16Float
            WGPUTextureFormat.Rgba32uint -> TextureFormat.RGBA32Uint
            WGPUTextureFormat.Rgba32sint -> TextureFormat.RGBA32Sint
            WGPUTextureFormat.Rgba32float -> TextureFormat.RGBA32Float
            WGPUTextureFormat.Stencil8 -> TextureFormat.Stencil8
            WGPUTextureFormat.Depth16unorm -> TextureFormat.Depth16Unorm
            WGPUTextureFormat.Depth24plus -> TextureFormat.Depth24Plus
            WGPUTextureFormat.Depth24plusStencil8 -> TextureFormat.Depth24PlusStencil8
            WGPUTextureFormat.Depth32float -> TextureFormat.Depth32Float
            WGPUTextureFormat.Depth32floatStencil8 -> TextureFormat.Depth32FloatStencil8
            WGPUTextureFormat.Bc1RGBAUnorm -> TextureFormat.BC1RGBAUnorm
            WGPUTextureFormat.Bc1RGBAUnormSRGB -> TextureFormat.BC1RGBAUnormSrgb
            WGPUTextureFormat.Bc2RGBAUnorm -> TextureFormat.BC2RGBAUnorm
            WGPUTextureFormat.Bc2RGBAUnormSRGB -> TextureFormat.BC2RGBAUnormSrgb
            WGPUTextureFormat.Bc3RGBAUnorm -> TextureFormat.BC3RGBAUnorm
            WGPUTextureFormat.Bc3RGBAUnormSRGB -> TextureFormat.BC3RGBAUnormSrgb
            WGPUTextureFormat.Bc4RUnorm -> TextureFormat.BC4RUnorm
            WGPUTextureFormat.Bc4RSnorm -> TextureFormat.BC4RSnorm
            WGPUTextureFormat.Bc5RGUnorm -> TextureFormat.BC5RGUnorm
            WGPUTextureFormat.Bc5RGSnorm -> TextureFormat.BC5RGSnorm
            WGPUTextureFormat.Bc6hRGBUfloat -> TextureFormat.BC6HRGBUfloat
            WGPUTextureFormat.Bc6hRGBFloat -> TextureFormat.BC6HRGBFloat
            WGPUTextureFormat.Bc7RGBAUnorm -> TextureFormat.BC7RGBAUnorm
            WGPUTextureFormat.Bc7RGBAUnormSRGB -> TextureFormat.BC7RGBAUnormSrgb
            WGPUTextureFormat.Etc2RGB8Unorm -> TextureFormat.ETC2RGB8Unorm
            WGPUTextureFormat.Etc2RGB8UnormSRGB -> TextureFormat.ETC2RGB8UnormSrgb
            WGPUTextureFormat.Etc2RGB8A1Unorm -> TextureFormat.ETC2RGB8A1Unorm
            WGPUTextureFormat.Etc2RGB8A1UnormSRGB -> TextureFormat.ETC2RGB8A1UnormSrgb
            WGPUTextureFormat.Etc2RGBA8Unorm -> TextureFormat.ETC2RGBA8Unorm
            WGPUTextureFormat.Etc2RGBA8UnormSRGB -> TextureFormat.ETC2RGBA8UnormSrgb
            WGPUTextureFormat.EacR11Unorm -> TextureFormat.EACR11Unorm
            WGPUTextureFormat.EacR11Snorm -> TextureFormat.EACR11Snorm
            WGPUTextureFormat.EacRG11Unorm -> TextureFormat.EACRG11Unorm
            WGPUTextureFormat.EacRG11Snorm -> TextureFormat.EACRG11Snorm
            WGPUTextureFormat.Astc4x4Unorm -> TextureFormat.ASTC4x4Unorm
            WGPUTextureFormat.Astc4x4UnormSRGB -> TextureFormat.ASTC4x4UnormSrgb
            WGPUTextureFormat.Astc5x4Unorm -> TextureFormat.ASTC5x4Unorm
            WGPUTextureFormat.Astc5x4UnormSRGB -> TextureFormat.ASTC5x4UnormSrgb
            WGPUTextureFormat.Astc5x5Unorm -> TextureFormat.ASTC5x5Unorm
            WGPUTextureFormat.Astc5x5UnormSRGB -> TextureFormat.ASTC5x5UnormSrgb
            WGPUTextureFormat.Astc6x5Unorm -> TextureFormat.ASTC6x5Unorm
            WGPUTextureFormat.Astc6x5UnormSRGB -> TextureFormat.ASTC6x5UnormSrgb
            WGPUTextureFormat.Astc6x6Unorm -> TextureFormat.ASTC6x6Unorm
            WGPUTextureFormat.Astc6x6UnormSRGB -> TextureFormat.ASTC6x6UnormSrgb
            WGPUTextureFormat.Astc8x5Unorm -> TextureFormat.ASTC8x5Unorm
            WGPUTextureFormat.Astc8x5UnormSRGB -> TextureFormat.ASTC8x5UnormSrgb
            WGPUTextureFormat.Astc8x6Unorm -> TextureFormat.ASTC8x6Unorm
            WGPUTextureFormat.Astc8x6UnormSRGB -> TextureFormat.ASTC8x6UnormSrgb
            WGPUTextureFormat.Astc8x8Unorm -> TextureFormat.ASTC8x8Unorm
            WGPUTextureFormat.Astc8x8UnormSRGB -> TextureFormat.ASTC8x8UnormSrgb
            WGPUTextureFormat.Astc10x5Unorm -> TextureFormat.ASTC10x5Unorm
            WGPUTextureFormat.Astc10x5UnormSRGB -> TextureFormat.ASTC10x5UnormSrgb
            WGPUTextureFormat.Astc10x6Unorm -> TextureFormat.ASTC10x6Unorm
            WGPUTextureFormat.Astc10x6UnormSRGB -> TextureFormat.ASTC10x6UnormSrgb
            WGPUTextureFormat.Astc10x8Unorm -> TextureFormat.ASTC10x8Unorm
            WGPUTextureFormat.Astc10x8UnormSRGB -> TextureFormat.ASTC10x8UnormSrgb
            WGPUTextureFormat.Astc10x10Unorm -> TextureFormat.ASTC10x10Unorm
            WGPUTextureFormat.Astc10x10UnormSRGB -> TextureFormat.ASTC10x10UnormSrgb
            WGPUTextureFormat.Astc12x10Unorm -> TextureFormat.ASTC12x10Unorm
            WGPUTextureFormat.Astc12x10UnormSRGB -> TextureFormat.ASTC12x10UnormSrgb
            WGPUTextureFormat.Astc12x12Unorm -> TextureFormat.ASTC12x12Unorm
            WGPUTextureFormat.Astc12x12UnormSRGB -> TextureFormat.ASTC12x12UnormSrgb
        }

    /** The inverse of [textureFormat], derived from it so the two cannot drift. */
    private val coreFormats: Map<Int, WGPUTextureFormat> =
        WGPUTextureFormat.entries.associateBy { textureFormat(it) }

    /**
     * A Dawn format → Core's, or null for one Core does not carry (`R16Unorm`, …). Needed here and not
     * on iOS: a surface's formats are **measured** (`GPUSurface.getCapabilities`, the acquired
     * texture), where iOS's layer is simply told `bgra8unorm`.
     */
    fun coreTextureFormat(format: Int): WGPUTextureFormat? = coreFormats[format]

    fun vertexFormat(format: WGPUVertexFormat): Int =
        when (format) {
            WGPUVertexFormat.Uint8x2 -> VertexFormat.Uint8x2
            WGPUVertexFormat.Uint8x4 -> VertexFormat.Uint8x4
            WGPUVertexFormat.Sint8x2 -> VertexFormat.Sint8x2
            WGPUVertexFormat.Sint8x4 -> VertexFormat.Sint8x4
            WGPUVertexFormat.Unorm8x2 -> VertexFormat.Unorm8x2
            WGPUVertexFormat.Unorm8x4 -> VertexFormat.Unorm8x4
            WGPUVertexFormat.Snorm8x2 -> VertexFormat.Snorm8x2
            WGPUVertexFormat.Snorm8x4 -> VertexFormat.Snorm8x4
            WGPUVertexFormat.Uint16x2 -> VertexFormat.Uint16x2
            WGPUVertexFormat.Uint16x4 -> VertexFormat.Uint16x4
            WGPUVertexFormat.Sint16x2 -> VertexFormat.Sint16x2
            WGPUVertexFormat.Sint16x4 -> VertexFormat.Sint16x4
            WGPUVertexFormat.Unorm16x2 -> VertexFormat.Unorm16x2
            WGPUVertexFormat.Unorm16x4 -> VertexFormat.Unorm16x4
            WGPUVertexFormat.Snorm16x2 -> VertexFormat.Snorm16x2
            WGPUVertexFormat.Snorm16x4 -> VertexFormat.Snorm16x4
            WGPUVertexFormat.Float16x2 -> VertexFormat.Float16x2
            WGPUVertexFormat.Float16x4 -> VertexFormat.Float16x4
            WGPUVertexFormat.Float32 -> VertexFormat.Float32
            WGPUVertexFormat.Float32x2 -> VertexFormat.Float32x2
            WGPUVertexFormat.Float32x3 -> VertexFormat.Float32x3
            WGPUVertexFormat.Float32x4 -> VertexFormat.Float32x4
            WGPUVertexFormat.Uint32 -> VertexFormat.Uint32
            WGPUVertexFormat.Uint32x2 -> VertexFormat.Uint32x2
            WGPUVertexFormat.Uint32x3 -> VertexFormat.Uint32x3
            WGPUVertexFormat.Uint32x4 -> VertexFormat.Uint32x4
            WGPUVertexFormat.Sint32 -> VertexFormat.Sint32
            WGPUVertexFormat.Sint32x2 -> VertexFormat.Sint32x2
            WGPUVertexFormat.Sint32x3 -> VertexFormat.Sint32x3
            WGPUVertexFormat.Sint32x4 -> VertexFormat.Sint32x4
        }

    fun compare(function: WGPUCompareFunction): Int =
        when (function) {
            WGPUCompareFunction.Never -> CompareFunction.Never
            WGPUCompareFunction.Less -> CompareFunction.Less
            WGPUCompareFunction.Equal -> CompareFunction.Equal
            WGPUCompareFunction.LessEqual -> CompareFunction.LessEqual
            WGPUCompareFunction.Greater -> CompareFunction.Greater
            WGPUCompareFunction.NotEqual -> CompareFunction.NotEqual
            WGPUCompareFunction.GreaterEqual -> CompareFunction.GreaterEqual
            WGPUCompareFunction.Always -> CompareFunction.Always
        }

    fun stencilOperation(operation: WGPUStencilOperation): Int =
        when (operation) {
            WGPUStencilOperation.Keep -> StencilOperation.Keep
            WGPUStencilOperation.Zero -> StencilOperation.Zero
            WGPUStencilOperation.Replace -> StencilOperation.Replace
            WGPUStencilOperation.Invert -> StencilOperation.Invert
            WGPUStencilOperation.IncrementClamp -> StencilOperation.IncrementClamp
            WGPUStencilOperation.DecrementClamp -> StencilOperation.DecrementClamp
            WGPUStencilOperation.IncrementWrap -> StencilOperation.IncrementWrap
            WGPUStencilOperation.DecrementWrap -> StencilOperation.DecrementWrap
        }

    fun topology(topology: WGPUPrimitiveTopology): Int =
        when (topology) {
            WGPUPrimitiveTopology.PointList -> PrimitiveTopology.PointList
            WGPUPrimitiveTopology.LineList -> PrimitiveTopology.LineList
            WGPUPrimitiveTopology.LineStrip -> PrimitiveTopology.LineStrip
            WGPUPrimitiveTopology.TriangleList -> PrimitiveTopology.TriangleList
            WGPUPrimitiveTopology.TriangleStrip -> PrimitiveTopology.TriangleStrip
        }

    fun frontFace(face: WGPUFrontFace): Int =
        when (face) {
            WGPUFrontFace.Ccw -> FrontFace.CCW
            WGPUFrontFace.Cw -> FrontFace.CW
        }

    fun cullMode(mode: WGPUCullMode): Int =
        when (mode) {
            WGPUCullMode.None -> CullMode.None
            WGPUCullMode.Front -> CullMode.Front
            WGPUCullMode.Back -> CullMode.Back
        }

    fun indexFormat(format: WGPUIndexFormat): Int =
        when (format) {
            WGPUIndexFormat.Uint16 -> IndexFormat.Uint16
            WGPUIndexFormat.Uint32 -> IndexFormat.Uint32
        }

    fun stepMode(mode: WGPUVertexStepMode): Int =
        when (mode) {
            WGPUVertexStepMode.Vertex -> VertexStepMode.Vertex
            WGPUVertexStepMode.Instance -> VertexStepMode.Instance
        }

    /** Null is `Undefined` — what a read-only depth/stencil aspect must pass (`Load` there is a validation error). */
    fun loadOp(op: WGPULoadOp?): Int =
        when (op) {
            WGPULoadOp.Load -> LoadOp.Load
            WGPULoadOp.Clear -> LoadOp.Clear
            null -> LoadOp.Undefined
        }

    /** Null is `Undefined` — see [loadOp]. */
    fun storeOp(op: WGPUStoreOp?): Int =
        when (op) {
            WGPUStoreOp.Store -> StoreOp.Store
            WGPUStoreOp.Discard -> StoreOp.Discard
            null -> StoreOp.Undefined
        }

    fun blendFactor(factor: WGPUBlendFactor): Int =
        when (factor) {
            WGPUBlendFactor.Zero -> BlendFactor.Zero
            WGPUBlendFactor.One -> BlendFactor.One
            WGPUBlendFactor.Src -> BlendFactor.Src
            WGPUBlendFactor.OneMinusSrc -> BlendFactor.OneMinusSrc
            WGPUBlendFactor.SrcAlpha -> BlendFactor.SrcAlpha
            WGPUBlendFactor.OneMinusSrcAlpha -> BlendFactor.OneMinusSrcAlpha
            WGPUBlendFactor.Dst -> BlendFactor.Dst
            WGPUBlendFactor.OneMinusDst -> BlendFactor.OneMinusDst
            WGPUBlendFactor.DstAlpha -> BlendFactor.DstAlpha
            WGPUBlendFactor.OneMinusDstAlpha -> BlendFactor.OneMinusDstAlpha
            WGPUBlendFactor.SrcAlphaSaturated -> BlendFactor.SrcAlphaSaturated
            WGPUBlendFactor.Constant -> BlendFactor.Constant
            WGPUBlendFactor.OneMinusConstant -> BlendFactor.OneMinusConstant
        }

    fun blendOperation(operation: WGPUBlendOperation): Int =
        when (operation) {
            WGPUBlendOperation.Add -> BlendOperation.Add
            WGPUBlendOperation.Subtract -> BlendOperation.Subtract
            WGPUBlendOperation.ReverseSubtract -> BlendOperation.ReverseSubtract
            WGPUBlendOperation.Min -> BlendOperation.Min
            WGPUBlendOperation.Max -> BlendOperation.Max
        }

    fun addressMode(mode: WGPUAddressMode): Int =
        when (mode) {
            WGPUAddressMode.ClampToEdge -> AddressMode.ClampToEdge
            WGPUAddressMode.RepeatMode -> AddressMode.Repeat
            WGPUAddressMode.MirrorRepeat -> AddressMode.MirrorRepeat
        }

    fun filter(mode: WGPUFilterMode): Int =
        when (mode) {
            WGPUFilterMode.Nearest -> FilterMode.Nearest
            WGPUFilterMode.Linear -> FilterMode.Linear
        }

    fun mipmapFilter(mode: WGPUFilterMode): Int =
        when (mode) {
            WGPUFilterMode.Nearest -> MipmapFilterMode.Nearest
            WGPUFilterMode.Linear -> MipmapFilterMode.Linear
        }

    fun textureDimension(dimension: WGPUTextureDimension): Int =
        when (dimension) {
            WGPUTextureDimension.OneD -> TextureDimension._1D
            WGPUTextureDimension.TwoD -> TextureDimension._2D
            WGPUTextureDimension.ThreeD -> TextureDimension._3D
        }

    fun viewDimension(dimension: WGPUTextureViewDimension?): Int =
        when (dimension) {
            WGPUTextureViewDimension.OneD -> TextureViewDimension._1D
            WGPUTextureViewDimension.TwoD -> TextureViewDimension._2D
            WGPUTextureViewDimension.TwoDArray -> TextureViewDimension._2DArray
            WGPUTextureViewDimension.Cube -> TextureViewDimension.Cube
            WGPUTextureViewDimension.CubeArray -> TextureViewDimension.CubeArray
            WGPUTextureViewDimension.ThreeD -> TextureViewDimension._3D
            null -> TextureViewDimension.Undefined
        }

    fun aspect(aspect: WGPUTextureAspect): Int =
        when (aspect) {
            WGPUTextureAspect.All -> TextureAspect.All
            WGPUTextureAspect.StencilOnly -> TextureAspect.StencilOnly
            WGPUTextureAspect.DepthOnly -> TextureAspect.DepthOnly
        }

    fun queryType(type: WGPUQueryType): Int =
        when (type) {
            WGPUQueryType.Occlusion -> QueryType.Occlusion
            WGPUQueryType.Timestamp -> QueryType.Timestamp
        }

    fun bufferBindingType(type: WGPUBufferBindingType): Int =
        when (type) {
            WGPUBufferBindingType.Uniform -> BufferBindingType.Uniform
            WGPUBufferBindingType.Storage -> BufferBindingType.Storage
            WGPUBufferBindingType.ReadOnlyStorage -> BufferBindingType.ReadOnlyStorage
        }

    fun samplerBindingType(type: WGPUSamplerBindingType): Int =
        when (type) {
            WGPUSamplerBindingType.Filtering -> SamplerBindingType.Filtering
            WGPUSamplerBindingType.NonFiltering -> SamplerBindingType.NonFiltering
            WGPUSamplerBindingType.Comparison -> SamplerBindingType.Comparison
        }

    fun sampleType(type: WGPUTextureSampleType): Int =
        when (type) {
            WGPUTextureSampleType.Float -> TextureSampleType.Float
            WGPUTextureSampleType.UnfilterableFloat -> TextureSampleType.UnfilterableFloat
            WGPUTextureSampleType.Depth -> TextureSampleType.Depth
            WGPUTextureSampleType.Sint -> TextureSampleType.Sint
            WGPUTextureSampleType.Uint -> TextureSampleType.Uint
        }

    fun storageAccess(access: WGPUStorageTextureAccess): Int =
        when (access) {
            WGPUStorageTextureAccess.WriteOnly -> StorageTextureAccess.WriteOnly
            WGPUStorageTextureAccess.ReadOnly -> StorageTextureAccess.ReadOnly
            WGPUStorageTextureAccess.ReadWrite -> StorageTextureAccess.ReadWrite
        }

    /**
     * `GPUCanvasAlphaMode` → the surface's composite alpha mode. Whether the surface has that mode is
     * the canvas's question (`DawnWindowCanvas`).
     */
    fun alphaMode(mode: WGPUCanvasAlphaMode): Int =
        when (mode) {
            WGPUCanvasAlphaMode.Opaque -> CompositeAlphaMode.Opaque
            WGPUCanvasAlphaMode.Premultiplied -> CompositeAlphaMode.Premultiplied
        }

    fun color(color: WGPUColor): GPUColor = GPUColor(r = color.red, g = color.green, b = color.blue, a = color.alpha)

    /** A negative or out-of-range value is validation, not a wrapped coordinate (`dawnU32`). */
    fun origin(origin: WGPUOrigin3D, field: String): GPUOrigin3D =
        GPUOrigin3D(
            x = dawnU32(origin.x, "$field.x"),
            y = dawnU32(origin.y, "$field.y"),
            z = dawnU32(origin.z, "$field.z"),
        )

    fun extent(extent: WGPUExtent3D, field: String): GPUExtent3D =
        GPUExtent3D(
            width = dawnU32(extent.width, "$field.width"),
            height = dawnU32(extent.height, "$field.height"),
            depthOrArrayLayers = dawnU32(extent.depthOrArrayLayers, "$field.depthOrArrayLayers"),
        )

    /** A Dawn feature → the spec spelling. An unknown feature is null — neither advertised nor requested. */
    fun featureLabel(feature: Int): String? =
        when (feature) {
            FeatureName.DepthClipControl -> "depth-clip-control"
            FeatureName.Depth32FloatStencil8 -> "depth32float-stencil8"
            FeatureName.TextureCompressionBC -> "texture-compression-bc"
            FeatureName.TextureCompressionETC2 -> "texture-compression-etc2"
            FeatureName.TextureCompressionASTC -> "texture-compression-astc"
            FeatureName.TimestampQuery -> "timestamp-query"
            FeatureName.IndirectFirstInstance -> "indirect-first-instance"
            FeatureName.ShaderF16 -> "shader-f16"
            FeatureName.RG11B10UfloatRenderable -> "rg11b10ufloat-renderable"
            FeatureName.BGRA8UnormStorage -> "bgra8unorm-storage"
            FeatureName.Float32Filterable -> "float32-filterable"
            else -> null
        }

    /**
     * The optional feature a compressed format needs (the spec spelling carried in `adapter.features`),
     * or null for an uncompressed format. ETC2 and EAC are **the same feature bit** in the spec.
     *
     * iOS reads this off Core (`WGPUTextureFormat.compressionFamily.featureName`). The Kotlin Core
     * does not carry that property, so the same rule lives here.
     */
    fun compressionFeature(format: WGPUTextureFormat): String? =
        when {
            !format.isCompressed -> null
            format.rawValue.startsWith("bc") -> "texture-compression-bc"
            format.rawValue.startsWith("astc-") -> "texture-compression-astc"
            else -> "texture-compression-etc2"
        }

    fun errorType(type: Int, message: String): WGPUError =
        when (type) {
            ErrorType.Validation -> WGPUError.validation("Dawn: $message")
            ErrorType.OutOfMemory -> WGPUError.outOfMemory("Dawn: $message")
            else -> WGPUError.backend("Dawn: $message")
        }
}
