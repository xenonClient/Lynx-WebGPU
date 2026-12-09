package org.lynxwebgpu.android.demo

/**
 * A demo scene contained in the bundles. Each is shipped as `assets/<rawValue>.lynx.bundle`.
 *
 * **The same list, the same bundles as the iOS demo** (`iOS/Projects/WebGPUDemo/Sources/DemoScene.swift`)
 * — the point of the demo on this platform is that the bundle does not change, only the runtime under it.
 */
enum class DemoScene(val rawValue: String, val title: String, val subtitle: String) {
    Triangle("triangle", "Rotating triangle", "Vertex buffer + uniform + a writeBuffer every frame"),
    Cube("cube", "3D cube", "Indexed draw + depth test + backface culling + MVP"),
    Particles("particles", "4096 particles", "Compute shader + storage buffer + instancing + additive blending"),
    Texture("texture", "Texture and sampler", "createTexture + writeTexture + sampler + textureSample"),
    Dynamic("dynamic", "Dynamic texture", "A CPU plasma uploaded by writeTexture every frame — verifies queue-ordered uploads"),
    Blending("blending", "Alpha blending", "Premultiplied alpha compositing + overlapping translucent shapes"),
    Stencil("stencil", "Stencil mask", "The stencil8-only format — the same triangle three times, split by stencil alone"),
    GpuDriven("gpudriven", "GPU-driven rendering", "Compute decides the count and indirect dispatch/draw read that buffer"),
    Bundle("bundle", "Render bundles", "120 draws recorded once — commands per frame shown in the HUD"),
    Query("query", "Queries and error scopes", "Occlusion sample counts + timestamps + a pushErrorScope comparison"),
    Readback("readback", "Compute and readback", "Compute results read on the CPU with mapAsync and displayed"),
    Constants("constants", "Pipeline constants", "One shader across several pipelines, changing only override values"),
    Msl("msl", "MSL escape hatch", "language: 'msl' — a Metal-only op; this runtime must refuse it cleanly"),
    Interactive("interactive", "Holographic card", "Grab and tilt to make the foil flow — Lynx touch → 3D pose → shader"),
    Wgsl("wgsl", "WGSL compatibility", "arrayLength + external textures + untyped constant expressions"),
    ArrayBuffer("arraybuffer", "Binary bridging", "A round trip both ways as ArrayBuffer — verifies Lynx value conversion"),
    Bench("bench", "Bridge cost measurement", "base64 string vs ArrayBuffer — comparing encoding and submission cost"),
    Hdr("hdr", "HDR gain map reconstruction", "loadAsset + a gain map compute → an rgba16float intermediate → tone mapping"),
    ScrollPass("scrollpass", "Scroll passthrough", "A canvas over a <scroll-view> — verifies passthrough-touches hit testing"),
    Fog("fog", "Condensation wipe", "A wipeable fog over a GPU-drawn shelf — all inside the spec"),
    Three("three", "three.js renderer", "A 16-item checklist plus a rotating cube in ASTC textures over a decoded PNG background"),
    Spec("spec", "Spec surface checklist", "14 spec surfaces — debug markers, diagnostics, partial mapping — checked by value"),
    Images("images", "Images and compressed textures", "ASTC and BC blocks plus PNG decoding, checked by the pixel colors read back"),
    Contracts("contracts", "Contract checklist", "Buffer copy defaults and ranges, integer vec3 layout, bundle isolation, reverse format mapping"),
    ThreeLab("threelab", "three.js advanced combinations", "TSL procedural materials · shadow maps · compute particles · instancing · bloom"),
    Overlay("overlay", "Transparent overlay", "alphaMode: 'premultiplied' over Lynx views — the views must show through");

    val bundleName: String get() = "$rawValue.lynx.bundle"

    companion object {
        fun named(rawValue: String?): DemoScene? = entries.firstOrNull { it.rawValue == rawValue }
    }
}
