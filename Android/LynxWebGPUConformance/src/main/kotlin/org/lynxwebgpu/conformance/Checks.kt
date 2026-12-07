package org.lynxwebgpu.conformance

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import org.lynxwebgpu.conformance.ConformanceHarness.Pixel
import org.lynxwebgpu.conformance.WebGPUConformance.Check

// The checks that make up the suite.
//
// Each check looks at **one place in the contract**. Adding a check here is the last step of
// `docs/COMMAND-STREAM.md` §7 when you add a new op.
//
// **Ported from `iOS/Sources/LynxWebGPUConformance/Checks.swift` without changing a check.** What a
// check sends (op names, keys, values, WGSL) and what it expects (pixels, tolerances, error kinds and
// paths) is the iOS text; when one side changes, the other has to follow in the same commit, or the
// two platforms stop being measured against the same contract. Integers ride as `Long` and reals as
// `Double`, the two shapes a JS number takes on this side of the bridge.

/**
 * A full-screen triangle — no vertex buffer, driven by `vertex_index` alone.
 * The fragment output is a fixed color, which keeps the pixel assertions simple.
 */
val WebGPUConformance.fullscreenShader: String
    get() = """
        @vertex
        fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
            var positions = array<vec2f, 3>(
                vec2f(-1.0, -1.0),
                vec2f( 3.0, -1.0),
                vec2f(-1.0,  3.0),
            );
            return vec4f(positions[index], 0.0, 1.0);
        }

        @fragment
        fn fs_main() -> @location(0) vec4f {
            return vec4f(1.0, 0.0, 0.0, 1.0);
        }
    """.trimIndent()

val WebGPUConformance.checks: List<Check>
    get() = listOf(
        clearColor,
        solidDraw,
        vertexBuffer,
        uniformBindGroup,
        indexBufferEquivalence,
        computeStorageReadback,
        copyBufferToBuffer,
        clearBuffer,
        textureUploadAndSample,
        copyTextureToBuffer,
        alphaBlending,
        depthTest,
        renderBundleEquivalence,
        indirectDrawEquivalence,
        errorAccumulation,
        errorScopeCapture,
        errorScopeAttribution,
        handleTypeMismatch,
        adapterLimitsSpelling,
        canvasInfoReporting,
        // Frame lifetime and callback APIs (LifecycleChecks.kt)
        presentFalsePreservesFrame,
        presentExpiresFrame,
        emptyPresentClosesFrame,
        readBufferContract,
        mapWriteContract,
        resizeCanvasReflects,
        shaderCompilationInfoShape,
        mslOptional,
        decodeImageUpload,
        frameReadiness,
        pumpConcurrency,
    )

// --- Render basics ---------------------------------------------------------------------------

/** The clear color comes out as given — the shortest path through opening and closing a render pass. */
val WebGPUConformance.clearColor: Check
    get() = Check("clear-color") { harness ->
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0.25, "g" to 0.5, "b" to 0.75, "a" to 1.0),
                ))),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectPixel(x = 32, y = 32, equals = Pixel(64, 128, 191, 255))
    }

/** WGSL → pipeline → draw actually changes pixels. */
val WebGPUConformance.solidDraw: Check
    get() = Check("solid-draw") { harness ->
        harness.executeExpectingSuccess(
            harness.canvasSetup + harness.fullscreenPipeline(module = 1, pipeline = 2) + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 2L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectPixel(x = 32, y = 32, equals = Pixel(255, 0, 0, 255), note = "draw result")
    }

/** A vertex buffer's position and color reach rasterization (inside and outside differ). */
val WebGPUConformance.vertexBuffer: Check
    get() = Check("vertex-buffer") { harness ->
        // Interleaved position (x,y) + color (r,g,b) — stride 20B
        val vertices: List<Float> = listOf(
            -0.5f, -0.5f, 1f, 0f, 0f,
             0.5f, -0.5f, 1f, 0f, 0f,
             0.0f,  0.5f, 1f, 0f, 0f,
        )
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createShaderModule", "id" to 1L, "code" to vertexColorShader),
                mapOf("op" to "createBuffer", "id" to 2L,
                      "usage" to (WebGPUUsage.vertex or WebGPUUsage.copyDst),
                      "data" to vertices.conformanceBase64),
                mapOf("op" to "createRenderPipeline", "id" to 3L, "layout" to "auto",
                      "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main", "buffers" to listOf(mapOf(
                          "arrayStride" to 20L,
                          "attributes" to listOf(
                              mapOf("format" to "float32x2", "offset" to 0L, "shaderLocation" to 0L),
                              mapOf("format" to "float32x3", "offset" to 8L, "shaderLocation" to 1L),
                          ),
                      ))),
                      "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                          "targets" to listOf(mapOf("format" to "rgba8unorm")))),
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 3L),
                mapOf("op" to "setVertexBuffer", "slot" to 0L, "buffer" to 2L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectPixel(x = 32, y = 32, equals = Pixel(255, 0, 0, 255), note = "inside the triangle")
        harness.expectPixel(x = 1, y = 1, equals = Pixel(0, 0, 255, 255), note = "outside the triangle (clear color)")
    }

/** A uniform buffer reaches the fragment output — checks that bind group assignment matches the shader. */
val WebGPUConformance.uniformBindGroup: Check
    get() = Check("uniform-bind-group") { harness ->
        val tint: List<Float> = listOf(0f, 1f, 0f, 1f)
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createShaderModule", "id" to 1L, "code" to tintShader),
                mapOf("op" to "createBuffer", "id" to 2L, "size" to 16L,
                      "usage" to (WebGPUUsage.uniform or WebGPUUsage.copyDst),
                      "data" to tint.conformanceBase64),
                mapOf("op" to "createRenderPipeline", "id" to 3L, "layout" to "auto",
                      "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                      "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                          "targets" to listOf(mapOf("format" to "rgba8unorm")))),
                mapOf("op" to "getBindGroupLayout", "id" to 4L, "pipeline" to 3L, "index" to 0L),
                mapOf("op" to "createBindGroup", "id" to 5L, "layout" to 4L,
                      "entries" to listOf(mapOf("binding" to 0L, "resource" to mapOf("buffer" to 2L)))),
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 0L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 3L),
                mapOf("op" to "setBindGroup", "index" to 0L, "bindGroup" to 5L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectPixel(x = 32, y = 32, equals = Pixel(0, 255, 0, 255), note = "uniform color")
    }

/** `drawIndexed` draws the same triangle as a direct draw, **pixel for pixel**. */
val WebGPUConformance.indexBufferEquivalence: Check
    get() = Check("index-buffer-equivalence") { harness ->
        // Four quad corners. The direct path lists six; the indexed path uses four plus six indices.
        val corners: List<Float> = listOf(-0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f)
        val expanded: List<Float> = listOf(
            -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f,
            -0.5f,  0.5f, 0.5f, -0.5f,  0.5f, 0.5f,
        )
        val indices: List<UShort> = listOf(0u, 1u, 2u, 2u, 1u, 3u)

        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createShaderModule", "id" to 1L, "code" to positionOnlyShader),
                mapOf("op" to "createBuffer", "id" to 2L, "usage" to WebGPUUsage.vertex,
                      "data" to expanded.conformanceBase64),
                mapOf("op" to "createBuffer", "id" to 3L, "usage" to WebGPUUsage.vertex,
                      "data" to corners.conformanceBase64),
                mapOf("op" to "createBuffer", "id" to 4L, "usage" to WebGPUUsage.index,
                      "data" to indices.conformanceBase64),
                mapOf("op" to "createRenderPipeline", "id" to 5L, "layout" to "auto",
                      "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main", "buffers" to listOf(mapOf(
                          "arrayStride" to 8L,
                          "attributes" to listOf(mapOf("format" to "float32x2", "offset" to 0L, "shaderLocation" to 0L)),
                      ))),
                      "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                          "targets" to listOf(mapOf("format" to "rgba8unorm")))),
            ) + harness.quadPass(pipeline = 5, vertexBuffer = 2, drawing = mapOf("op" to "draw", "vertexCount" to 6L))
        )
        val direct = harness.frameBytes()

        harness.executeExpectingSuccess(
            harness.canvasSetup + harness.quadPass(
                pipeline = 5, vertexBuffer = 3,
                before = listOf(mapOf("op" to "setIndexBuffer", "buffer" to 4L, "format" to "uint16")),
                drawing = mapOf("op" to "drawIndexed", "indexCount" to 6L),
            )
        )
        harness.expectFrameEquals(direct, "drawIndexed produced a different picture than the direct draw")
    }

// --- Compute and buffers ---------------------------------------------------------------------

/** A compute pass writes into a storage buffer and the values can be read back. */
val WebGPUConformance.computeStorageReadback: Check
    get() = Check("compute-storage-readback") { harness ->
        val shader = """
            @group(0) @binding(0) var<storage, read_write> data: array<u32>;

            @compute @workgroup_size(4)
            fn main(@builtin(global_invocation_id) id: vec3u) {
                data[id.x] = id.x * 2u;
            }
        """.trimIndent()
        // The spec forbids combining `MAP_READ` with usages other than `COPY_DST` — a storage
        // buffer cannot be mapped directly, so it is copied into a readback buffer first (the same shape as on the web).
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createShaderModule", "id" to 1L, "code" to shader),
            mapOf("op" to "createBuffer", "id" to 2L, "size" to 16L,
                  "usage" to (WebGPUUsage.storage or WebGPUUsage.copySrc)),
            mapOf("op" to "createBuffer", "id" to 6L, "size" to 16L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead)),
            mapOf("op" to "createComputePipeline", "id" to 3L, "layout" to "auto",
                  "compute" to mapOf("module" to 1L, "entryPoint" to "main")),
            mapOf("op" to "getBindGroupLayout", "id" to 4L, "pipeline" to 3L, "index" to 0L),
            mapOf("op" to "createBindGroup", "id" to 5L, "layout" to 4L,
                  "entries" to listOf(mapOf("binding" to 0L, "resource" to mapOf("buffer" to 2L)))),
            mapOf("op" to "beginComputePass"),
            mapOf("op" to "setPipeline", "pipeline" to 3L),
            mapOf("op" to "setBindGroup", "index" to 0L, "bindGroup" to 5L),
            mapOf("op" to "dispatchWorkgroups", "x" to 1L),
            mapOf("op" to "endPass"),
            mapOf("op" to "copyBufferToBuffer", "source" to 2L, "destination" to 6L, "size" to 16L),
        ))
        val values = harness.readBufferSyncAsUInt32(handle = 6)
        if (values != listOf(0L, 2L, 4L, 6L)) {
            throw ConformanceFailure("compute result was $values — expected [0, 2, 4, 6]")
        }
    }

/** `copyBufferToBuffer` moves bytes across unchanged. */
val WebGPUConformance.copyBufferToBuffer: Check
    get() = Check("copy-buffer-to-buffer") { harness ->
        val source: List<Float> = listOf(1f, 2f, 3f, 4f)
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createBuffer", "id" to 1L,
                  "usage" to (WebGPUUsage.copySrc or WebGPUUsage.copyDst),
                  "data" to source.conformanceBase64),
            mapOf("op" to "createBuffer", "id" to 2L, "size" to 16L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead)),
            mapOf("op" to "copyBufferToBuffer", "source" to 1L, "destination" to 2L, "size" to 16L),
        ))
        val copied = harness.readBufferSyncAsFloat(handle = 2)
        if (!sameFloats(copied, source)) {
            throw ConformanceFailure("copy result was $copied — expected $source")
        }
    }

/** `clearBuffer` zeroes a range (the path that never ships a zero array from the CPU). */
val WebGPUConformance.clearBuffer: Check
    get() = Check("clear-buffer") { harness ->
        val filled: List<Float> = listOf(7f, 7f, 7f, 7f)
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createBuffer", "id" to 1L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead),
                  "data" to filled.conformanceBase64),
            mapOf("op" to "clearBuffer", "buffer" to 1L, "offset" to 0L, "size" to 8L),
        ))
        val values = harness.readBufferSyncAsFloat(handle = 1)
        if (!sameFloats(values, listOf(0f, 0f, 7f, 7f))) {
            throw ConformanceFailure("clearBuffer result was $values — expected [0, 0, 7, 7]")
        }
    }

/**
 * Swift's `[Float] == [Float]`: element by element with IEEE `==`. (`List<Float>.equals` compares
 * boxed floats instead, where `0f` differs from `-0f` and NaN equals itself.)
 */
private fun sameFloats(lhs: List<Float>, rhs: List<Float>): Boolean =
    lhs.size == rhs.size && lhs.indices.all { lhs[it] == rhs[it] }

// --- Textures --------------------------------------------------------------------------------

/** A shader samples pixels uploaded with `writeTexture`. */
val WebGPUConformance.textureUploadAndSample: Check
    get() = Check("texture-upload-and-sample") { harness ->
        val shader = """
            @group(0) @binding(0) var source: texture_2d<f32>;
            @group(0) @binding(1) var linearSampler: sampler;

            @vertex
            fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                var positions = array<vec2f, 3>(
                    vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0),
                );
                return vec4f(positions[index], 0.0, 1.0);
            }

            @fragment
            fn fs_main() -> @location(0) vec4f {
                return textureSample(source, linearSampler, vec2f(0.25, 0.25));
            }
        """.trimIndent()
        // 2×2 RGBA8 — the top-left is red and the shader samples that spot.
        val pixels: List<UByte> = listOf(
            255u, 0u, 0u, 255u, 0u, 255u, 0u, 255u,
            0u, 0u, 255u, 255u, 255u, 255u, 0u, 255u,
        )
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createShaderModule", "id" to 1L, "code" to shader),
                mapOf("op" to "createTexture", "id" to 2L, "size" to mapOf("width" to 2L, "height" to 2L),
                      "format" to "rgba8unorm",
                      "usage" to (WebGPUUsage.textureBinding or WebGPUUsage.textureCopyDst)),
                mapOf("op" to "writeTexture", "texture" to 2L, "data" to pixels.conformanceBase64,
                      "bytesPerRow" to 8L, "size" to mapOf("width" to 2L, "height" to 2L)),
                mapOf("op" to "createTextureView", "id" to 3L, "texture" to 2L),
                mapOf("op" to "createSampler", "id" to 4L),
                mapOf("op" to "createRenderPipeline", "id" to 5L, "layout" to "auto",
                      "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                      "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                          "targets" to listOf(mapOf("format" to "rgba8unorm")))),
                mapOf("op" to "getBindGroupLayout", "id" to 6L, "pipeline" to 5L, "index" to 0L),
                mapOf("op" to "createBindGroup", "id" to 7L, "layout" to 6L, "entries" to listOf(
                    mapOf("binding" to 0L, "resource" to mapOf("textureView" to 3L)),
                    mapOf("binding" to 1L, "resource" to mapOf("sampler" to 4L)),
                )),
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 0L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 5L),
                mapOf("op" to "setBindGroup", "index" to 0L, "bindGroup" to 7L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectPixel(x = 32, y = 32, equals = Pixel(255, 0, 0, 255), note = "top-left texel")
    }

/**
 * Downloads a render target into a buffer (`copyTextureToBuffer`).
 *
 * The width is 64 so the row stride is 256B — the alignment the spec requires.
 */
val WebGPUConformance.copyTextureToBuffer: Check
    get() = Check("copy-texture-to-buffer") { harness ->
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "createTexture", "id" to 1L, "size" to mapOf("width" to 64L, "height" to 4L),
                  "format" to "rgba8unorm",
                  "usage" to (WebGPUUsage.renderAttachment or WebGPUUsage.textureCopySrc)),
            mapOf("op" to "createTextureView", "id" to 2L, "texture" to 1L),
            mapOf("op" to "createBuffer", "id" to 3L, "size" to 1024L,
                  "usage" to (WebGPUUsage.copyDst or WebGPUUsage.mapRead)),
            mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                "view" to 2L, "loadOp" to "clear", "storeOp" to "store",
                "clearValue" to mapOf("r" to 1L, "g" to 0L, "b" to 0L, "a" to 1L),
            ))),
            mapOf("op" to "endPass"),
            mapOf("op" to "copyTextureToBuffer",
                  "source" to mapOf("texture" to 1L),
                  "destination" to mapOf("buffer" to 3L, "bytesPerRow" to 256L),
                  "copySize" to mapOf("width" to 64L, "height" to 4L)),
        ))
        val bytes = harness.readBufferSyncAsUInt8(handle = 3)
        if (bytes.size != 1024) {
            throw ConformanceFailure("readback length was ${bytes.size}B — expected 1024B")
        }
        if (bytes.take(4) != listOf<UByte>(255u, 0u, 0u, 255u) ||
            bytes.takeLast(4) != listOf<UByte>(255u, 0u, 0u, 255u)
        ) {
            throw ConformanceFailure(
                "copied pixels differ — first ${bytes.take(4)}, last ${bytes.takeLast(4)}"
            )
        }
    }

// --- Pipeline state --------------------------------------------------------------------------

/** The alpha blending formula is applied. */
val WebGPUConformance.alphaBlending: Check
    get() = Check("alpha-blending") { harness ->
        val shader = fullscreenShader.replace(
            "return vec4f(1.0, 0.0, 0.0, 1.0);",
            "return vec4f(1.0, 0.0, 0.0, 0.5);",
        )
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createShaderModule", "id" to 1L, "code" to shader),
                mapOf("op" to "createRenderPipeline", "id" to 2L, "layout" to "auto",
                      "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                      "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main", "targets" to listOf(mapOf(
                          "format" to "rgba8unorm",
                          "blend" to mapOf(
                              "color" to mapOf("srcFactor" to "src-alpha", "dstFactor" to "one-minus-src-alpha"),
                              "alpha" to mapOf("srcFactor" to "one", "dstFactor" to "one-minus-src-alpha"),
                          ),
                      )))),
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 2L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        // 0.5·red + 0.5·blue
        harness.expectPixel(x = 32, y = 32, equals = Pixel(128, 0, 128, 255), tolerance = 3)
    }

/** The depth test hides the triangle behind. */
val WebGPUConformance.depthTest: Check
    get() = Check("depth-test") { harness ->
        val near = depthShader(z = 0.2f, color = "vec4f(1.0, 0.0, 0.0, 1.0)")
        val far = depthShader(z = 0.8f, color = "vec4f(0.0, 1.0, 0.0, 1.0)")
        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createTexture", "id" to 20L, "size" to mapOf("width" to 64L, "height" to 64L),
                      "format" to "depth32float", "usage" to WebGPUUsage.renderAttachment),
                mapOf("op" to "createTextureView", "id" to 21L, "texture" to 20L),
                mapOf("op" to "createShaderModule", "id" to 1L, "code" to near),
                mapOf("op" to "createShaderModule", "id" to 2L, "code" to far),
                mapOf("op" to "createRenderPipeline", "id" to 3L, "layout" to "auto",
                      "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                      "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                          "targets" to listOf(mapOf("format" to "rgba8unorm"))),
                      "depthStencil" to mapOf("format" to "depth32float", "depthWriteEnabled" to true,
                                              "depthCompare" to "less")),
                mapOf("op" to "createRenderPipeline", "id" to 4L, "layout" to "auto",
                      "vertex" to mapOf("module" to 2L, "entryPoint" to "vs_main"),
                      "fragment" to mapOf("module" to 2L, "entryPoint" to "fs_main",
                                          "targets" to listOf(mapOf("format" to "rgba8unorm"))),
                      "depthStencil" to mapOf("format" to "depth32float", "depthWriteEnabled" to true,
                                              "depthCompare" to "less")),
                mapOf("op" to "beginRenderPass",
                      "colorAttachments" to listOf(mapOf(
                          "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                          "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 0L, "a" to 1L),
                      )),
                      "depthStencilAttachment" to mapOf(
                          "view" to 21L, "depthLoadOp" to "clear", "depthStoreOp" to "store",
                          "depthClearValue" to 1.0,
                      )),
                mapOf("op" to "setPipeline", "pipeline" to 3L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "setPipeline", "pipeline" to 4L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectPixel(x = 32, y = 32, equals = Pixel(255, 0, 0, 255), note = "the front triangle must remain")
    }

/** A render bundle produces **the same picture as direct encoding** — the bundle contract itself. */
val WebGPUConformance.renderBundleEquivalence: Check
    get() = Check("render-bundle-equivalence") { harness ->
        val setup: List<Map<String, Any?>> = listOf(
            mapOf("op" to "createShaderModule", "id" to 1L, "code" to fullscreenShader),
            mapOf("op" to "createRenderPipeline", "id" to 2L, "layout" to "auto",
                  "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                  "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                      "targets" to listOf(mapOf("format" to "rgba8unorm")))),
        )
        harness.executeExpectingSuccess(
            harness.canvasSetup + setup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 2L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        val direct = harness.frameBytes()

        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "createRenderBundle", "id" to 3L,
                      "colorFormats" to listOf("rgba8unorm"),
                      "commands" to listOf(
                          mapOf("op" to "setPipeline", "pipeline" to 2L),
                          mapOf("op" to "draw", "vertexCount" to 3L),
                      )),
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "executeBundles", "bundles" to listOf(3L)),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectFrameEquals(direct, "bundle execution produced a different picture than direct encoding")
    }

/**
 * An indirect draw produces **the same picture** as a direct draw.
 *
 * Runs only where the device supports indirect arguments — the iOS simulator drops out here.
 */
val WebGPUConformance.indirectDrawEquivalence: Check
    get() = Check("indirect-draw-equivalence", requiresFeature = "indirect-first-instance") { harness ->
        // vertexCount, instanceCount, firstVertex, firstInstance — four u32s
        val arguments: List<UInt> = listOf(3u, 1u, 0u, 0u)
        val argumentBytes = ByteBuffer.allocate(arguments.size * 4).order(ByteOrder.LITTLE_ENDIAN).let { buffer ->
            arguments.forEach { buffer.putInt(it.toInt()) }
            Base64.getEncoder().encodeToString(buffer.array())
        }
        val setup: List<Map<String, Any?>> = listOf(
            mapOf("op" to "createShaderModule", "id" to 1L, "code" to fullscreenShader),
            mapOf("op" to "createRenderPipeline", "id" to 2L, "layout" to "auto",
                  "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                  "fragment" to mapOf("module" to 1L, "entryPoint" to "fs_main",
                                      "targets" to listOf(mapOf("format" to "rgba8unorm")))),
            mapOf("op" to "createBuffer", "id" to 3L,
                  "usage" to (WebGPUUsage.indirect or WebGPUUsage.copyDst), "data" to argumentBytes),
        )
        harness.executeExpectingSuccess(
            harness.canvasSetup + setup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 2L),
                mapOf("op" to "draw", "vertexCount" to 3L),
                mapOf("op" to "endPass"),
            )
        )
        val direct = harness.frameBytes()

        harness.executeExpectingSuccess(
            harness.canvasSetup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
                ))),
                mapOf("op" to "setPipeline", "pipeline" to 2L),
                mapOf("op" to "drawIndirect", "indirectBuffer" to 3L, "indirectOffset" to 0L),
                mapOf("op" to "endPass"),
            )
        )
        harness.expectFrameEquals(direct, "the indirect draw produced a different picture than the direct draw")
    }

// --- Error contract --------------------------------------------------------------------------

/** **One error does not kill the batch** — the results of earlier commands remain. */
val WebGPUConformance.errorAccumulation: Check
    get() = Check("error-accumulation") { harness ->
        val result = harness.execute(
            harness.canvasSetup + listOf(
                mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
                    "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
                    "clearValue" to mapOf("r" to 0L, "g" to 1L, "b" to 0L, "a" to 1L),
                ))),
                mapOf("op" to "endPass"),
                // setPipeline outside a pass — not valid.
                mapOf("op" to "setPipeline", "pipeline" to 999L),
            )
        )
        if (result["ok"] != false) {
            throw ConformanceFailure("an invalid command was present but ok: true came back")
        }
        val errors = asDictionaries(result["errors"])
        if (errors.isNullOrEmpty()) {
            throw ConformanceFailure("the error list is empty")
        }
        if (errors.none { (it["path"] as? String)?.startsWith("commands[") == true }) {
            throw ConformanceFailure("the error carries no command stream path — $errors")
        }
        // The clear before the error must survive.
        harness.expectPixel(x = 32, y = 32, equals = Pixel(0, 255, 0, 255), note = "the clear before the error")
    }

/** An error scope **intercepts** the error — it is not carried in the batch result. */
val WebGPUConformance.errorScopeCapture: Check
    get() = Check("error-scope-capture") { harness ->
        val result = harness.execute(listOf(
            mapOf("op" to "pushErrorScope", "filter" to "validation"),
            mapOf("op" to "setPipeline", "pipeline" to 1L),
            mapOf("op" to "popErrorScope"),
        ))
        if (result["ok"] != true) {
            throw ConformanceFailure(
                "an error caught by a scope was also carried in the batch result — ${ConformanceHarness.describeErrors(result)}"
            )
        }
        val scopes = result["errorScopes"] as? List<*>
        if (scopes == null || scopes.size != 1) {
            throw ConformanceFailure("errorScopes was ${result["errorScopes"] ?: "absent"} — expected 1")
        }
        val captured = asDictionary(scopes[0])
        if (captured == null || (captured["kind"] as? String) != "validation") {
            throw ConformanceFailure("the scope did not catch the validation error — ${scopes[0]}")
        }
    }

/**
 * An error is filed with the scopes **open when its command ran**, not those open at batch end.
 *
 * `push → create → pop` in one batch is exactly what the shim's `createRenderPipelineAsync`
 * sends. A runtime collecting its validator's errors only at batch end (after the pop already
 * resolved) resolves the scope clean — the promise hands out an invalid pipeline — and leaks the
 * error to `uncapturederror`. The same failing creation after the pop must land in `errors`.
 * The error is one every validator raises at creation (a missing entry point), so it judges a
 * native validator (Dawn) and the engine's (Metal) alike.
 */
val WebGPUConformance.errorScopeAttribution: Check
    get() = Check("error-scope-attribution") { harness ->
        val badPipeline: (Long) -> Map<String, Any?> = { id ->
            mapOf("op" to "createRenderPipeline", "id" to id, "layout" to "auto",
                  "vertex" to mapOf("module" to 1L, "entryPoint" to "vs_main"),
                  "fragment" to mapOf("module" to 1L, "entryPoint" to "no_such_entry_point",
                                      "targets" to listOf(mapOf("format" to "rgba8unorm"))))
        }
        val result = harness.execute(listOf(
            mapOf("op" to "createShaderModule", "id" to 1L, "code" to WebGPUConformance.fullscreenShader),
            mapOf("op" to "pushErrorScope", "filter" to "validation"),
            badPipeline(2),
            mapOf("op" to "popErrorScope"),
            // Same failure, no scope open — must reach the batch result.
            badPipeline(3),
        ))
        val scopes = result["errorScopes"] as? List<*>
        if (scopes == null || scopes.size != 1) {
            throw ConformanceFailure("errorScopes was ${result["errorScopes"] ?: "absent"} — expected 1")
        }
        val captured = asDictionary(scopes[0])
        if (captured == null || (captured["kind"] as? String) != "validation") {
            throw ConformanceFailure(
                "the scope around the creation resolved without its error (${scopes[0]}) — errors: " +
                    ConformanceHarness.describeErrors(result)
            )
        }
        val errors = asDictionaries(result["errors"])
        if (result["ok"] != false ||
            errors == null ||
            errors.none { (it["kind"] as? String) == "validation" }
        ) {
            throw ConformanceFailure("the unscoped creation's error did not reach the batch result")
        }
    }

/** A handle type mismatch is **a validation error, not a crash** (WebGPU is a safe API). */
val WebGPUConformance.handleTypeMismatch: Check
    get() = Check("handle-type-mismatch") { harness ->
        val errors = harness.executeExpectingFailure(listOf(
            mapOf("op" to "createBuffer", "id" to 1L, "size" to 16L, "usage" to WebGPUUsage.uniform),
            // Put a buffer handle where a texture view belongs.
            mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf("view" to 1L))),
        ))
        if (errors.none { (it["kind"] as? String) == "validation" }) {
            throw ConformanceFailure("not a validation error — $errors")
        }
    }

// --- Query APIs ------------------------------------------------------------------------------

/**
 * `adapter.limits` comes out **with the spec spelling exactly**.
 *
 * Web libraries read these names to set their own budgets — naming them our own way makes them
 * see `undefined` and build wrong assumptions.
 */
val WebGPUConformance.adapterLimitsSpelling: Check
    get() = Check("adapter-limits-spelling") { harness ->
        val info = harness.runtime.adapterInfo()
        val limits = asDictionary(info["limits"])
            ?: throw ConformanceFailure("adapterInfo has no limits")
        val required = listOf(
            "maxTextureDimension2D", "maxBindGroups", "maxBufferSize",
            "maxUniformBufferBindingSize", "maxStorageBufferBindingSize",
            "minUniformBufferOffsetAlignment", "minStorageBufferOffsetAlignment",
            "maxVertexBuffers", "maxVertexAttributes", "maxColorAttachments",
            "maxComputeWorkgroupSizeX", "maxComputeWorkgroupsPerDimension",
        )
        val missing = required.filter { limits[it] == null }
        if (missing.isNotEmpty()) {
            throw ConformanceFailure("spec entries missing from limits — ${missing.joinToString(separator = ", ")}")
        }
        if ((info["preferredCanvasFormat"] as? String) == null) {
            throw ConformanceFailure("preferredCanvasFormat is absent")
        }
        val adapter = asDictionary(info["info"])
        if (adapter == null ||
            adapter["vendor"] !is String || adapter["architecture"] !is String ||
            adapter["description"] !is String
        ) {
            throw ConformanceFailure("not the shape of GPUAdapterInfo — ${info["info"] ?: "absent"}")
        }
    }

/** `canvasInfo` reports the configured size and format. */
val WebGPUConformance.canvasInfoReporting: Check
    get() = Check("canvas-info") { harness ->
        harness.executeExpectingSuccess(listOf(
            mapOf("op" to "configureCanvas", "canvas" to harness.canvas, "format" to "rgba8unorm"),
        ))
        val info = harness.runtime.canvasInfo(harness.canvas)
        if (info["ok"] != true) {
            throw ConformanceFailure("canvasInfo failed — ${ConformanceHarness.describeErrors(info)}")
        }
        if (asInteger(info["width"]) != harness.width ||
            asInteger(info["height"]) != harness.height
        ) {
            throw ConformanceFailure(
                "size was ${info["width"] ?: "?"}×${info["height"] ?: "?"} — " +
                    "expected ${harness.width}×${harness.height}"
            )
        }
        if ((info["format"] as? String) != "rgba8unorm") {
            throw ConformanceFailure("format was ${info["format"] ?: "absent"} — expected rgba8unorm")
        }
        // A missing canvas must answer with an error (not a crash).
        if (harness.runtime.canvasInfo("no-such-canvas")["ok"] != false) {
            throw ConformanceFailure("asked about a missing canvas but got ok: true")
        }
    }

// --- Shader fragments ------------------------------------------------------------------------

val WebGPUConformance.vertexColorShader: String
    get() = """
        struct VertexOutput {
            @builtin(position) position: vec4f,
            @location(0) color: vec3f,
        };

        @vertex
        fn vs_main(@location(0) position: vec2f, @location(1) color: vec3f) -> VertexOutput {
            var out: VertexOutput;
            out.position = vec4f(position, 0.0, 1.0);
            out.color = color;
            return out;
        }

        @fragment
        fn fs_main(in: VertexOutput) -> @location(0) vec4f {
            return vec4f(in.color, 1.0);
        }
    """.trimIndent()

val WebGPUConformance.positionOnlyShader: String
    get() = """
        @vertex
        fn vs_main(@location(0) position: vec2f) -> @builtin(position) vec4f {
            return vec4f(position, 0.0, 1.0);
        }

        @fragment
        fn fs_main() -> @location(0) vec4f {
            return vec4f(1.0, 1.0, 0.0, 1.0);
        }
    """.trimIndent()

val WebGPUConformance.tintShader: String
    get() = """
        struct Tint { color: vec4f };
        @group(0) @binding(0) var<uniform> tint: Tint;

        @vertex
        fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
            var positions = array<vec2f, 3>(
                vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0),
            );
            return vec4f(positions[index], 0.0, 1.0);
        }

        @fragment
        fn fs_main() -> @location(0) vec4f {
            return tint.color;
        }
    """.trimIndent()

fun WebGPUConformance.depthShader(z: Float, color: String): String =
    """
        @vertex
        fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
            var positions = array<vec2f, 3>(
                vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0),
            );
            return vec4f(positions[index], $z, 1.0);
        }

        @fragment
        fn fs_main() -> @location(0) vec4f {
            return $color;
        }
    """.trimIndent()

// --- Stream fragments ------------------------------------------------------------------------

/**
 * Configures the canvas and obtains this batch's drawable texture (10) and view (11).
 *
 * Drawable handles are **frame-scoped**, so they must be obtained again in every batch
 * (`docs/COMMAND-STREAM.md` §4-5).
 */
internal val ConformanceHarness.canvasSetup: List<Map<String, Any?>>
    get() = listOf(
        mapOf("op" to "configureCanvas", "canvas" to canvas, "format" to "rgba8unorm"),
        mapOf("op" to "getCurrentTexture", "id" to 10L, "canvas" to canvas),
        mapOf("op" to "createTextureView", "id" to 11L, "texture" to 10L),
    )

/** A shader plus pipeline drawing one full-screen triangle. */
internal fun ConformanceHarness.fullscreenPipeline(module: Long, pipeline: Long): List<Map<String, Any?>> =
    listOf(
        mapOf("op" to "createShaderModule", "id" to module, "code" to WebGPUConformance.fullscreenShader),
        mapOf("op" to "createRenderPipeline", "id" to pipeline, "layout" to "auto",
              "vertex" to mapOf("module" to module, "entryPoint" to "vs_main"),
              "fragment" to mapOf("module" to module, "entryPoint" to "fs_main",
                                  "targets" to listOf(mapOf("format" to "rgba8unorm")))),
    )

/** A render pass drawing one quad (shared by the direct and indexed paths). */
internal fun ConformanceHarness.quadPass(
    pipeline: Long,
    vertexBuffer: Long,
    before: List<Map<String, Any?>> = emptyList(),
    drawing: Map<String, Any?>,
): List<Map<String, Any?>> =
    listOf<Map<String, Any?>>(
        mapOf("op" to "beginRenderPass", "colorAttachments" to listOf(mapOf(
            "view" to 11L, "loadOp" to "clear", "storeOp" to "store",
            "clearValue" to mapOf("r" to 0L, "g" to 0L, "b" to 1L, "a" to 1L),
        ))),
        mapOf("op" to "setPipeline", "pipeline" to pipeline),
        mapOf("op" to "setVertexBuffer", "slot" to 0L, "buffer" to vertexBuffer),
    ) + before + listOf(drawing, mapOf("op" to "endPass"))
