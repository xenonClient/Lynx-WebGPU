package org.lynxwebgpu.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * Completeness of the `WGPUCommand` decoder table — runs with no GPU.
 *
 * `opName` is an exhaustive `when` so a missing case is a compile error, but **a gap in the decoder
 * table (string → case) surfaces only at runtime** (leaking into `else`'s unsupported). The
 * exhaustive round trip of these fixtures closes that hole — add an op, add a fixture line
 * (`docs/COMMAND-STREAM.md` §7).
 */
class WGPUCommandDecodeTests {

    /** op name → the smallest payload that decodes (the test fills in the op field). */
    private val fixtures: Map<String, Map<String, Any?>> = mapOf(
        // Resources
        "createBuffer" to mapOf("id" to 1, "size" to 16, "usage" to 0x0020),
        "writeBuffer" to mapOf("buffer" to 1, "data" to listOf(0, 1, 2, 3)),
        "unmapBuffer" to mapOf("buffer" to 1),
        "createTexture" to mapOf(
            "id" to 1, "size" to mapOf("width" to 4, "height" to 4), "format" to "rgba8unorm", "usage" to 0x10,
        ),
        "writeTexture" to mapOf(
            "texture" to 1, "data" to listOf(0, 0, 0, 0), "size" to mapOf("width" to 1, "height" to 1),
        ),
        "copyExternalImageToTexture" to mapOf(
            "source" to mapOf("source" to 1), "destination" to mapOf("texture" to 2),
        ),
        "createTextureView" to mapOf("id" to 2, "texture" to 1),
        "createSampler" to mapOf("id" to 1),
        "createShaderModule" to mapOf("id" to 1, "code" to "@vertex fn v() {}"),
        "createBindGroupLayout" to mapOf("id" to 1, "entries" to emptyList<Map<String, Any?>>()),
        "createPipelineLayout" to mapOf("id" to 1, "bindGroupLayouts" to emptyList<Int>()),
        "createBindGroup" to mapOf("id" to 2, "layout" to 1, "entries" to emptyList<Map<String, Any?>>()),
        "createQuerySet" to mapOf("id" to 1, "type" to "occlusion", "count" to 4),
        "createRenderBundle" to mapOf(
            "id" to 1, "commands" to emptyList<Map<String, Any?>>(), "colorFormats" to listOf("bgra8unorm"),
        ),
        "createRenderPipeline" to mapOf("id" to 2, "vertex" to mapOf("module" to 1)),
        "createComputePipeline" to mapOf("id" to 2, "compute" to mapOf("module" to 1)),
        "getBindGroupLayout" to mapOf("id" to 3, "pipeline" to 2, "index" to 0),
        "destroy" to mapOf("id" to 1),
        // Error scopes
        "pushErrorScope" to mapOf("filter" to "validation"),
        "popErrorScope" to emptyMap(),
        // Canvas
        "configureCanvas" to mapOf("canvas" to "main"),
        "getCurrentTexture" to mapOf("id" to 1, "canvas" to "main"),
        // Render pass
        "beginRenderPass" to mapOf(
            "colorAttachments" to listOf(mapOf("view" to 1, "loadOp" to "clear", "storeOp" to "store")),
        ),
        "setPipeline" to mapOf("pipeline" to 1),
        "setBindGroup" to mapOf("index" to 0, "bindGroup" to 1),
        "setVertexBuffer" to mapOf("slot" to 0, "buffer" to 1),
        "setIndexBuffer" to mapOf("buffer" to 1, "format" to "uint16"),
        "setViewport" to mapOf("width" to 1, "height" to 1),
        "setScissorRect" to mapOf("width" to 1, "height" to 1),
        "setBlendConstant" to emptyMap(),
        "setStencilReference" to emptyMap(),
        "draw" to mapOf("vertexCount" to 3),
        "drawIndexed" to mapOf("indexCount" to 3),
        "drawIndirect" to mapOf("indirectBuffer" to 1),
        "drawIndexedIndirect" to mapOf("indirectBuffer" to 1),
        "executeBundles" to mapOf("bundles" to emptyList<Int>()),
        "beginOcclusionQuery" to mapOf("queryIndex" to 0),
        "endOcclusionQuery" to emptyMap(),
        // Compute pass
        "beginComputePass" to emptyMap(),
        "dispatchWorkgroups" to emptyMap(),
        "dispatchWorkgroupsIndirect" to mapOf("indirectBuffer" to 1),
        "endPass" to emptyMap(),
        // Copies
        "copyBufferToBuffer" to mapOf("source" to 1, "destination" to 2),
        "clearBuffer" to mapOf("buffer" to 1),
        "copyTextureToBuffer" to mapOf(
            "source" to mapOf("texture" to 1), "destination" to mapOf("buffer" to 2),
            "copySize" to mapOf("width" to 1, "height" to 1),
        ),
        "copyBufferToTexture" to mapOf(
            "source" to mapOf("buffer" to 1), "destination" to mapOf("texture" to 2),
            "copySize" to mapOf("width" to 1, "height" to 1),
        ),
        "copyTextureToTexture" to mapOf(
            "source" to mapOf("texture" to 1), "destination" to mapOf("texture" to 2),
            "copySize" to mapOf("width" to 1, "height" to 1),
        ),
        // Queries
        "resolveQuerySet" to mapOf("querySet" to 1, "destination" to 2),
        // Debug markers
        "pushDebugGroup" to mapOf("groupLabel" to "section"),
        "popDebugGroup" to emptyMap(),
        "insertDebugMarker" to mapOf("markerLabel" to "marker"),
    )

    private fun decode(vararg fields: Pair<String, Any?>): WGPUCommand =
        WGPUCommand.decode(WGPUValueReader(mapOf(*fields)))

    @Test
    fun test_everyOpDecodesAndOpNameRoundTrips() {
        // Catches a gap in the fixtures themselves — bump this count whenever a case is added.
        assertEquals("the op fixture count differs from the case count", 51, fixtures.size)

        for ((op, fields) in fixtures) {
            val decoded = try {
                WGPUCommand.decode(WGPUValueReader(fields + ("op" to op)))
            } catch (error: WGPUError) {
                throw AssertionError("'$op' failed to decode: $error")
            }
            assertEquals("'$op' decoded into a different case", op, decoded.opName)
        }
    }

    /**
     * Not in the iOS suite — there the count above is kept in step by hand. The JVM can list the
     * cases, so a case added without a fixture line fails here instead of passing unnoticed.
     */
    @Test
    fun test_everyCaseHasAFixture() {
        val cases = WGPUCommand::class.java.declaredClasses
            .filter { WGPUCommand::class.java.isAssignableFrom(it) }
            .map { it.simpleName.replaceFirstChar(Char::lowercaseChar) }
            .toSet()
        assertEquals(fixtures.keys, cases)
    }

    /**
     * Not in the iOS suite — there `UInt32(truncatingIfNeeded:)` does the WebIDL `u32` conversion; here
     * it is a mask written by hand, so the wrap is pinned down.
     */
    @Test
    fun test_setStencilReferenceWrapsLikeAU32() {
        fun reference(vararg fields: Pair<String, Any?>): Long {
            val decoded = decode("op" to "setStencilReference", *fields)
            if (decoded !is WGPUCommand.SetStencilReference) throw AssertionError("not the setStencilReference case")
            return decoded.command.reference
        }

        assertEquals(0L, reference())
        assertEquals(255L, reference("reference" to 255))
        assertEquals(0xFFFF_FFFFL, reference("reference" to -1))
        assertEquals(1L, reference("reference" to 4294967297.0)) // 2^32 + 1
    }

    @Test
    fun test_anUnknownOpIsUnsupportedWithAPath() {
        // Build the reader path exactly as in production — the shape execute splits with requiredObjects("commands").
        val commands = WGPUValueReader(mapOf("commands" to listOf(mapOf("op" to "teleport"))))
            .requiredObjects("commands")
        val error = assertThrows(WGPUError::class.java) { WGPUCommand.decode(commands[0]) }
        assertEquals(WGPUError.Kind.Unsupported, error.kind)
        assertEquals("commands[0].op", error.path)
    }

    @Test
    fun test_pushErrorScopeStillBuildsACaseWithABrokenFilter() {
        val decoded = decode("op" to "pushErrorScope", "filter" to "warp-core")
        if (decoded !is WGPUCommand.PushErrorScope) {
            fail("not the pushErrorScope case: ${decoded.opName}")
            return
        }
        // Placeholder plus the accompanying failure — a backend pushes first, then throws (the depth-keeping contract).
        assertNull(decoded.filter)
        assertEquals(WGPUError.Kind.Validation, decoded.decodeFailure?.kind)
    }

    @Test
    fun test_createRenderBundleCarriesTheCommandReadersUnchanged() {
        val decoded = decode(
            "op" to "createRenderBundle", "id" to 1,
            "commands" to listOf(mapOf("op" to "draw", "vertexCount" to 3)),
            "colorFormats" to listOf("bgra8unorm"),
        )
        if (decoded !is WGPUCommand.CreateRenderBundle) {
            fail("not the createRenderBundle case")
            return
        }
        val command = decoded.command
        // The replay-time decoding contract — feeding a stored reader back into the decoder yields the command.
        assertEquals(1, command.commands.size)
        assertEquals("draw", WGPUCommand.decode(command.commands[0]).opName)
    }

    /**
     * `pass.setBindGroup(0, bg, [Infinity])` used to reach `Int(Double.infinity)` on iOS — a runtime
     * trap that `try?` cannot catch, so one bad JS number killed the host process. Here the same input
     * would silently saturate into a plausible offset instead; either way it must be a validation error.
     */
    @Test
    fun test_setBindGroupWithAnUnusableDynamicOffsetIsAValidationError() {
        val unusable = listOf(
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN, 1e20, -1e20,
        )
        for (bad in unusable) {
            val commands = WGPUValueReader(
                mapOf(
                    "commands" to listOf(
                        mapOf(
                            "op" to "setBindGroup", "index" to 0, "bindGroup" to 1,
                            "dynamicOffsets" to listOf(0, bad),
                        )
                    )
                )
            ).requiredObjects("commands")
            val error = try {
                WGPUCommand.decode(commands[0])
                throw AssertionError("$bad did not throw")
            } catch (error: WGPUError) {
                error
            }
            assertEquals("$bad", WGPUError.Kind.Validation, error.kind)
            assertEquals("$bad", "commands[0].dynamicOffsets[1]", error.path)
        }

        // Absent still means "no dynamic offsets" — the shim omits the field when there are none.
        val plain = decode("op" to "setBindGroup", "index" to 0, "bindGroup" to 1)
        if (plain !is WGPUCommand.SetBindGroup) {
            fail("not the setBindGroup case")
            return
        }
        assertEquals(emptyList<Long>(), plain.command.dynamicOffsets)
    }

    @Test
    fun test_unusableIntegersInOtherOpsAreValidationErrors() {
        val cases: List<Pair<Map<String, Any?>, String>> = listOf(
            mapOf("op" to "executeBundles", "bundles" to listOf(Double.POSITIVE_INFINITY)) to "bundles[0]",
            mapOf("op" to "createPipelineLayout", "id" to 1, "bindGroupLayouts" to listOf(Double.NaN))
                to "bindGroupLayouts[0]",
            mapOf("op" to "draw", "vertexCount" to 3, "instanceCount" to 1e20) to "instanceCount",
            mapOf("op" to "dispatchWorkgroups", "x" to Double.NaN) to "x",
            mapOf("op" to "setVertexBuffer", "slot" to 0, "buffer" to 1, "offset" to Double.NEGATIVE_INFINITY)
                to "offset",
        )
        for ((payload, path) in cases) {
            val error = try {
                WGPUCommand.decode(WGPUValueReader(payload))
                throw AssertionError("$payload did not throw")
            } catch (error: WGPUError) {
                error
            }
            assertEquals("$payload", WGPUError.Kind.Validation, error.kind)
            assertEquals("$payload", path, error.path)
        }
    }

    // --- dispatchWorkgroups counts ---

    private fun dispatch(fields: Map<String, Any?>): WGPUDispatchWorkgroupsCommand {
        val decoded = WGPUCommand.decode(WGPUValueReader(fields + ("op" to "dispatchWorkgroups")))
        if (decoded !is WGPUCommand.DispatchWorkgroups) {
            throw WGPUError.validation("not the dispatchWorkgroups case")
        }
        return decoded.command
    }

    @Test
    fun test_aZeroWorkgroupCountIsKeptNotRaisedToOne() {
        // `dispatchWorkgroups(Math.ceil(n / 64))` with n = 0 must dispatch nothing — raising it ran the shader once.
        val cases: List<Pair<Map<String, Any?>, List<Long>>> = listOf(
            mapOf("x" to 0, "y" to 1, "z" to 1) to listOf(0L, 1L, 1L),
            mapOf("x" to 4, "y" to 0, "z" to 2) to listOf(4L, 0L, 2L),
            mapOf("x" to 4, "y" to 3, "z" to 0) to listOf(4L, 3L, 0L),
        )
        for ((fields, expected) in cases) {
            val command = dispatch(fields)
            assertEquals(expected, listOf(command.x, command.y, command.z))
            assertTrue("$fields", command.isEmpty)
        }
        assertFalse(dispatch(mapOf("x" to 1, "y" to 1, "z" to 1)).isEmpty)
    }

    @Test
    fun test_anOmittedWorkgroupCountDefaultsToOne() {
        val command = dispatch(mapOf("x" to 5))
        assertEquals(listOf(5L, 1L, 1L), listOf(command.x, command.y, command.z))
        assertFalse(command.isEmpty)
    }

    @Test
    fun test_aNegativeWorkgroupCountIsAValidationErrorWithItsPath() {
        for (key in listOf("x", "y", "z")) {
            val fields = mapOf<String, Any?>("x" to 1, "y" to 1, "z" to 1) + (key to -1)
            val error = assertThrows(WGPUError::class.java) { dispatch(fields) }
            assertEquals(WGPUError.Kind.Validation, error.kind)
            assertEquals(key, error.path)
        }
    }

    /** A read mapping's unmap carries only the handle — no data means "nothing to write back". */
    @Test
    fun test_unmapBufferWithoutDataHasNoWriteBack() {
        val decoded = decode("op" to "unmapBuffer", "buffer" to 4)
        if (decoded !is WGPUCommand.UnmapBuffer) {
            fail("not the unmapBuffer case: ${decoded.opName}")
            return
        }
        assertEquals(WGPUHandle(4), decoded.command.buffer)
        assertNull(decoded.command.offset)
        assertNull(decoded.command.data)
    }

    /**
     * A write mapping's unmap carries its bytes back (`mapAsync(GPUMapMode.WRITE)` — the JS mapping is a
     * copy). `data` arrives as an `ArrayBuffer` (`ByteArray`) from the shim; base64 and byte arrays decode too.
     */
    @Test
    fun test_unmapBufferDecodesAWriteMappingsOffsetAndData() {
        val representations = listOf<Any>(byteArrayOf(1, 2, 3, 4), "AQIDBA==", listOf(1, 2, 3, 4))
        for (data in representations) {
            val decoded = decode("op" to "unmapBuffer", "buffer" to 4, "offset" to 16, "data" to data)
            if (decoded !is WGPUCommand.UnmapBuffer) {
                fail("not the unmapBuffer case: ${decoded.opName}")
                return
            }
            assertEquals(16L, decoded.command.offset)
            assertArrayEquals(data.javaClass.simpleName, byteArrayOf(1, 2, 3, 4), decoded.command.data)
        }
    }

    /** Spec `GPUCopyExternalImageDestInfo` — the two members past the texel copy info, with their spec defaults. */
    @Test
    fun test_copyExternalImageDecodesTheDestinationAlphaAndColorSpace() {
        val omitted = decode(
            "op" to "copyExternalImageToTexture",
            "source" to mapOf("source" to 1), "destination" to mapOf("texture" to 2),
        )
        if (omitted !is WGPUCommand.CopyExternalImageToTexture) {
            fail("not the copyExternalImageToTexture case: ${omitted.opName}")
            return
        }
        val defaults = omitted.command
        assertFalse("the spec default is straight alpha", defaults.premultipliedAlpha)
        assertEquals(WGPUPredefinedColorSpace.Srgb, defaults.colorSpace)

        val given = decode(
            "op" to "copyExternalImageToTexture", "source" to mapOf("source" to 1),
            "destination" to mapOf("texture" to 2, "premultipliedAlpha" to true, "colorSpace" to "display-p3"),
        )
        if (given !is WGPUCommand.CopyExternalImageToTexture) {
            fail("not the copyExternalImageToTexture case: ${given.opName}")
            return
        }
        val command = given.command
        assertTrue(command.premultipliedAlpha)
        assertEquals(
            "decoded over the whole spec enum — the engine decides",
            WGPUPredefinedColorSpace.DisplayP3, command.colorSpace,
        )
        assertEquals(WGPUHandle(2), command.destination.texture)
    }

    @Test
    fun test_copyExternalImageRejectsAnUnknownColorSpace() {
        val error = assertThrows(WGPUError::class.java) {
            decode(
                "op" to "copyExternalImageToTexture", "source" to mapOf("source" to 1),
                "destination" to mapOf("texture" to 2, "colorSpace" to "rec2020"),
            )
        }
        assertEquals(WGPUError.Kind.Validation, error.kind)
    }

    @Test
    fun test_unmapBufferRejectsUndecodableData() {
        val error = assertThrows(WGPUError::class.java) {
            decode("op" to "unmapBuffer", "buffer" to 4, "data" to "not base64!")
        }
        assertEquals(WGPUError.Kind.Validation, error.kind)
    }
}
