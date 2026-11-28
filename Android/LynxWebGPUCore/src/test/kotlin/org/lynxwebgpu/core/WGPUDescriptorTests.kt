package org.lynxwebgpu.core

import java.util.Base64
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/** Descriptor decoding — spec defaults and validation rules. */
class WGPUDescriptorTests {
    private fun base64(bytes: ByteArray): String = Base64.getEncoder().encodeToString(bytes)

    @Test
    fun test_bufferDescriptorInfersSizeFromInitialDataLength() {
        val data = byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8)
        val descriptor = WGPUBufferDescriptor(
            WGPUValueReader(mapOf("usage" to 0x20, "data" to base64(data)))
        )

        assertEquals(8L, descriptor.size)
        assertArrayEquals(data, descriptor.initialData)
        assertTrue(descriptor.usage.contains(WGPUBufferUsage.Vertex))
    }

    @Test
    fun test_initialDataLargerThanTheBufferIsAnError() {
        assertThrows(WGPUError::class.java) {
            WGPUBufferDescriptor(
                WGPUValueReader(
                    mapOf("size" to 4, "usage" to 0x20, "data" to base64(byteArrayOf(1, 2, 3, 4, 5, 6)))
                )
            )
        }
    }

    @Test
    fun test_aZeroSizeBufferIsRejected() {
        assertThrows(WGPUError::class.java) {
            WGPUBufferDescriptor(WGPUValueReader(mapOf("size" to 0, "usage" to 0x20)))
        }
    }

    @Test
    fun test_samplerDefaultsFollowTheSpec() {
        val sampler = WGPUSamplerDescriptor(WGPUValueReader(emptyMap()))

        assertEquals(WGPUAddressMode.ClampToEdge, sampler.addressModeU)
        assertEquals(WGPUFilterMode.Nearest, sampler.magFilter)
        assertEquals(WGPUFilterMode.Nearest, sampler.mipmapFilter)
        assertEquals(0.0, sampler.lodMinClamp, 0.0)
        assertNull(sampler.compare)
    }

    @Test
    fun test_theStencilStateDefaultDoesNothing() {
        val state = WGPUDepthStencilState(WGPUValueReader(mapOf("format" to "depth24plus-stencil8")))

        // The spec defaults — compare always passes and all three ops are keep, so it has no effect.
        assertEquals(WGPUStencilFaceState(), state.stencilFront)
        assertEquals(WGPUCompareFunction.Always, state.stencilFront.compare)
        assertEquals(WGPUStencilOperation.Keep, state.stencilFront.failOp)
        assertEquals(WGPUStencilOperation.Keep, state.stencilFront.depthFailOp)
        assertEquals(WGPUStencilOperation.Keep, state.stencilFront.passOp)
        assertEquals(WGPUStencilFaceState(), state.stencilBack)
        assertEquals(0xFFFF_FFFFL, state.stencilReadMask)
        assertEquals(0xFFFF_FFFFL, state.stencilWriteMask)
        assertFalse("with only defaults there is no reason to build stencil state", state.usesStencil)
    }

    @Test
    fun test_readsStencilFrontAndBackSeparately() {
        val state = WGPUDepthStencilState(
            WGPUValueReader(
                mapOf(
                    "format" to "stencil8",
                    "stencilFront" to mapOf("compare" to "equal", "passOp" to "replace"),
                    "stencilBack" to mapOf("compare" to "never", "failOp" to "increment-wrap"),
                    "stencilReadMask" to 0x0F,
                    "stencilWriteMask" to 0,
                )
            )
        )

        assertEquals(WGPUCompareFunction.Equal, state.stencilFront.compare)
        assertEquals(WGPUStencilOperation.Replace, state.stencilFront.passOp)
        assertEquals("fields not supplied take the spec default", WGPUStencilOperation.Keep, state.stencilFront.failOp)
        assertEquals(WGPUCompareFunction.Never, state.stencilBack.compare)
        assertEquals(WGPUStencilOperation.IncrementWrap, state.stencilBack.failOp)
        assertEquals(0x0FL, state.stencilReadMask)
        assertEquals(0L, state.stencilWriteMask)
        assertTrue(state.usesStencil)
    }

    @Test
    fun test_stencilOpSpellingsMatchTheSpec() {
        // JS sends strings, so the spelling is the API — change it and it silently becomes "unknown value".
        assertEquals(
            listOf(
                "keep", "zero", "replace", "invert",
                "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap",
            ),
            WGPUStencilOperation.entries.map { it.rawValue },
        )
    }

    @Test
    fun test_anUnknownStencilOpListsTheCandidates() {
        val error = assertThrows(WGPUError::class.java) {
            WGPUDepthStencilState(
                WGPUValueReader(
                    mapOf("format" to "stencil8", "stencilFront" to mapOf("passOp" to "incrementClamp"))
                )
            )
        }
        assertTrue(
            "it must offer the spec spellings as candidates: $error",
            "$error".contains("increment-clamp"),
        )
    }

    /**
     * iOS additionally asserts `layout.metalSlotKind` here. That property is Metal's index model and
     * is not carried over, so the case itself is checked instead.
     */
    @Test
    fun test_bindGroupLayoutRequiresExactlyOneResourceKind() {
        val buffer = WGPUBindGroupLayoutEntry(
            WGPUValueReader(
                mapOf("binding" to 0, "visibility" to 0x1, "buffer" to mapOf("type" to "read-only-storage"))
            )
        )
        val layout = (buffer.layout as? WGPUBindingLayout.Buffer)?.layout
        if (layout == null) {
            fail("not a buffer binding")
            return
        }
        assertEquals(WGPUBufferBindingType.ReadOnlyStorage, layout.type)

        val texture = WGPUBindGroupLayoutEntry(
            WGPUValueReader(
                mapOf("binding" to 1, "visibility" to 0x2, "texture" to mapOf("sampleType" to "float"))
            )
        )
        assertTrue("not a texture binding", texture.layout is WGPUBindingLayout.Texture)

        assertThrows(WGPUError::class.java) {
            WGPUBindGroupLayoutEntry(WGPUValueReader(mapOf("binding" to 2, "visibility" to 0x2)))
        }
    }

    @Test
    fun test_pipelineLayoutRefAcceptsBothAutoAndAHandle() {
        assertTrue(
            "should be auto",
            WGPUPipelineLayoutRef.decode(WGPUValueReader(mapOf("layout" to "auto"))) is WGPUPipelineLayoutRef.Auto,
        )
        val explicit = WGPUPipelineLayoutRef.decode(WGPUValueReader(mapOf("layout" to 7)))
        if (explicit is WGPUPipelineLayoutRef.Explicit) {
            assertEquals(WGPUHandle(7), explicit.handle)
        } else {
            fail("should be an explicit handle")
        }
        // Omitted means auto.
        assertTrue(
            "omitted should mean auto",
            WGPUPipelineLayoutRef.decode(WGPUValueReader(emptyMap())) is WGPUPipelineLayoutRef.Auto,
        )
        assertThrows(WGPUError::class.java) {
            WGPUPipelineLayoutRef.decode(WGPUValueReader(mapOf("layout" to "nope")))
        }
    }

    @Test
    fun test_depthStencilAcceptsOnlyDepthFormats() {
        WGPUDepthStencilState(WGPUValueReader(mapOf("format" to "depth32float")))
        assertThrows(WGPUError::class.java) {
            WGPUDepthStencilState(WGPUValueReader(mapOf("format" to "rgba8unorm")))
        }
    }

    @Test
    fun test_theBlendDefaultIsReplace() {
        val target = WGPUColorTargetState(WGPUValueReader(mapOf("format" to "bgra8unorm")))
        assertNull(target.blend)
        assertEquals(WGPUColorWriteMask.All, target.writeMask)

        val blended = WGPUColorTargetState(
            WGPUValueReader(
                mapOf(
                    "format" to "bgra8unorm",
                    "blend" to mapOf(
                        "color" to mapOf("srcFactor" to "src-alpha", "dstFactor" to "one-minus-src-alpha")
                    ),
                )
            )
        )
        assertEquals(WGPUBlendFactor.SrcAlpha, blended.blend?.color?.srcFactor)
        assertEquals(WGPUBlendOperation.Add, blended.blend?.color?.operation)
        // Omitting alpha takes the spec default (one/zero).
        assertEquals(WGPUBlendFactor.One, blended.blend?.alpha?.srcFactor)
        assertEquals(WGPUBlendFactor.Zero, blended.blend?.alpha?.dstFactor)
    }

    @Test
    fun test_textureFormatDepthStencilDetectionAndByteSizes() {
        assertTrue(WGPUTextureFormat.Depth24plusStencil8.isDepthOrStencil)
        assertTrue(WGPUTextureFormat.Depth24plusStencil8.hasDepth)
        assertTrue(WGPUTextureFormat.Depth24plusStencil8.hasStencil)
        assertFalse(WGPUTextureFormat.Rgba8unorm.isDepthOrStencil)

        assertEquals(4L, WGPUTextureFormat.Rgba8unorm.bytesPerPixel)
        assertEquals(16L, WGPUTextureFormat.Rgba32float.bytesPerPixel)
        assertEquals(1L, WGPUTextureFormat.R8unorm.bytesPerPixel)
    }

    @Test
    fun test_vertexFormatByteSizes() {
        assertEquals(12L, WGPUVertexFormat.Float32x3.byteSize)
        assertEquals(4L, WGPUVertexFormat.Unorm8x4.byteSize)
        assertEquals(16L, WGPUVertexFormat.Sint32x4.byteSize)
    }

    // --- Not in the iOS suite ----------------------------------------------------------------
    //
    // The three below pin down what the port could not take from Swift as-is: the flag types are
    // hand-written here (iOS gets `OptionSet` from the standard library), and a `null` inside an
    // array arrives as a Kotlin null rather than an `NSNull`.

    @Test
    fun test_flagSetOperationsBehaveLikeAnOptionSet() {
        val readback = WGPUBufferUsage.MapRead or WGPUBufferUsage.CopyDst
        assertEquals(0x0009L, readback.rawValue)
        assertEquals(readback, WGPUBufferUsage.MapRead.union(WGPUBufferUsage.CopyDst))

        assertTrue(readback.contains(WGPUBufferUsage.MapRead))
        assertFalse(
            "contains means every bit, not any bit",
            readback.contains(WGPUBufferUsage.MapRead or WGPUBufferUsage.Vertex),
        )
        assertTrue("the empty set is contained in anything", readback.contains(WGPUBufferUsage(0)))

        assertEquals(WGPUBufferUsage.CopyDst, readback.subtracting(WGPUBufferUsage.MapRead))
        assertEquals(
            WGPUBufferUsage.MapRead,
            readback.intersection(WGPUBufferUsage.MapRead or WGPUBufferUsage.Index),
        )
        assertTrue(readback.subtracting(readback).isEmpty)
        assertFalse(readback.isEmpty)

        assertTrue(readback.isDisjoint(with = WGPUBufferUsage.Vertex))
        assertFalse(readback.isDisjoint(with = WGPUBufferUsage.CopyDst or WGPUBufferUsage.Vertex))

        val attachment = WGPUTextureUsage.RenderAttachment
        assertTrue(attachment.isSubset(of = attachment or WGPUTextureUsage.CopySrc))
        assertFalse((attachment or WGPUTextureUsage.TextureBinding).isSubset(of = attachment))

        assertEquals(0x3L, (WGPUShaderStage.Vertex or WGPUShaderStage.Fragment).rawValue)
        assertEquals(0xFL, WGPUColorWriteMask.All.rawValue)
    }

    @Test
    fun test_mappingUsageCombinesOnlyWithItsCopyUsage() {
        fun buffer(usage: Int) = WGPUBufferDescriptor(WGPUValueReader(mapOf("size" to 16, "usage" to usage)))

        // MAP_READ | COPY_DST and MAP_WRITE | COPY_SRC are the two mappable combinations.
        buffer(0x0001 or 0x0008)
        buffer(0x0002 or 0x0004)

        val read = assertThrows(WGPUError::class.java) { buffer(0x0001 or 0x0200) } // MAP_READ | QUERY_RESOLVE
        assertEquals(WGPUError.Kind.Validation, read.kind)
        assertTrue(read.message, read.message.startsWith("MAP_READ cannot combine with usages other than COPY_DST"))

        val write = assertThrows(WGPUError::class.java) { buffer(0x0002 or 0x0008) } // MAP_WRITE | COPY_DST
        assertTrue(write.message, write.message.startsWith("MAP_WRITE cannot combine with usages other than COPY_SRC"))
    }

    @Test
    fun test_renderBundleColorFormatsKeepEmptySlots() {
        // `null` in the array means "no attachment in this slot" — it must survive as a slot, not vanish.
        val descriptor = WGPURenderBundleDescriptor(
            WGPUValueReader(mapOf("colorFormats" to listOf(null, "rgba8unorm")))
        )
        assertEquals(listOf(null, WGPUTextureFormat.Rgba8unorm), descriptor.colorFormats)

        val unknown = assertThrows(WGPUError::class.java) {
            WGPURenderBundleDescriptor(WGPUValueReader(mapOf("colorFormats" to listOf("rgba8"))))
        }
        assertEquals("unknown color format \"rgba8\"", unknown.message)
        assertEquals("colorFormats", unknown.path)

        // Only empty slots and no depth/stencil format is no attachment at all.
        assertThrows(WGPUError::class.java) {
            WGPURenderBundleDescriptor(WGPUValueReader(mapOf("colorFormats" to listOf(null, null))))
        }
        WGPURenderBundleDescriptor(
            WGPUValueReader(mapOf("colorFormats" to listOf(null), "depthStencilFormat" to "depth24plus"))
        )
    }
}

/** The handle registry — type safety and lifetime. */
class WGPUObjectRegistryTests {
    private class Dummy
    private class Other

    @Test
    fun test_insertAndLookup() {
        val registry = WGPUObjectRegistry()
        val `object` = Dummy()
        registry.insert(`object`, WGPUHandle(1))

        assertTrue(registry.contains(WGPUHandle(1)))
        assertSame(`object`, registry.lookup<Dummy>(WGPUHandle(1), "Dummy"))
        assertEquals(1, registry.count)
    }

    @Test
    fun test_aMissingHandleIsAnErrorWithAnExplanation() {
        val registry = WGPUObjectRegistry()
        val error = assertThrows(WGPUError::class.java) {
            registry.lookup<Dummy>(WGPUHandle(9), "GPUBuffer")
        }
        assertTrue(error.message.contains("GPUBuffer"))
        assertTrue(error.message.contains("destroy"))
    }

    @Test
    fun test_aTypeMismatchReportsTheActualType() {
        val registry = WGPUObjectRegistry()
        registry.insert(Other(), WGPUHandle(2))

        val error = assertThrows(WGPUError::class.java) {
            registry.lookup<Dummy>(WGPUHandle(2), "Dummy")
        }
        assertTrue(error.message.contains("Other"))
    }

    @Test
    fun test_lookupFailsAfterRemoval() {
        val registry = WGPUObjectRegistry()
        registry.insert(Dummy(), WGPUHandle(3))
        registry.remove(WGPUHandle(3))

        assertFalse(registry.contains(WGPUHandle(3)))
        assertEquals(0, registry.count)
    }

    /**
     * Overwriting a live handle is **always a handle issuance bug** (JS reused a number).
     *
     * The problem is that it never surfaces as an error — same-typed collisions pass lookup too, leaving
     * only the symptom "someone else draws into my buffer". So we count it and warn.
     */
    @Test
    fun test_overwritingALiveHandleIsCounted() {
        val registry = WGPUObjectRegistry()
        assertEquals(0, registry.displacedHandleCount)

        registry.insert(Dummy(), WGPUHandle(1))
        registry.insert(Dummy(), WGPUHandle(2))
        assertEquals("a different handle is not a collision", 0, registry.displacedHandleCount)

        registry.insert(Dummy(), WGPUHandle(1))
        assertEquals(1, registry.displacedHandleCount)
        assertEquals("it was an overwrite, so the count is unchanged", 2, registry.count)
    }

    /** Reusing a number after removal is not a collision — the slot was empty. */
    @Test
    fun test_reusingAReleasedHandleIsNotADisplacement() {
        val registry = WGPUObjectRegistry()
        registry.insert(Dummy(), WGPUHandle(1))
        registry.remove(WGPUHandle(1))
        registry.insert(Dummy(), WGPUHandle(1))

        assertEquals(0, registry.displacedHandleCount)
    }

    @Test
    fun test_crossingTheObjectThresholdWarnsAndDoublesIt() {
        val registry = WGPUObjectRegistry()
        val floor = WGPUObjectRegistry.growthWarningFloor
        assertEquals("below the threshold it does not warn", 0, registry.lastWarnedThreshold)

        for (index in 0 until floor) {
            registry.insert(Dummy(), WGPUHandle(index.toLong()))
        }
        assertEquals(floor, registry.lastWarnedThreshold)

        for (index in floor until floor * 2) {
            registry.insert(Dummy(), WGPUHandle(index.toLong()))
        }
        assertEquals("it does not warn repeatedly at the same threshold", floor * 2, registry.lastWarnedThreshold)
    }

    @Test
    fun test_removeAllResetsTheWarningThresholdToo() {
        val registry = WGPUObjectRegistry()
        for (index in 0 until WGPUObjectRegistry.growthWarningFloor) {
            registry.insert(Dummy(), WGPUHandle(index.toLong()))
        }
        assertTrue(registry.lastWarnedThreshold > 0)

        registry.insert(Dummy(), WGPUHandle(0)) // bump the displacement counter too
        assertTrue(registry.displacedHandleCount > 0)

        registry.removeAll()
        assertEquals("a new page starts from a clean state", 0, registry.lastWarnedThreshold)
        assertEquals(0, registry.displacedHandleCount)
    }
}
