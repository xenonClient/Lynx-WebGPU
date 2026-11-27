package org.lynxwebgpu.core

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Checks that the JS client's constants (`JS/webgpu.js`) and the Kotlin flag values agree.
 *
 * The two meet **only as numbers** across the command stream — fixing one side still compiles and
 * still passes tests, while the wrong usage flags apply at runtime. This guards that silent drift.
 */
class JSConstantParityTests {
    /**
     * The repository root's `JS/webgpu.js`. Skipped where the source distribution is absent.
     *
     * Gradle runs tests from the module directory (`Android/LynxWebGPUCore`), an IDE may not — so the
     * file is looked for upward from the working directory rather than at a fixed `../..`.
     */
    private fun loadShim(): String {
        val start = File(System.getProperty("user.dir")).absoluteFile
        val shim = generateSequence(start) { it.parentFile }
            .map { File(it, "JS/webgpu.js") }
            .firstOrNull { it.isFile }
        assumeTrue("could not find JS/webgpu.js (looked upward from ${start.path})", shim != null)
        return shim!!.readText(Charsets.UTF_8)
    }

    /** Extracts the value from a `NAME: 0x0020,` form. */
    private fun constant(name: String, source: String): Long? {
        val match = Regex("\\b$name\\s*:\\s*(0x[0-9A-Fa-f]+|\\d+)").find(source) ?: return null
        val text = match.groupValues[1]
        return if (text.startsWith("0x")) text.drop(2).toLongOrNull(16) else text.toLongOrNull()
    }

    private fun assertParity(name: String, expected: Long, source: String) {
        val actual = constant(name, source)
        if (actual == null) {
            fail("JS/webgpu.js has no $name constant")
            return
        }
        assertEquals(
            "$name: JS=$actual Kotlin=$expected — the two sides of the command stream disagree",
            expected, actual,
        )
    }

    /** The body of one `export const <name> = { … };` block, or null when it is not there. */
    private fun block(name: String, source: String): String? {
        val opening = "export const $name = {"
        val start = source.indexOf(opening)
        if (start < 0) return null
        val end = source.indexOf("};", start + opening.length)
        if (end < 0) return null
        return source.substring(start + opening.length, end)
    }

    @Test
    fun test_bufferUsageFlagsMatchJS() {
        val source = loadShim()
        assertParity("MAP_READ", WGPUBufferUsage.MapRead.rawValue, source)
        assertParity("MAP_WRITE", WGPUBufferUsage.MapWrite.rawValue, source)
        assertParity("COPY_SRC", WGPUBufferUsage.CopySrc.rawValue, source)
        assertParity("COPY_DST", WGPUBufferUsage.CopyDst.rawValue, source)
        assertParity("INDEX", WGPUBufferUsage.Index.rawValue, source)
        assertParity("VERTEX", WGPUBufferUsage.Vertex.rawValue, source)
        assertParity("UNIFORM", WGPUBufferUsage.Uniform.rawValue, source)
        assertParity("STORAGE", WGPUBufferUsage.Storage.rawValue, source)
        assertParity("INDIRECT", WGPUBufferUsage.Indirect.rawValue, source)
        assertParity("QUERY_RESOLVE", WGPUBufferUsage.QueryResolve.rawValue, source)
    }

    @Test
    fun test_textureUsageFlagsMatchJS() {
        // Look only at the GPUTextureUsage block — names such as COPY_SRC collide with the buffer side.
        val source = loadShim()
        val block = block("GPUTextureUsage", source)
        if (block == null) {
            fail("could not find the GPUTextureUsage block")
            return
        }

        assertParity("COPY_SRC", WGPUTextureUsage.CopySrc.rawValue, block)
        assertParity("COPY_DST", WGPUTextureUsage.CopyDst.rawValue, block)
        assertParity("TEXTURE_BINDING", WGPUTextureUsage.TextureBinding.rawValue, block)
        assertParity("STORAGE_BINDING", WGPUTextureUsage.StorageBinding.rawValue, block)
        assertParity("RENDER_ATTACHMENT", WGPUTextureUsage.RenderAttachment.rawValue, block)
    }

    @Test
    fun test_shaderStageAndColorMaskMatchJS() {
        val source = loadShim()
        val stages = block("GPUShaderStage", source)
        if (stages == null) {
            fail("could not find the GPUShaderStage block")
            return
        }
        assertParity("VERTEX", WGPUShaderStage.Vertex.rawValue, stages)
        assertParity("FRAGMENT", WGPUShaderStage.Fragment.rawValue, stages)
        assertParity("COMPUTE", WGPUShaderStage.Compute.rawValue, stages)

        assertParity("RED", WGPUColorWriteMask.Red.rawValue, source)
        assertParity("GREEN", WGPUColorWriteMask.Green.rawValue, source)
        assertParity("BLUE", WGPUColorWriteMask.Blue.rawValue, source)
        assertParity("ALPHA", WGPUColorWriteMask.Alpha.rawValue, source)
        assertParity("ALL", WGPUColorWriteMask.All.rawValue, source)
    }
}
