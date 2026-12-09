package org.lynxwebgpu.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * What a runtime gets from `WebGPURuntime` without implementing it — the members added after the
 * interface was first published must leave such a runtime compiling **and behaving as before**.
 */
class WebGPURuntimeDefaultsTests {
    /** Only the required members, none of which these tests reach. */
    private class MinimalRuntime : WebGPURuntime {
        override fun execute(payload: Map<String, Any?>): Map<String, Any?> = unused()
        override fun adapterInfo(): Map<String, Any?> = unused()
        override fun shaderCompilationInfo(handle: Long): Map<String, Any?> = unused()
        override fun canvasInfo(identifier: String): Map<String, Any?> = unused()
        override fun readBuffer(handle: Long, offset: Long, size: Long?, completion: (Map<String, Any?>) -> Unit) =
            unused()
        override fun decodeImage(
            handle: Long,
            data: ByteArray?,
            name: String?,
            options: WGPUImageDecodeOptions,
            provider: WGPUAssetProvider?,
            completion: (Map<String, Any?>) -> Unit,
        ) = unused()
        override fun attachCanvas(identifier: String) = unused()
        override fun setCanvasSurface(identifier: String, surface: Any, width: Long, height: Long) = unused()
        override fun releaseCanvasSurface(identifier: String) = unused()
        override fun attachOffscreenCanvas(identifier: String, width: Long, height: Long) = unused()
        override fun resizeCanvas(identifier: String, width: Long, height: Long) = unused()
        override fun detachCanvas(identifier: String) = unused()
        override fun readCanvasPixels(identifier: String): WGPUPixelReadback = unused()
        override val isReadyForNextFrame: Boolean get() = unused()
        override fun reset() = unused()

        private fun unused(): Nothing = throw AssertionError("not part of this test")
    }

    @Test
    fun `canvasConfiguration defaults to none — the canvas stays opaque`() {
        assertNull(MinimalRuntime().canvasConfiguration("c"))
    }

    @Test
    fun `setCanvasConfigurationListener defaults to a no-op that never calls the listener`() {
        val runtime = MinimalRuntime()
        var calls = 0
        runtime.setCanvasConfigurationListener { _, _ -> calls += 1 }
        runtime.setCanvasConfigurationListener(null)
        assertEquals(0, calls)
    }
}
