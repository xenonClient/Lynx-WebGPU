package org.lynxwebgpu.android

import android.graphics.ImageFormat
import android.media.ImageReader
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.core.execute

/** The runtime's own lifetime — what `LynxWebGPUContext` adds on top of the engine and the backend. */
@RunWith(AndroidJUnit4::class)
class LynxWebGPUContextTest {

    /**
     * A runtime closed while canvases are still attached has to release their surfaces **before** the
     * device goes. The proof is the native window: Vulkan refuses a second swapchain on a window that
     * is still in use, and Dawn reports that as a lost device — so if `close()` abandoned the first
     * surface, the second runtime below could not draw on the same window.
     */
    @Test
    fun closeReleasesAttachedCanvasesBeforeTheDevice() {
        val reader = ImageReader.newInstance(64, 64, ImageFormat.PRIVATE, 2)
        try {
            repeat(2) { round ->
                val runtime = LynxWebGPUContext()
                runtime.attachOffscreenCanvas("offscreen", 16, 16)
                runtime.attachCanvas("window")
                runtime.setCanvasSurface("window", reader.surface, 64, 64)

                val format = runtime.adapterInfo()["preferredCanvasFormat"] as String
                val result = runtime.execute(
                    listOf(
                        mapOf("op" to "configureCanvas", "canvas" to "window", "format" to format),
                        mapOf("op" to "getCurrentTexture", "id" to 1L, "canvas" to "window"),
                    ),
                )
                assertEquals("round $round: the window canvas takes a frame — $result", true, result["ok"])

                // Both canvases are still attached, and a frame is acquired on one of them.
                runtime.close()
                // Idempotent — a second close must not touch the closed backend.
                runtime.close()
            }
        } finally {
            reader.close()
        }
    }

    @Test
    fun aClosedRuntimeHasNoCanvasesLeft() {
        val runtime = LynxWebGPUContext()
        runtime.attachOffscreenCanvas("a", 8, 8)
        runtime.attachCanvas("b")
        assertEquals(true, runtime.canvasInfo("a")["ok"])
        runtime.close()
        assertTrue(
            "a detached canvas is reported as missing",
            runtime.canvasInfo("a")["ok"] == false && runtime.canvasInfo("b")["ok"] == false,
        )
    }
}
