package org.lynxwebgpu.android.bridge

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlin.concurrent.thread
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.android.LynxWebGPUContext
import org.lynxwebgpu.core.execute

/**
 * A `<webgpu-canvas>` view composites the way JS configured its canvas — `TextureView.isOpaque`
 * following `alphaMode` — on the shipped runtime, through every path that could leave it out of step.
 *
 * Driven without Lynx (this module only compiles against it), through the same seam the element
 * uses. Configures are run on a thread of their own, as Lynx's JS thread runs them: the runtime's
 * listener fires there, and the view must only change once the main thread gets to it. (Had the
 * listener changed the view on the spot, the view's main-thread check would throw inside the batch,
 * the engine would log it, and the view would never follow — the first test would fail.)
 */
@RunWith(AndroidJUnit4::class)
class WebGPUCanvasCompositingTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val runtime = LynxWebGPUContext()
    private val compositing = WebGPUCanvasCompositing(runtime)
    private val format = runtime.adapterInfo()["preferredCanvasFormat"] as String

    @After
    fun tearDown() = runtime.close()

    @Test
    fun aViewStartsOpaqueAndFollowsEveryConfigure() {
        val view = newView()
        // Called from the test thread, not main — attach hops there itself.
        compositing.attach("c", view)
        settle()
        assertTrue("before configure() it is the spec default, opaque", isOpaque(view))

        configureFromJsThread("c", "premultiplied")
        assertFalse("premultiplied blends with what is behind", isOpaque(view))

        configureFromJsThread("c", "opaque")
        assertTrue(isOpaque(view))

        configureFromJsThread("c", "premultiplied")
        configureFromJsThread("c", null)
        assertTrue("a configure without alphaMode is opaque again, not unchanged", isOpaque(view))
    }

    @Test
    fun aConfigureThatOutranTheElementIsTakenWhenItAttaches() {
        configureFromJsThread("c", "premultiplied")
        val view = newView()
        compositing.attach("c", view)
        settle()
        assertFalse(isOpaque(view))
    }

    @Test
    fun aCanvasIdChangeTakesTheNewCanvasConfigurationAndStopsFollowingTheOld() {
        configureFromJsThread("a", "premultiplied")
        val view = newView()
        compositing.attach("a", view)
        settle()
        assertFalse(isOpaque(view))

        compositing.detach("a", view)
        compositing.attach("b", view)
        settle()
        assertTrue("canvas 'b' was never configured", isOpaque(view))

        configureFromJsThread("a", "premultiplied")
        assertTrue("the view no longer draws canvas 'a'", isOpaque(view))
    }

    @Test
    fun aRecycledViewThatTookTheIdKeepsItWhenTheOldViewDetaches() {
        val old = newView()
        val recycled = newView()
        compositing.attach("c", old)
        compositing.attach("c", recycled)
        // The old element's teardown arrives late — it must not take the id from the view that has it.
        compositing.detach("c", old)
        settle()

        configureFromJsThread("c", "premultiplied")
        assertFalse(isOpaque(recycled))
        assertTrue("the old view no longer follows the canvas", isOpaque(old))
    }

    @Test
    fun resetLeavesTheViewAsItIsAndANewElementStartsOpaque() {
        val view = newView()
        compositing.attach("c", view)
        configureFromJsThread("c", "premultiplied")
        assertFalse(isOpaque(view))

        // `device.destroy()` and page exit land here. The frame on screen stays, so does its compositing.
        runtime.reset()
        settle()
        assertFalse(isOpaque(view))

        // The configuration is gone, though: a view attaching now starts from the default.
        val next = newView()
        compositing.attach("c", next)
        settle()
        assertTrue(isOpaque(next))
    }

    @Test
    fun theViewOnlyChangesOnTheMainThread() {
        val view = newView()
        assertThrows(IllegalStateException::class.java) { view.applyCanvasConfiguration(null) }
        instrumentation.runOnMainSync { view.applyCanvasConfiguration(null) }
    }

    // --- Helpers ---------------------------------------------------------------------------------

    private fun newView(): WebGPUCanvasView {
        lateinit var view: WebGPUCanvasView
        instrumentation.runOnMainSync { view = WebGPUCanvasView(instrumentation.targetContext) }
        return view
    }

    /** A `configure()` the way JS sends it, from a thread that is not main; returns once main has caught up. */
    private fun configureFromJsThread(canvas: String, alphaMode: String?) {
        val command = mutableMapOf<String, Any?>("op" to "configureCanvas", "canvas" to canvas, "format" to format)
        if (alphaMode != null) command["alphaMode"] = alphaMode
        var result: Map<String, Any?>? = null
        thread(name = "js") { result = runtime.execute(listOf(command)) }.join()
        assertEquals("configure failed: $result", true, result?.get("ok"))
        settle()
    }

    /** Lets every post to the main thread run. */
    private fun settle() = instrumentation.waitForIdleSync()

    private fun isOpaque(view: WebGPUCanvasView): Boolean {
        var opaque = false
        instrumentation.runOnMainSync { opaque = view.isOpaque }
        return opaque
    }
}
