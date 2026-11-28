package org.lynxwebgpu.android.demo

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.TextView
import com.lynx.tasm.LynxView
import com.lynx.tasm.LynxViewBuilder
import com.lynx.tasm.provider.AbsTemplateProvider
import java.io.IOException
import org.lynxwebgpu.android.LynxWebGPU
import org.lynxwebgpu.android.LynxWebGPUContext
import org.lynxwebgpu.android.LynxWebGPUHost

/** Reads a `.lynx.bundle` out of the APK's assets — the demo ships its bundles, it does not download them. */
private class AssetTemplateProvider(context: Context) : AbsTemplateProvider() {
    private val assets = context.applicationContext.assets

    override fun loadTemplate(uri: String, callback: Callback) {
        Thread {
            try {
                callback.onSuccess(assets.open(uri).use { it.readBytes() })
            } catch (error: IOException) {
                callback.onFailed(error.message ?: "could not read $uri")
            }
        }.start()
    }
}

/**
 * One demo scene — a LynxView running `<scene>.lynx.bundle` over the WebGPU runtime.
 *
 * This is also the reference for wiring the library into an app (`docs/LYNX-INTEGRATION.md`): build a
 * runtime, wrap it in a host, register the host with the LynxView under construction, attach.
 *
 *     adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo triangle
 */
class DemoActivity : Activity() {
    private var runtime: LynxWebGPUContext? = null
    private var host: LynxWebGPUHost? = null
    private var lynxView: LynxView? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val scene = DemoScene.named(intent.getStringExtra(EXTRA_DEMO))
        if (scene == null) {
            showError("unknown scene '${intent.getStringExtra(EXTRA_DEMO)}'")
            return
        }
        title = scene.title

        if (scene.bundleName !in (assets.list("") ?: emptyArray())) {
            showError(
                "${scene.bundleName} is not in the app's assets.\n" +
                    "Run `npm run sync` in Demo/ (it builds the bundles the demo apps ship)."
            )
            return
        }

        // The runtime (GPU backend) is the app's choice — the bridge only sees the interface.
        val runtime = try {
            LynxWebGPUContext()
        } catch (error: Exception) {
            showError("WebGPU is not available on this device.\n${error.message}")
            return
        }
        this.runtime = runtime
        val host = LynxWebGPUHost(this, runtime)
        this.host = host

        val builder = LynxViewBuilder()
        builder.setTemplateProvider(AssetTemplateProvider(this))
        LynxWebGPU.register(builder, host)
        val lynxView = builder.build(this)
        this.lynxView = lynxView
        host.attach(lynxView)

        setContentView(
            lynxView,
            ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT),
        )
        lynxView.renderTemplateUrl(scene.bundleName, initialData())
    }

    /**
     * Launch extras forwarded to the bundle as initData — the states that cannot be reached without
     * a finger (the same switches as the iOS demo's `-cardTilt` / `-altMode`).
     *
     *     adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo interactive --ef cardTilt 0.45
     *     adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo bundle --ez altMode true
     */
    private fun initialData(): Map<String, Any> {
        val data = HashMap<String, Any>()
        val tilt = intent.getFloatExtra("cardTilt", 0f)
        if (tilt != 0f) data["cardTilt"] = tilt.toDouble()
        if (intent.getBooleanExtra("altMode", false)) data["altMode"] = true
        return data
    }

    override fun onDestroy() {
        // Stops the frame loop and discards the GPU objects before the view goes.
        host?.detach()
        lynxView?.destroy()
        // The device itself is native and outlives the page unless it is closed.
        runtime?.close()
        super.onDestroy()
    }

    private fun showError(message: String) {
        val text = TextView(this)
        text.text = message
        text.setTextColor(Color.WHITE)
        text.setBackgroundColor(Color.rgb(0x15, 0x18, 0x1F))
        text.gravity = Gravity.CENTER
        text.setPadding(48, 48, 48, 48)
        setContentView(text, FrameLayout.LayoutParams(-1, -1))
    }

    companion object {
        const val EXTRA_DEMO = "demo"

        fun intent(context: Context, scene: DemoScene): Intent =
            Intent(context, DemoActivity::class.java).putExtra(EXTRA_DEMO, scene.rawValue)
    }
}
