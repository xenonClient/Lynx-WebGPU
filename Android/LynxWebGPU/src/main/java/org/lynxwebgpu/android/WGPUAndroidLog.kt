package org.lynxwebgpu.android

import android.util.Log
import org.lynxwebgpu.core.WGPULog

/**
 * Points the library's logger at Logcat.
 *
 * The contract module is plain JVM and cannot see `android.util.Log`, so it logs through a sink
 * (`WGPULog.sink`) that prints to stderr until something replaces it. The runtime installs this one
 * when it is created. Tags are `LynxWebGPU/<category>` (`LynxWebGPU/Canvas`, `LynxWebGPU/Runtime`,
 * …) — logcat's tag filter takes no wildcard, so filter with `adb logcat | grep LynxWebGPU/`.
 */
internal object WGPUAndroidLog {
    @Volatile
    private var installed = false

    fun install() {
        if (installed) return
        installed = true
        WGPULog.sink = { level, category, message ->
            val priority = when (level) {
                WGPULog.Level.Info -> Log.INFO
                WGPULog.Level.Warning -> Log.WARN
                WGPULog.Level.Error -> Log.ERROR
            }
            Log.println(priority, "LynxWebGPU/$category", message)
        }
    }
}
