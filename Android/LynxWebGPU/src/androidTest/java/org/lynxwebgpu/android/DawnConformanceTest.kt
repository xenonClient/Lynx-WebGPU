package org.lynxwebgpu.android

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.conformance.WebGPUConformance

/**
 * The conformance suite against the runtime this library ships — **the same 31 checks iOS runs on
 * its Metal and Dawn runtimes** (`iOS/Projects/WebGPUDemo/Tests`, `iOS/Projects/DawnCheck/Tests`).
 *
 * The suite itself (`LynxWebGPUConformance`) knows only the command stream contract; this file is
 * just the place where it meets a real device. Each outcome is logged under the tag
 * `WebGPUConformance`, so a failure can be read without the test report:
 *
 *     ./gradlew :LynxWebGPU:connectedDebugAndroidTest \
 *       -Pandroid.testInstrumentationRunnerArguments.class=org.lynxwebgpu.android.DawnConformanceTest
 *     adb logcat -d -s WebGPUConformance
 */
@RunWith(AndroidJUnit4::class)
class DawnConformanceTest {

    @Test
    fun theShippedRuntimeKeepsTheCommandStreamContract() {
        val runtime = LynxWebGPUContext()
        val outcomes = WebGPUConformance.run(runtime)

        for (outcome in outcomes) {
            Log.i("WebGPUConformance", "${outcome.status.name.lowercase().padEnd(7)} ${outcome.name}  ${outcome.detail}")
        }
        Log.i("WebGPUConformance", WebGPUConformance.summary(outcomes))

        assertEquals("the suite has 31 checks — a different count means one was lost in the port", 31, outcomes.size)
        val failed = outcomes.filter { it.status == WebGPUConformance.Status.Failed }
        assertTrue(
            "conformance failures:\n" + failed.joinToString("\n") { "  ${it.name}: ${it.detail}" },
            failed.isEmpty(),
        )
    }
}
