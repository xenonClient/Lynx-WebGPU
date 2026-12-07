package org.lynxwebgpu.conformance

import org.lynxwebgpu.core.WebGPURuntime

/**
 * The **conformance suite** for the command stream contract.
 *
 * ## Why a library (rather than a test source set)
 *
 * What this suite judges is not "is this repository's implementation correct?" but **"does this
 * runtime keep the contract?"** So it is not tied to JUnit — a test source set cannot be consumed
 * by another module. As a library, a runtime built outside this repository (an implementation on
 * top of [Dawn](https://github.com/google/dawn), say) can run **the very same suite** and prove itself:
 *
 * ```kotlin
 * val outcomes = WebGPUConformance.run(DawnWebGPURuntime())
 * for (outcome in outcomes.filter { it.status == WebGPUConformance.Status.Failed }) {
 *     println("${outcome.name} ${outcome.detail}")
 * }
 * ```
 *
 * Every check uses **only the command stream, `readCanvasPixels`, `readBuffer` and `adapterInfo`**.
 * A check that inspects backend internals cannot come in here — it would not run on another runtime.
 * Backend internals are covered separately by that backend's own tests.
 *
 * The contract itself lives in `docs/COMMAND-STREAM.md`.
 *
 * The Kotlin counterpart of iOS's `WebGPUConformance`
 * (`iOS/Sources/LynxWebGPUConformance/WebGPUConformance.swift`). **The checks are the same checks**:
 * names, order, commands, shaders, expected pixels and expected errors are carried over unchanged,
 * so that "both platforms pass the suite" means both keep the same contract. The check list itself
 * ([checks]) and the individual checks are extension properties declared in `Checks.kt` and
 * `LifecycleChecks.kt`, the way iOS spreads them over extensions.
 */
object WebGPUConformance {

    /** One check. */
    class Check(
        /** The place in the command stream contract this check looks at. */
        val name: String,
        /** Skipped on an adapter that does not advertise this feature (a name from `adapter.features`). */
        val requiresFeature: String? = null,
        val body: (ConformanceHarness) -> Unit,
    )

    /** `rawValue` is the spelling iOS's `Status` carries (`passed` / `failed` / `skipped`). */
    enum class Status(val rawValue: String) {
        Passed("passed"),
        Failed("failed"),
        Skipped("skipped"),
    }

    data class Outcome(
        val name: String,
        val status: Status,
        /** Why it failed or was skipped. An empty string when it passed. */
        val detail: String,
    )

    /**
     * Runs one runtime through the entire suite.
     *
     * **The runtime is reset for every check** (`reset()` plus reattaching the canvas) — so objects or
     * open error scopes left by one check cannot change the next one's result.
     *
     * A check fails by throwing: a [ConformanceFailure] for a contract violation, any other
     * `Exception` for a call that blew up. Both become a `Failed` outcome. A JVM `Error`
     * (`NotImplementedError`, `UnsatisfiedLinkError`, an `assert`) is not caught — it plays the part
     * of a trap on iOS, which ends the run there too.
     *
     * @param only when given, only checks with those names run (for debugging).
     */
    fun run(runtime: WebGPURuntime, only: Set<String>? = null): List<Outcome> =
        checks
            .filter { only?.contains(it.name) ?: true }
            .map { check ->
                try {
                    // iOS drops the harness when the check's scope ends, and its `deinit` detaches
                    // the canvas. `use` is that scope here.
                    ConformanceHarness(runtime).use { harness ->
                        val feature = check.requiresFeature
                        if (feature != null && !harness.advertises(feature)) {
                            Outcome(
                                name = check.name, status = Status.Skipped,
                                detail = "the adapter does not advertise '$feature'",
                            )
                        } else {
                            check.body(harness)
                            Outcome(name = check.name, status = Status.Passed, detail = "")
                        }
                    }
                } catch (failure: ConformanceFailure) {
                    Outcome(name = check.name, status = Status.Failed, detail = failure.message)
                } catch (error: Exception) {
                    Outcome(name = check.name, status = Status.Failed, detail = error.toString())
                }
            }

    /** A one-line summary — for logs and CI output. */
    fun summary(outcomes: List<Outcome>): String {
        val passed = outcomes.count { it.status == Status.Passed }
        val skipped = outcomes.count { it.status == Status.Skipped }
        val failed = outcomes.count { it.status == Status.Failed }
        return "conformance $passed/${outcomes.size} passed" +
            (if (skipped > 0) " · $skipped skipped" else "") +
            (if (failed > 0) " · $failed failed" else "")
    }
}
