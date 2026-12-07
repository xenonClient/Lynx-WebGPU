package org.lynxwebgpu.core

/**
 * Canvas report carried in the batch result's `canvases` — the pixel size of every surface that
 * handed out a drawable this batch.
 */
data class WGPUCanvasReport(val width: Long, val height: Long)

/**
 * Assembles one `execute` batch's response — `{ok, commandCount, objects, errors, canvases,
 * errorScopes}`.
 *
 * The key spelling and the omission rules are **wire contract** (`docs/COMMAND-STREAM.md` §2).
 * Rebuilding this shape by hand in each backend goes wrong on a single misspelling, so every
 * runtime assembles it through this type — the conformance check (`error-accumulation`) judges
 * exactly this shape.
 *
 * The Kotlin counterpart of iOS's `WGPUBatchResult`. Everything in [payload] is a `Map`, a `List`,
 * a `String`, a `Boolean`, a `Long` or `null` — no type of this module leaks into the response.
 */
class WGPUBatchResult(
    var commandCount: Long,
    /** Live native object count — lets JS watch for a missing destroy (registry growth). */
    var liveObjectCount: Long,
    /** Errors no scope caught (`WGPUErrorScopeStack.capture` returned false). */
    var errors: List<WGPUError> = emptyList(),
    var canvases: Map<String, WGPUCanvasReport> = emptyMap(),
    /** Results of scopes popped this batch, in pop order — matched 1:1 with the JS promise order. */
    var poppedScopes: List<WGPUPoppedErrorScope> = emptyList(),
) {
    /**
     * The shape that goes back to JS.
     *
     * `ok`/`commandCount`/`objects` are always present; `errors`/`canvases`/`errorScopes` ride
     * along **only when non-empty** — the omission is part of the contract too.
     */
    val payload: Map<String, Any?>
        get() {
            val result = LinkedHashMap<String, Any?>(8)
            result["ok"] = errors.isEmpty()
            result["commandCount"] = commandCount
            result["objects"] = liveObjectCount
            if (errors.isNotEmpty()) {
                result["errors"] = errors.map { it.payload }
            }
            if (canvases.isNotEmpty()) {
                result["canvases"] = canvases.mapValues { (_, report) ->
                    mapOf<String, Any?>("width" to report.width, "height" to report.height)
                }
            }
            if (poppedScopes.isNotEmpty()) {
                // A clean scope's slot is a null **element** — it must stay in the list, or every
                // later result shifts onto the wrong JS promise.
                result["errorScopes"] = poppedScopes.map { it.payload }
            }
            return result
        }

    companion object {
        /**
         * A top-level failure that never made it into the batch — no `commands` array in the payload,
         * and the like. No command was seen, so batch-result keys such as `commandCount` are omitted.
         */
        fun failure(errors: List<WGPUError>): Map<String, Any?> =
            mapOf("ok" to false, "errors" to errors.map { it.payload })
    }
}
