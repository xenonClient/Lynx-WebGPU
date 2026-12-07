package org.lynxwebgpu.core

/**
 * The three possible outcomes of `popErrorScope`. JS uses this to decide whether to resolve or
 * reject the promise.
 */
sealed class WGPUPoppedErrorScope {
    /** The scope existed and caught nothing → resolve with `null`. */
    data object Clean : WGPUPoppedErrorScope()

    /** The scope caught an error → resolve with that error. */
    data class Captured(val error: WGPUError) : WGPUPoppedErrorScope()

    /**
     * No matching `push` → **reject** with `OperationError`, as the spec requires.
     * This failure is not a GPUError, so no error object is created — a GPUError the spec never
     * defined must not leak into the app's global handler or telemetry.
     */
    data object Unmatched : WGPUPoppedErrorScope()

    /**
     * Serialized form returned to JS (one element of the batch result's `errorScopes` array).
     *
     * `null` is the clean scope's slot — iOS puts an `NSNull` there, and both reach JS as `null`.
     */
    val payload: Any?
        get() = when (this) {
            Clean -> null
            is Captured -> error.payload
            Unmatched -> mapOf("rejected" to true)
        }
}

/**
 * Stack of open error scopes (`GPUDevice.pushErrorScope`/`popErrorScope`).
 *
 * This is **backend-independent wire policy**, which is why it lives here in Core — every runtime
 * has to catch by the same rules and answer in the same shape to pass the conformance check
 * (`error-scope-capture`). All of the rules come from the spec:
 *
 * - **Scopes outlive a batch** — in WebGPU an error scope is device state, and any number of
 *   `submit`s may fall between `push` and `pop`. A runtime must keep this stack outside batch
 *   lifetime.
 * - The **innermost matching** scope catches the error (`WGPUErrorFilter.captures`).
 * - A scope returns **the first error it caught**, and only that one.
 * - A caught error is not included in the batch result's `errors` — otherwise the app's global
 *   handler (`device.onError`) would report an error it already agreed to handle.
 *
 * The Kotlin counterpart of iOS's `WGPUErrorScopeStack`. That one is a struct with `mutating`
 * methods; this is a mutable class its owner holds and changes in place. It is **not synchronized**
 * — whoever owns it serializes access.
 */
class WGPUErrorScopeStack {
    private class Scope(val filter: WGPUErrorFilter?) {
        var captured: WGPUError? = null
    }

    private val scopes = ArrayList<Scope>()

    /** Number of open scopes (innermost last). */
    val depth: Int get() = scopes.size

    /**
     * Opens a scope.
     *
     * A null `filter` is a **placeholder that catches nothing** — it exists so the stack depth stays
     * correct even when filter parsing failed. Skip the push and a later pop takes the enclosing
     * scope instead, so the app believes it is reading the inner region's result when it is in fact
     * reading the outer one's.
     */
    fun push(filter: WGPUErrorFilter?) {
        scopes.add(Scope(filter))
    }

    /** Closes the innermost scope and returns its result. An empty stack yields `Unmatched`. */
    fun pop(): WGPUPoppedErrorScope {
        if (scopes.isEmpty()) return WGPUPoppedErrorScope.Unmatched
        val scope = scopes.removeAt(scopes.lastIndex)
        return scope.captured?.let { WGPUPoppedErrorScope.Captured(it) } ?: WGPUPoppedErrorScope.Clean
    }

    /**
     * Files an error with the innermost matching scope.
     *
     * Returns true if it was caught — the caller then keeps that error out of the batch `errors`.
     * False means the caller reports it in the batch result.
     */
    fun capture(error: WGPUError): Boolean {
        for (index in scopes.indices.reversed()) {
            val scope = scopes[index]
            if (scope.filter?.captures(error.kind) != true) continue
            if (scope.captured == null) scope.captured = error
            return true
        }
        return false
    }

    /**
     * Discards open scopes along with the device (`GPUDevice.destroy`) — leaving them behind means
     * the next page's errors get caught by a dead scope and reported nowhere.
     */
    fun discardAll() {
        scopes.clear()
    }
}
