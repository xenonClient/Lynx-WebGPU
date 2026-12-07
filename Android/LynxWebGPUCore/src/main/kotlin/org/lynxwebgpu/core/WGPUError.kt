package org.lynxwebgpu.core

/**
 * Why a WebGPU call failed.
 *
 * WebGPU is a **safe API** — bad arguments return an error instead of killing the process. This
 * library keeps the same contract: every failure raised while interpreting commands is collected as
 * a `WGPUError` and returned to JS as an array; nothing crashes natively.
 *
 * It is thrown, so it is an `Exception` — but a **stackless** one. A bundle that feeds a bad
 * descriptor every frame raises one of these per frame, and filling in a stack trace each time is
 * the expensive part of a JVM exception. The command-stream `path` is the trace that matters here.
 *
 * The Kotlin counterpart of iOS's `WGPUError` (`iOS/Sources/LynxWebGPUCore/WGPUError.swift`).
 */
class WGPUError(
    val kind: Kind,
    override val message: String,
    /** Position within the command stream (`commands[3].vertex.buffers[0].format`). A debugging clue. */
    val path: String? = null,
    /**
     * Line number in the shader source (1-based). Present on shader errors only.
     *
     * It also appears in the message text, but an editor can only jump to that line if the value is
     * available **as a number** (`getCompilationInfo()`'s `lineNum` passes it straight through).
     */
    val line: Long? = null,
) : Exception(message, null, false, false) {

    /** Classification matching the WebGPU `GPUError` family. `rawValue` is the wire spelling. */
    enum class Kind(val rawValue: String) {
        /** Bad argument or state (WebGPU `GPUValidationError`). Usually a caller-side bug. */
        Validation("validation"),

        /** Resource creation failed (WebGPU `GPUOutOfMemoryError`). */
        OutOfMemory("out-of-memory"),

        /** A WebGPU feature this implementation does not support yet. The request is valid per spec. */
        Unsupported("unsupported"),

        /** Internal backend error (the GPU API, shader compilation). */
        Backend("backend"),
    }

    val description: String
        get() = if (path.isNullOrEmpty()) "[${kind.rawValue}] $message" else "[${kind.rawValue}] $path: $message"

    /** Serialized form returned to JS (`docs/COMMAND-STREAM.md` §2-1). */
    val payload: Map<String, Any?>
        get() {
            val result = LinkedHashMap<String, Any?>(4)
            result["kind"] = kind.rawValue
            result["message"] = message
            if (!path.isNullOrEmpty()) result["path"] = path
            if (line != null) result["line"] = line
            return result
        }

    /** The same error with a path attached — a no-op when it already carries one. */
    fun at(path: String?): WGPUError =
        if (!this.path.isNullOrEmpty() || path.isNullOrEmpty()) this else WGPUError(kind, message, path, line)

    override fun toString(): String = description

    override fun equals(other: Any?): Boolean =
        other is WGPUError && kind == other.kind && message == other.message &&
            path == other.path && line == other.line

    override fun hashCode(): Int {
        var result = kind.hashCode()
        result = 31 * result + message.hashCode()
        result = 31 * result + (path?.hashCode() ?: 0)
        result = 31 * result + (line?.hashCode() ?: 0)
        return result
    }

    companion object {
        fun validation(message: String, path: String? = null) = WGPUError(Kind.Validation, message, path)

        fun unsupported(message: String, path: String? = null) = WGPUError(Kind.Unsupported, message, path)

        fun backend(message: String, path: String? = null) = WGPUError(Kind.Backend, message, path)

        fun outOfMemory(message: String, path: String? = null) = WGPUError(Kind.OutOfMemory, message, path)
    }
}

/**
 * The filter accepted by `device.pushErrorScope(filter)` (`GPUErrorFilter`).
 *
 * The spec defines only three, while this implementation classifies errors four ways. Where the two
 * extras land is decided by **what a JS author would see in a browser**:
 *
 * - `unsupported` means "valid per spec, but this implementation doesn't do it yet". Running the same
 *   code in a browser, that call is valid, so it either raises nothing or raises a validation error.
 *   Hence the `validation` scope catches it — if it didn't, there would be no way to react.
 * - `backend` (the GPU API or shader compilation failing) is a valid call that failed for system-side
 *   reasons, which is exactly the spec's `internal`.
 */
enum class WGPUErrorFilter(override val rawValue: String) : WGPUWireEnum {
    Validation("validation"),
    OutOfMemory("out-of-memory"),
    Internal("internal");

    fun captures(kind: WGPUError.Kind): Boolean = when (this) {
        Validation -> kind == WGPUError.Kind.Validation || kind == WGPUError.Kind.Unsupported
        OutOfMemory -> kind == WGPUError.Kind.OutOfMemory
        Internal -> kind == WGPUError.Kind.Backend
    }
}

/**
 * An enum whose constants are carried on the wire as **the spec's own spelling** (`"rgba8unorm"`,
 * `"triangle-list"`). Changing a `rawValue` breaks JS code, on every platform at once.
 *
 * Kotlin constant names are the Swift case names with the first letter capitalized
 * (`.rgba8unorm` → `Rgba8unorm`, `.triangleList` → `TriangleList`), so the two sides can be read
 * against each other.
 */
interface WGPUWireEnum {
    val rawValue: String
}
