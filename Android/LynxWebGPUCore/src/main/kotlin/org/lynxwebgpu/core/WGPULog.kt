package org.lynxwebgpu.core

/**
 * Shared logger for the library.
 *
 * Nothing logs from inside the frame loop — at 60fps even a single log line adds up until it can no
 * longer be ignored. Use these only on low-frequency paths: creation, teardown, errors.
 *
 * This module is plain JVM and cannot see `android.util.Log`, so output goes through a [sink] the
 * host installs (the Android library points it at Logcat when the runtime is created). Until then it
 * prints to stderr, which is what a host-JVM unit test wants.
 */
object WGPULog {
    const val subsystem = "org.lynxwebgpu"

    enum class Level { Info, Warning, Error }

    /** `(level, category, message)`. Called from any thread. */
    @Volatile
    var sink: (Level, String, String) -> Unit = { level, category, message ->
        System.err.println("[$subsystem/$category] ${level.name.lowercase()}: $message")
    }

    class Logger internal constructor(val category: String) {
        fun info(message: String) = sink(Level.Info, category, message)

        fun warning(message: String) = sink(Level.Warning, category, message)

        fun error(message: String) = sink(Level.Error, category, message)
    }

    val device = Logger("Device")
    val shader = Logger("Shader")
    val bridge = Logger("Bridge")
    val canvas = Logger("Canvas")
    val registry = Logger("Registry")

    /** Rare engine-level events — the self-pump giving up, and the like. Never on the frame path. */
    val runtime = Logger("Runtime")
}
