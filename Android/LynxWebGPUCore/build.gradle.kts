import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// The command stream's contract and the engine — the Kotlin counterpart of iOS's `LynxWebGPUCore`.
//
// **A plain JVM module on purpose.** Nothing in here may import `android.*` or `androidx.webgpu.*`:
// decoding, wire policy and the engine have to stay testable on the host JVM in seconds, with no
// emulator (the same rule as "Core is Metal-free" on iOS). The module boundary is what enforces it —
// those packages are simply not on this module's classpath.
plugins {
    alias(libs.plugins.kotlin.jvm)
    // Published to Maven Central. Coordinates: gradle.properties (root = shared, module = artifact id).
    alias(libs.plugins.maven.publish)
}

java {
    sourceCompatibility = JavaVersion.VERSION_11
    targetCompatibility = JavaVersion.VERSION_11
}

kotlin {
    compilerOptions {
        jvmTarget = JvmTarget.JVM_11
    }
}

dependencies {
    testImplementation(libs.junit)
}
