import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// The conformance suite for the command stream contract — the Kotlin counterpart of iOS's
// `LynxWebGPUConformance`.
//
// **A library, not a test source set**, for the same reason as on iOS: what it judges is "does this
// runtime keep the contract?", so a runtime built outside this repository has to be able to run the
// very same checks. It depends only on the contract (`LynxWebGPUCore`) — a check that looks inside a
// backend cannot be written here, because the backend is not on this module's classpath.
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
    api(project(":LynxWebGPUCore"))
}
