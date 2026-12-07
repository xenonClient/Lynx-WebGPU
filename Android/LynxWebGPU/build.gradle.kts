plugins {
    alias(libs.plugins.android.library)
    // Published to Maven Central. Coordinates: gradle.properties (root = shared, module = artifact id).
    alias(libs.plugins.maven.publish)
}

android {
    namespace = "org.lynxwebgpu.android"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        minSdk = 30

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

kotlin {
    compilerOptions {
        // Dawn toggles and a few descriptor fields are still marked experimental in androidx.webgpu.
        optIn.add("androidx.webgpu.ExperimentalWebGpuApi")
    }
}

dependencies {
    // The contract (decoding, wire policy, engine). `api` because the runtime interface an app
    // injects and the error/asset types it touches live there.
    api(project(":LynxWebGPUCore"))

    // The GPU backend — Dawn through Google's Kotlin bindings (the same webgpu.h surface iOS's
    // DawnBackend calls).
    implementation(libs.androidx.webgpu)

    // **compileOnly: the app picks its Lynx.** This library compiles against Lynx but does not
    // bring it along, so the version and the distribution stay the app's decision — the same rule
    // as iOS, where the package does not depend on the Lynx SDK at all
    // (docs/LYNX-INTEGRATION.md §1). An app that forgets its own Lynx dependency fails at runtime
    // with NoClassDefFoundError on the first bridge class.
    compileOnly(libs.lynx)

    testImplementation(libs.junit)
    // The contract's own judge, run against the shipped runtime on a device (docs/TESTING.md).
    androidTestImplementation(project(":LynxWebGPUConformance"))
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}
