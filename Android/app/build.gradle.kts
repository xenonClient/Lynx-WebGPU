plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "org.lynxwebgpu.android.demo"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "org.lynxwebgpu.android.demo"
        minSdk = 30
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            optimization {
                enable = false
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        compose = true
    }

    // The demo ships **the same bundles and assets as the iOS demo** — the files `npm run sync` in
    // Demo/ writes into the iOS demo's Resources. They are read from there rather than copied, so the
    // two apps cannot drift apart (and 5MB of bundles is not committed twice).
    sourceSets {
        getByName("main") {
            assets.directories.add("../../iOS/Projects/WebGPUDemo/Resources")
        }
    }
}

dependencies {
    implementation(project(":LynxWebGPU"))
    // **The app picks its Lynx.** The library compiles against Lynx but does not bring it along
    // (`compileOnly` there), so these lines are the app's to write — and to change.
    implementation(libs.lynx)
    implementation(libs.lynx.jssdk)
    implementation(libs.lynx.trace)
    implementation(libs.lynx.primjs)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    testImplementation(libs.junit)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
    debugImplementation(libs.androidx.compose.ui.tooling)
}