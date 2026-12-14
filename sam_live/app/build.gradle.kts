plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.tinyml.samlive"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.tinyml.samlive"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }     // the phone is arm64 only; keeps the APK small
    }

    // the .tflite models are read straight from the APK, so they must not be compressed
    androidResources {
        noCompress += listOf("tflite", "f32", "bin", "onnx")
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true      // QNN loads its DSP skeleton files by path from the native library directory
            excludes += listOf("**/libQnnHtpV68*", "**/libQnnHtpV69*", "**/libQnnHtpV73*", "**/libQnnHtpV75*", "**/libQnnHtpV81*", "**/libQnnDsp*", "**/libQnnGpu*")   // this phone is a Hexagon V79
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)
    implementation(libs.litert)
    implementation(libs.litert.gpu)
    implementation(files("../../android/ort_qnn/ort_qnn.aar"))     // ONNX Runtime with the QNN (Hexagon NPU) execution provider
    implementation(files("../../android/qnn_rt/qnn.aar"))          // the QNN runtime libraries
}

// LiteRT 2.3.x is compiled with Kotlin 2.4 metadata, the Kotlin built into AGP 9.5 is 2.2: allow reading it
kotlin {
    compilerOptions {
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}
