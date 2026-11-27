package org.lynxwebgpu.android.demo

import android.app.Application
import com.lynx.tasm.LynxEnv

class DemoApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        // Lynx loads its native libraries and global configuration here — once per process, before
        // the first LynxView is built.
        LynxEnv.inst().init(this, null, null, null, null)
    }
}
