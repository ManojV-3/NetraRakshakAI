package ai.netrarakshak.offline

import android.os.Bundle
import ai.netrarakshak.offline.bridge.NetraRakshakOfflinePlugin
import com.getcapacitor.BridgeActivity

class MainActivity : BridgeActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        registerPlugin(NetraRakshakOfflinePlugin::class.java)
        super.onCreate(savedInstanceState)
    }
}
