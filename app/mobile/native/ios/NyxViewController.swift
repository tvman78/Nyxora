import Capacitor
import UIKit

/// Registers the app's own native plugin (NyxEngine) with the Capacitor bridge.
class NyxViewController: CAPBridgeViewController {
    override open func capacitorDidLoad() {
        bridge?.registerPluginInstance(NyxEnginePlugin())
    }
}
