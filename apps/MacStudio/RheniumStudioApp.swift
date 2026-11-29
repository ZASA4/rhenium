import SwiftUI
import SharedCore
import RhenOpticalCompositor
#if os(macOS)
import AppKit
#endif

@main
public struct RheniumStudioApp: App {
    public init() {
        #if os(macOS)
        NSApplication.shared.setActivationPolicy(.regular)
        #endif
    }

    public var body: some Scene {
        WindowGroup("RHENIUM v1.0") {
            SpatialStudioShell()
                .frame(minWidth: 1240, minHeight: 780)
        }
        #if os(macOS)
        .windowStyle(.hiddenTitleBar)
        #endif
    }
}
