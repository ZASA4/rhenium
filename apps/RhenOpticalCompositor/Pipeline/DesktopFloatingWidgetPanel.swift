import SwiftUI
import SharedCore
#if os(macOS)
import AppKit

/// Genuine AppKit `NSPanel` floating Liquid-Glass desktop widget host staying crisp above the macOS desktop across Spaces.
@MainActor
public final class DesktopFloatingWidgetController: ObservableObject {
    public static let shared = DesktopFloatingWidgetController()

    @Published public private(set) var isFloatingVisible: Bool = false
    private var panel: NSPanel?

    public init() {}

    public func toggleFloatingPanel<Content: View>(@ViewBuilder content: @escaping () -> Content) {
        if isFloatingVisible {
            hideFloatingPanel()
        } else {
            showFloatingPanel(content: content)
        }
    }

    public func showFloatingPanel<Content: View>(@ViewBuilder content: @escaping () -> Content) {
        if panel == nil {
            let rect = NSRect(x: 90, y: 140, width: 410, height: 470)
            let p = NSPanel(
                contentRect: rect,
                styleMask: [.borderless, .nonactivatingPanel],
                backing: .buffered,
                defer: false
            )
            p.level = .floating
            p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            p.isOpaque = false
            p.backgroundColor = .clear
            p.hasShadow = true
            p.isMovableByWindowBackground = true
            p.hidesOnDeactivate = false
            self.panel = p
        }
        panel?.contentView = NSHostingView(rootView: content())
        panel?.orderFrontRegardless()
        isFloatingVisible = true
        StudioLayoutController.shared.state.showDesktopFloatingWidgets = true
        RK4MotionEngine.triggerLevelChangeHaptic()
    }

    public func hideFloatingPanel() {
        panel?.orderOut(nil)
        isFloatingVisible = false
        StudioLayoutController.shared.state.showDesktopFloatingWidgets = false
    }
}
#else
@MainActor
public final class DesktopFloatingWidgetController: ObservableObject {
    public static let shared = DesktopFloatingWidgetController()
    @Published public private(set) var isFloatingVisible: Bool = false
    public init() {}
    public func toggleFloatingPanel<Content: View>(@ViewBuilder content: @escaping () -> Content) {}
    public func showFloatingPanel<Content: View>(@ViewBuilder content: @escaping () -> Content) {}
    public func hideFloatingPanel() {}
}
#endif
