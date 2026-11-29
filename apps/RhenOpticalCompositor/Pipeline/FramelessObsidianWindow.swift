import SwiftUI
#if os(macOS)
import AppKit

/// Configures the hosting macOS AppKit `NSWindow` into a full-bleed, borderless-chrome OLED Obsidian instrument frame.
public struct FramelessObsidianWindowConfigurator: NSViewRepresentable {
    public var onToggleCommandPalette: () -> Void

    public init(onToggleCommandPalette: @escaping () -> Void) {
        self.onToggleCommandPalette = onToggleCommandPalette
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(onToggleCommandPalette: onToggleCommandPalette)
    }

    public func makeNSView(context: Context) -> NSView {
        let view = NSView(frame: .zero)
        DispatchQueue.main.async {
            guard let window = view.window else { return }
            window.title = "RHENIUM v1.0"
            window.titleVisibility = .hidden
            window.titlebarAppearsTransparent = true
            window.styleMask.insert(.fullSizeContentView)
            window.isOpaque = true
            window.backgroundColor = NSColor(calibratedRed: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
            window.hasShadow = true
            window.isMovableByWindowBackground = false
            if window.frame.width < 1280 || window.frame.height < 800 {
                window.setContentSize(NSSize(width: 1520, height: 940))
                window.center()
            }
            context.coordinator.installKeyMonitorIfNeeded()
        }
        return view
    }

    public func updateNSView(_ nsView: NSView, context: Context) {
        context.coordinator.onToggleCommandPalette = onToggleCommandPalette
    }

    @MainActor
    public final class Coordinator {
        var onToggleCommandPalette: () -> Void
        private var keyMonitorInstalled = false

        init(onToggleCommandPalette: @escaping () -> Void) {
            self.onToggleCommandPalette = onToggleCommandPalette
        }

        func installKeyMonitorIfNeeded() {
            guard !keyMonitorInstalled else { return }
            keyMonitorInstalled = true
            NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                if event.modifierFlags.contains(.command),
                   event.charactersIgnoringModifiers?.lowercased() == "k" {
                    self?.onToggleCommandPalette()
                    return nil
                }
                return event
            }
        }
    }
}
#else
public struct FramelessObsidianWindowConfigurator: View {
    public init(onToggleCommandPalette: @escaping () -> Void) {}
    public var body: some View { EmptyView() }
}
#endif
