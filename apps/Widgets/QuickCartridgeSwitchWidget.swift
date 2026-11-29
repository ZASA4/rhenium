import SwiftUI
import WidgetKit
import AppIntents
import SharedCore
import RhenOpticalCompositor

public struct ToggleCartridgeMountIntent: AppIntent {
    public static let title: LocalizedStringResource = "Toggle .rhen-cart Mount"
    @Parameter(title: "Cartridge ID")
    public var cartridgeID: String

    public init() { self.cartridgeID = "cart.metal_optics" }
    public init(cartridgeID: String) { self.cartridgeID = cartridgeID }

    @MainActor
    public func perform() async throws -> some IntentResult {
        RheniumEngineBridge.shared.toggleCartridgeMount(id: cartridgeID)
        return .result()
    }
}

public struct CartridgeSwitchEntry: TimelineEntry {
    public let date: Date
    public let mountedCount: Int
}

public struct CartridgeSwitchProvider: TimelineProvider {
    public init() {}
    public func placeholder(in context: Context) -> CartridgeSwitchEntry {
        CartridgeSwitchEntry(date: Date(), mountedCount: 3)
    }
    public func getSnapshot(in context: Context, completion: @escaping (CartridgeSwitchEntry) -> Void) {
        completion(CartridgeSwitchEntry(date: Date(), mountedCount: 3))
    }
    public func getTimeline(in context: Context, completion: @escaping (Timeline<CartridgeSwitchEntry>) -> Void) {
        let next = Calendar.current.date(byAdding: .minute, value: 15, to: Date()) ?? Date()
        completion(Timeline(entries: [CartridgeSwitchEntry(date: Date(), mountedCount: 3)], policy: .after(next)))
    }
}

public struct QuickCartridgeSwitchCardView: View {
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    public let previewSize: RheniumWidgetPreviewSize

    public init(previewSize: RheniumWidgetPreviewSize = .medium) {
        self.previewSize = previewSize
    }

    public var body: some View {
        let visibleCount = (previewSize == .large) ? 4 : (previewSize == .medium ? 2 : 1)

        LiquidGlassSlab(outerRadius: 22, padding: 13, accentHex: "#76B900", elevationDepth: 1.2) {
            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Image(systemName: "cube.transparent.fill")
                        .foregroundStyle(RheniumPalette.emerald)
                    Text("RHENIUM-1 CARTRIDGES")
                        .font(.system(size: 10, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Text("\(bridge.cartridges.filter(\.isMounted).count) ACTIVE")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                }

                ForEach(bridge.cartridges.prefix(visibleCount)) { cart in
                    HStack {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(cart.title)
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(RheniumPalette.textPrimary)
                                .lineLimit(1)
                            Text(cart.isMathematicallyUnlearned ? "UNLEARNED (0.0 MB)" : String(format: "%.1f MB · %@", cart.sizeMB, cart.sector))
                                .font(.system(size: 8.5, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textSecondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        Button {
                            bridge.toggleCartridgeMount(id: cart.id)
                        } label: {
                            Text(cart.isMathematicallyUnlearned ? "ZEROED" : (cart.isMounted ? "MOUNTED" : "MOUNT"))
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background((cart.isMounted ? RheniumPalette.emerald : RheniumPalette.titaniumElev2))
                                .foregroundStyle(cart.isMounted ? Color.black : RheniumPalette.textSecondary)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        }
                        .buttonStyle(.plain)
                        .disabled(cart.isMathematicallyUnlearned)
                    }
                    .padding(6)
                    .background(RheniumPalette.titaniumElev1.opacity(0.75))
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }

                if previewSize == .large {
                    Spacer()
                }
            }
        }
    }
}

public struct QuickCartridgeSwitchWidget: Widget {
    public let kind: String = "com.rhenium.v1.quick-cartridge-switch"
    public init() {}

    public var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: CartridgeSwitchProvider()) { _ in
            QuickCartridgeSwitchCardView(previewSize: .medium)
        }
        .configurationDisplayName("RHENIUM v1.0 · Quick Cartridge Switch")
        .description("1-click mounting of ~25MB isolated .rhen-cart domain cartridges.")
        .supportedFamilies([.systemSmall, .systemMedium, .systemLarge])
    }
}
