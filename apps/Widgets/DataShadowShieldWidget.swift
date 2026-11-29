import SwiftUI
import WidgetKit
import AppIntents
import SharedCore
import RhenOpticalCompositor

public struct RunDataShadowReemergenceIntent: AppIntent {
    public static let title: LocalizedStringResource = "Run Data Shadow Re-emergence Probe"
    public init() {}
    @MainActor
    public func perform() async throws -> some IntentResult {
        RheniumEngineBridge.shared.runCacheMemoryReemergenceTest()
        return .result()
    }
}

public struct DataShadowEntry: TimelineEntry {
    public let date: Date
    public let verifiedDeletedCount: Int
    public let notFoundCount: Int
    public let unverifiableCount: Int
}

public struct DataShadowProvider: TimelineProvider {
    public init() {}
    public func placeholder(in context: Context) -> DataShadowEntry {
        DataShadowEntry(date: Date(), verifiedDeletedCount: 3, notFoundCount: 3, unverifiableCount: 2)
    }
    public func getSnapshot(in context: Context, completion: @escaping (DataShadowEntry) -> Void) {
        let findings = RheniumEngineBridge.scanDataShadowStores(root: RheniumWorkspaceLocator.resolveRootURL())
        completion(makeEntry(from: findings))
    }
    public func getTimeline(in context: Context, completion: @escaping (Timeline<DataShadowEntry>) -> Void) {
        let findings = RheniumEngineBridge.scanDataShadowStores(root: RheniumWorkspaceLocator.resolveRootURL())
        let next = Calendar.current.date(byAdding: .minute, value: 15, to: Date()) ?? Date()
        completion(Timeline(entries: [makeEntry(from: findings)], policy: .after(next)))
    }
    private func makeEntry(from list: [DataShadowStoreFinding]) -> DataShadowEntry {
        DataShadowEntry(
            date: Date(),
            verifiedDeletedCount: list.filter { $0.deletionVerdict == "VERIFIED_DELETED" }.count,
            notFoundCount: list.filter { $0.deletionVerdict == "NOT_FOUND" }.count,
            unverifiableCount: list.filter { $0.deletionVerdict == "UNVERIFIABLE" }.count
        )
    }
}

public struct DataShadowShieldCardView: View {
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    public let previewSize: RheniumWidgetPreviewSize

    public init(previewSize: RheniumWidgetPreviewSize = .medium) {
        self.previewSize = previewSize
    }

    public var body: some View {
        let vDel = bridge.dataShadowFindings.filter { $0.deletionVerdict == "VERIFIED_DELETED" }.count
        let nFnd = bridge.dataShadowFindings.filter { $0.deletionVerdict == "NOT_FOUND" }.count
        let unv  = bridge.dataShadowFindings.filter { $0.deletionVerdict == "UNVERIFIABLE" }.count

        LiquidGlassSlab(outerRadius: 22, padding: 13, accentHex: "#EF4444", elevationDepth: 1.2) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: "shield.lefthalf.filled.badge.checkmark")
                        .foregroundStyle(RheniumPalette.emerald)
                    Text("DATA SHADOW SHIELD")
                        .font(.system(size: 10, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Text("8 STORES")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                }

                HStack(spacing: 8) {
                    verdictCounter(count: vDel, label: "DELETED", color: RheniumPalette.emerald)
                    if previewSize != .small {
                        verdictCounter(count: nFnd, label: "NOT_FOUND", color: RheniumPalette.cryoCyan)
                        verdictCounter(count: unv, label: "UNVERIF.", color: RheniumPalette.thermalAmber)
                    }
                }

                if previewSize == .large {
                    Divider().overlay(Color.white.opacity(0.12))
                    ForEach(bridge.dataShadowFindings.prefix(4)) { item in
                        HStack {
                            Text(item.storeName)
                                .font(.system(size: 9.5, weight: .medium))
                                .foregroundStyle(RheniumPalette.textPrimary)
                                .lineLimit(1)
                            Spacer()
                            CryptographicSealBadge.forDeletionVerdict(item.deletionVerdict)
                        }
                    }
                    Spacer()
                }

                Button {
                    bridge.runCacheMemoryReemergenceTest()
                } label: {
                    Text("RUN RE-EMERGENCE PROBE")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 5)
                        .background(RheniumPalette.emerald.opacity(0.20))
                        .foregroundStyle(RheniumPalette.emerald)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
    }

    private func verdictCounter(count: Int, label: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(count)")
                .font(.system(size: 17, weight: .black, design: .monospaced))
                .foregroundStyle(color)
            Text(label)
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .foregroundStyle(RheniumPalette.textSecondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(7)
        .background(RheniumPalette.titaniumElev2.opacity(0.75))
        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
    }
}

public struct DataShadowShieldWidget: Widget {
    public let kind: String = "com.rhenium.v1.data-shadow-shield"
    public init() {}

    public var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: DataShadowProvider()) { _ in
            DataShadowShieldCardView(previewSize: .medium)
        }
        .configurationDisplayName("RHENIUM v1.0 · Data Shadow Shield")
        .description("Monitors ZeroShadow 3-state cryptographic deletion and TaintWire reachability.")
        .supportedFamilies([.systemSmall, .systemMedium, .systemLarge])
    }
}
