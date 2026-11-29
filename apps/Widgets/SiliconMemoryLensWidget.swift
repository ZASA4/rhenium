import SwiftUI
import WidgetKit
import AppIntents
import SharedCore
import RhenOpticalCompositor

public enum RheniumWidgetPreviewSize: String, CaseIterable, Sendable {
    case small = "Small"
    case medium = "Medium"
    case large = "Large"

    public var frameSize: CGSize {
        switch self {
        case .small: return CGSize(width: 170, height: 170)
        case .medium: return CGSize(width: 356, height: 170)
        case .large: return CGSize(width: 356, height: 356)
        }
    }
}

public struct RefreshSiliconTelemetryIntent: AppIntent {
    public static let title: LocalizedStringResource = "Refresh Silicon Telemetry"
    public init() {}
    @MainActor
    public func perform() async throws -> some IntentResult {
        _ = SiliconTelemetryEngine.shared.sampleOnce()
        return .result()
    }
}

public struct SiliconMemoryEntry: TimelineEntry {
    public let date: Date
    public let snapshot: SiliconTelemetrySnapshot

    public init(date: Date, snapshot: SiliconTelemetrySnapshot) {
        self.date = date
        self.snapshot = snapshot
    }
}

public struct SiliconMemoryProvider: TimelineProvider {
    public init() {}
    public func placeholder(in context: Context) -> SiliconMemoryEntry {
        SiliconMemoryEntry(date: Date(), snapshot: SiliconTelemetryEngine.captureNow())
    }
    public func getSnapshot(in context: Context, completion: @escaping (SiliconMemoryEntry) -> Void) {
        completion(SiliconMemoryEntry(date: Date(), snapshot: SiliconTelemetryEngine.captureNow()))
    }
    public func getTimeline(in context: Context, completion: @escaping (Timeline<SiliconMemoryEntry>) -> Void) {
        let entry = SiliconMemoryEntry(date: Date(), snapshot: SiliconTelemetryEngine.captureNow())
        let next = Calendar.current.date(byAdding: .minute, value: 5, to: Date()) ?? Date()
        completion(Timeline(entries: [entry], policy: .after(next)))
    }
}

public struct SiliconMemoryLensCardView: View {
    public let snapshot: SiliconTelemetrySnapshot
    public let previewSize: RheniumWidgetPreviewSize

    public init(snapshot: SiliconTelemetrySnapshot, previewSize: RheniumWidgetPreviewSize = .medium) {
        self.snapshot = snapshot
        self.previewSize = previewSize
    }

    public var body: some View {
        LiquidGlassSlab(outerRadius: 22, padding: 13, accentHex: "#38BDF8", elevationDepth: 1.2) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: "memorychip.fill")
                        .foregroundStyle(RheniumPalette.cryoCyan)
                    Text("SILICON & UM LENS")
                        .font(.system(size: 10, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Text(snapshot.thermalLabel)
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(snapshot.thermalLevel == 0 ? RheniumPalette.emerald : RheniumPalette.thermalAmber)
                }

                Text(String(format: "%.2f / %.0f GB", snapshot.usedMemoryGB, snapshot.physicalMemoryGB))
                    .font(.system(size: previewSize == .small ? 15 : 19, weight: .black, design: .monospaced))
                    .foregroundStyle(RheniumPalette.textPrimary)
                    .monospacedDigit()

                GeometryReader { g in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(Color.white.opacity(0.10))
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(
                                LinearGradient(
                                    colors: [RheniumPalette.cryoCyan, RheniumPalette.emerald],
                                    startPoint: .leading,
                                    endPoint: .trailing
                                )
                            )
                            .frame(width: max(8, g.size.width * snapshot.memoryPressureRatio))
                    }
                }
                .frame(height: 7)

                if previewSize != .small {
                    HStack {
                        Text("ACT \(String(format: "%.1fG", snapshot.activeMemoryGB))")
                        Spacer()
                        Text("WIR \(String(format: "%.1fG", snapshot.wiredMemoryGB))")
                        Spacer()
                        Text("CMP \(String(format: "%.1fG", snapshot.compressedMemoryGB))")
                        Spacer()
                        Text("NVMe \(String(format: "%.0fG", snapshot.nvmeFreeGiB))")
                            .foregroundStyle(RheniumPalette.emerald)
                    }
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(RheniumPalette.textSecondary)
                    .monospacedDigit()
                }

                if previewSize == .large {
                    Divider().overlay(Color.white.opacity(0.12))
                    VStack(alignment: .leading, spacing: 6) {
                        Text("GPU: \(snapshot.deviceName) · Metal 3: \(snapshot.supportsMetal3 ? "YES" : "NO")")
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(RheniumPalette.cryoCyan)
                        Text("Max Working Set: \(String(format: "%.2f GB", snapshot.metalRecommendedGB))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(RheniumPalette.textSecondary)
                        Text("App Resident: \(String(format: "%.1f MB · %.0f FPS", snapshot.appResidentMB, snapshot.compositorFPS))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(RheniumPalette.emerald)
                    }
                    Spacer()
                }
            }
        }
    }
}

public struct SiliconMemoryLensWidget: Widget {
    public let kind: String = "com.rhenium.v1.silicon-memory-lens"
    public init() {}

    public var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: SiliconMemoryProvider()) { entry in
            SiliconMemoryLensCardView(snapshot: entry.snapshot, previewSize: .medium)
        }
        .configurationDisplayName("RHENIUM v1.0 · Silicon & Memory Lens")
        .description("Live Apple Silicon Unified Memory banks, Metal 3 working set, and NVMe telemetry.")
        .supportedFamilies([.systemSmall, .systemMedium, .systemLarge])
    }
}
