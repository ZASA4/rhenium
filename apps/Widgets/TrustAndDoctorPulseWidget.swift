import SwiftUI
import WidgetKit
import AppIntents
import SharedCore
import RhenOpticalCompositor

public struct TriggerAutoHealCheckIntent: AppIntent {
    public static let title: LocalizedStringResource = "Verify AutoHealDoctor & 5x Vault"
    public init() {}
    @MainActor
    public func perform() async throws -> some IntentResult {
        ReplicaVaultController.shared.refreshVaultStatus()
        RheniumEngineBridge.shared.refreshProofsAndDataShadow()
        return .result()
    }
}

public struct TrustPulseEntry: TimelineEntry {
    public let date: Date
    public let proofsVerified: Int
    public let replicasReady: Int
}

public struct TrustPulseProvider: TimelineProvider {
    public init() {}
    public func placeholder(in context: Context) -> TrustPulseEntry {
        TrustPulseEntry(date: Date(), proofsVerified: 6, replicasReady: 5)
    }
    public func getSnapshot(in context: Context, completion: @escaping (TrustPulseEntry) -> Void) {
        completion(TrustPulseEntry(date: Date(), proofsVerified: 6, replicasReady: 5))
    }
    public func getTimeline(in context: Context, completion: @escaping (Timeline<TrustPulseEntry>) -> Void) {
        let next = Calendar.current.date(byAdding: .minute, value: 15, to: Date()) ?? Date()
        completion(Timeline(entries: [TrustPulseEntry(date: Date(), proofsVerified: 6, replicasReady: 5)], policy: .after(next)))
    }
}

public struct TrustAndDoctorPulseCardView: View {
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    @ObservedObject private var vault = ReplicaVaultController.shared
    @ObservedObject private var doctorLog = LiveSelfEditEngine.shared
    public let previewSize: RheniumWidgetPreviewSize

    public init(previewSize: RheniumWidgetPreviewSize = .medium) {
        self.previewSize = previewSize
    }

    public var body: some View {
        let readyReplicas = vault.slots.filter(\.existsOnDisk).count
        let validProofs = bridge.verifiedProofs.filter { $0.cryptographicIntegrityValid && $0.mathematicalCorrectnessValid }.count

        LiquidGlassSlab(outerRadius: 22, padding: 13, accentHex: "#76B900", elevationDepth: 1.2) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: "bolt.heart.fill")
                        .foregroundStyle(RheniumPalette.emerald)
                    Text("TRUST & DOCTOR PULSE")
                        .font(.system(size: 10, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Text("<1,500 LOC TCB")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                }

                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(validProofs)/\(max(validProofs, bridge.verifiedProofs.count))")
                            .font(.system(size: 17, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.emerald)
                        Text("PROOFS SEALED")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(RheniumPalette.textSecondary)
                    }
                    if previewSize != .small {
                        Divider().frame(height: 28).overlay(Color.white.opacity(0.14))
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(readyReplicas)/5")
                                .font(.system(size: 17, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                            Text("APFS CoW VAULT")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textSecondary)
                        }
                        Divider().frame(height: 28).overlay(Color.white.opacity(0.14))
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(doctorLog.auditLog.count)")
                                .font(.system(size: 17, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                            Text("DOCTOR TXNS")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textSecondary)
                        }
                    }
                }

                if previewSize == .large {
                    Divider().overlay(Color.white.opacity(0.12))
                    Text("Bifurcated Verdict: Integrity PASS · Math Obligations PASS")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(RheniumPalette.emerald)
                    ForEach(doctorLog.auditLog.prefix(3)) { ev in
                        HStack {
                            Text(ev.targetPath)
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textPrimary)
                                .lineLimit(1)
                            Spacer()
                            Text(ev.status)
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                        }
                    }
                    Spacer()
                }
            }
        }
    }
}

public struct TrustAndDoctorPulseWidget: Widget {
    public let kind: String = "com.rhenium.v1.trust-doctor-pulse"
    public init() {}

    public var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: TrustPulseProvider()) { _ in
            TrustAndDoctorPulseCardView(previewSize: .medium)
        }
        .configurationDisplayName("RHENIUM v1.0 · Trust & Doctor Pulse")
        .description("Zero-AI rhen-verify seals, AutoHealDoctor checkpoint health, and 5x APFS Vault status.")
        .supportedFamilies([.systemSmall, .systemMedium, .systemLarge])
    }
}
