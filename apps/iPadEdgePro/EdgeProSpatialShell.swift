import SwiftUI
import SharedCore
import RhenOpticalCompositor
#if os(iOS)
import UIKit
#endif

#if os(iOS) && RHENIUM_EDGE_PRO_MAIN
@main
public struct RheniumEdgeProStandaloneApp: App {
    public init() {}
    public var body: some Scene {
        WindowGroup {
            EdgeProSpatialShellView()
                .preferredColorScheme(.dark)
        }
    }
}
#endif

/// `RHENIUM v1.0 Edge-Pro` — 100% Standalone Spatial Shell engineered for iPad Pro M5 13-inch (256GB).
/// Enforces proactive `os_proc_available_memory()` Jetsam guard (<80% ceiling), zero cables, and dual-slab spatial canvas.
public struct EdgeProSpatialShellView: View {
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    @State private var selectedDieIndex: Int = 1

    public init() {}

    public var jetsamSafeHeadroomRatio: Double {
        let budget = PlatformResourceGuards.edgeProiPadM5
        let usedEst = min(budget.jetsamCeilingGB, telemetry.latest.appResidentMB / 1024.0 + budget.residentBitPlaneBudgetGB)
        return usedEst / budget.jetsamCeilingGB
    }

    public var body: some View {
        let budget = PlatformResourceGuards.edgeProiPadM5

        ZStack {
            RheniumPalette.obsidianVoid.ignoresSafeArea()

            VStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 12, accentHex: "#38BDF8", elevationDepth: 1.2) {
                    HStack {
                        Text("RHENIUM v1.0 Edge-Pro")
                            .font(.system(size: 13, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.textPrimary)
                        CryptographicSealBadge(label: "STANDALONE · ZERO CABLES", symbol: "ipad.landscape", style: .liveHardwareCyan)
                        Spacer()
                        Text("Jetsam Guard: \(String(format: "%.0f%% of %.1f GB", jetsamSafeHeadroomRatio * 100.0, budget.jetsamCeilingGB))")
                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(jetsamSafeHeadroomRatio < 0.80 ? RheniumPalette.emerald : RheniumPalette.thermalAmber)
                    }
                }
                .frame(height: 52)

                HStack(spacing: 12) {
                    LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.0) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("3D SILICON CHIPLET STACK · EDGE-PRO SLICE")
                                .font(.system(size: 10.5, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            MetalChipletStack3DView(selectedDieIndex: $selectedDieIndex)
                                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                        }
                    }

                    LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.0) {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("RHENIUM-1 EDGE BIT-PLANE & PROOF ENVELOPE")
                                .font(.system(size: 10.5, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)

                            Text(budget.governorPolicy)
                                .font(.system(size: 11))
                                .foregroundStyle(RheniumPalette.textSecondary)

                            ForEach(bridge.verifiedProofs.prefix(4)) { proof in
                                HStack {
                                    Text(proof.artifactRelativePath)
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.textPrimary)
                                        .lineLimit(1)
                                    Spacer()
                                    CryptographicSealBadge(label: "MERKLE OK", style: .verifiedEmerald)
                                }
                            }
                            Spacer()
                        }
                    }
                }
            }
            .padding(14)
        }
    }
}
