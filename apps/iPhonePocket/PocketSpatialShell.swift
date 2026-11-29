import SwiftUI
import SharedCore
import RhenOpticalCompositor
#if os(iOS)
import UIKit
#endif

#if os(iOS) && RHENIUM_POCKET_MAIN
@main
public struct RheniumPocketStandaloneApp: App {
    public init() {}
    public var body: some Scene {
        WindowGroup {
            PocketSpatialShellView()
                .preferredColorScheme(.dark)
        }
    }
}
#endif

/// `RHENIUM v1.0 Pocket` — 100% Standalone Field Verifier & Skill Shell for iPhone 15 Pro Max (256GB).
/// Includes Dynamic-Island optical capsule, thermal frame-rate governor, WASM Skill Vault, and Zero-AI proof verifier.
public struct PocketSpatialShellView: View {
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var bridge = RheniumEngineBridge.shared

    public init() {}

    public var governedTargetHz: Int {
        telemetry.latest.thermalLevel >= 2 ? 60 : 120
    }

    public var body: some View {
        let budget = PlatformResourceGuards.pocketiPhone15ProMax

        ZStack {
            RheniumPalette.obsidianVoid.ignoresSafeArea()

            VStack(spacing: 12) {
                // Dynamic-Island style compact optical capsule
                HStack(spacing: 8) {
                    Circle().fill(RheniumPalette.emerald).frame(width: 7, height: 7)
                    Text("RHENIUM v1.0 Pocket")
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Text("\(governedTargetHz)Hz · \(telemetry.latest.thermalLabel)")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(RheniumPalette.titaniumElev2)
                .clipShape(Capsule())

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("ZERO-EXPERT WASM SKILL VAULT")
                                .font(.system(size: 10, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            CryptographicSealBadge(label: "0 EXPERTS", symbol: "bolt.fill", style: .verifiedEmerald)
                        }
                        ForEach(EngineeringEcosystemCatalog.crystallizedSkills) { skill in
                            HStack {
                                Text(skill.name)
                                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.textPrimary)
                                    .lineLimit(1)
                                Spacer()
                                Text(String(format: "%.1f µs", skill.deterministicLatencyUs))
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.cryoCyan)
                            }
                        }
                    }
                }

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("FIELD ZERO-AI PROOF VERIFIER (\(budget.hardwareTarget))")
                            .font(.system(size: 10, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.cryoCyan)
                        ForEach(bridge.verifiedProofs.prefix(3)) { proof in
                            HStack {
                                Text(proof.artifactRelativePath)
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.textPrimary)
                                    .lineLimit(1)
                                Spacer()
                                CryptographicSealBadge(
                                    label: proof.cryptographicIntegrityValid && proof.mathematicalCorrectnessValid ? "DUAL PASS" : "CHECK",
                                    style: .verifiedEmerald
                                )
                            }
                        }
                    }
                }
                Spacer()
            }
            .padding(14)
        }
    }
}
