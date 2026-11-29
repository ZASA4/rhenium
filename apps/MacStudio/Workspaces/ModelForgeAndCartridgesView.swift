import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 3: `RHENIUM-1` Model Family Forge (`Core/Reason/Code/Edge/Router`),
/// `.rhen-cart` (~25MB) Isolated Rack with 1-Click Provable Mathematical Unlearning Delete, and Crystallized WASM Skill Vault.
public struct ModelForgeAndCartridgesView: View {
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedModelID: String = "mdl.core"
    @State private var outlierPermille: Double = 10.0

    public init() {}

    public var body: some View {
        VStack(spacing: 12) {
            // Top: RHENIUM-1 Model Family & Bit-Plane Packer Spec
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("RHENIUM-1 SOVEREIGN MODEL FAMILY FORGE ($0 LOCAL MLX)", "مسبك عائلة نماذج رينيوم-١ السيادي المحلي"),
                            systemImage: "cube.transparent.fill"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                        Spacer()
                        CryptographicSealBadge(label: "APACHE 2.0 LINEAGE · BLOCK 5 BLUEPRINT", style: .liveHardwareCyan)
                    }

                    HStack(spacing: 8) {
                        ForEach(EngineeringEcosystemCatalog.rhenium1ModelFamily) { member in
                            let isSel = (member.id == selectedModelID)
                            Button {
                                selectedModelID = member.id
                            } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(member.variantName)
                                        .font(.system(size: 11, weight: .black, design: .monospaced))
                                        .foregroundStyle(isSel ? Color.black : RheniumPalette.emerald)
                                    Text(member.activeParams)
                                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                        .foregroundStyle(isSel ? Color.black.opacity(0.85) : RheniumPalette.textPrimary)
                                    Text(String(format: "Resident .rhen: %.2f GB", member.bitPlaneFootprintGB))
                                        .font(.system(size: 9, design: .monospaced))
                                        .foregroundStyle(isSel ? Color.black.opacity(0.75) : RheniumPalette.cryoCyan)
                                    Text(member.roleSummary)
                                        .font(.system(size: 9))
                                        .foregroundStyle(isSel ? Color.black.opacity(0.8) : RheniumPalette.textSecondary)
                                        .lineLimit(3)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(10)
                                .background(isSel ? RheniumPalette.emerald : RheniumPalette.titaniumElev1.opacity(0.88))
                                .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    HStack(spacing: 16) {
                        Text("16KB Alignment Check (0x4000): \(bridge.is16KBPageAligned(16384) ? "VERIFIED" : "FAIL")")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundStyle(RheniumPalette.emerald)
                        Text("Self-Play Gate: rhen-verify (<1,500 LOC) + ModelDiffLab Regression Lock")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(RheniumPalette.textSecondary)
                        Spacer()
                        HStack(spacing: 6) {
                            Text("FP16 Outlier Sideband: \(String(format: "%.1f%%", outlierPermille / 10.0))")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                            Slider(value: $outlierPermille, in: 5...25, step: 1)
                                .frame(width: 120)
                        }
                    }
                }
            }

            // Bottom: .rhen-cart Rack with Provable Mathematical Unlearning + Crystallized WASM Skill Vault
            HStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("ISOLATED .rhen-cart (~25MB) RACK & MATHEMATICAL UNLEARNING", "رف الخراطيش المعزولة ومحو التعلم الرياضي المبرهن"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                            Spacer()
                            CryptographicSealBadge(label: "EigenVault Subspace", style: .verifiedEmerald)
                        }

                        ScrollView {
                            VStack(spacing: 7) {
                                ForEach(bridge.cartridges) { cart in
                                    HStack(spacing: 10) {
                                        VStack(alignment: .leading, spacing: 3) {
                                            Text(cart.title)
                                                .font(.system(size: 11, weight: .bold))
                                                .foregroundStyle(cart.isMathematicallyUnlearned ? RheniumPalette.textMuted : RheniumPalette.textPrimary)
                                            Text(cart.zeroHashReceipt ?? "SHA256: \(cart.weightsSHA256.prefix(24))… · \(String(format: "%.1f MB", cart.sizeMB))")
                                                .font(.system(size: 9.5, design: .monospaced))
                                                .foregroundStyle(cart.isMathematicallyUnlearned ? RheniumPalette.emerald : RheniumPalette.textSecondary)
                                        }
                                        Spacer()
                                        if cart.isMathematicallyUnlearned {
                                            CryptographicSealBadge(label: "100% UNLEARNED · HASH ZEROED", symbol: "Trash.slash.fill", style: .verifiedEmerald)
                                        } else {
                                            Button {
                                                bridge.toggleCartridgeMount(id: cart.id)
                                            } label: {
                                                Text(cart.isMounted ? "MOUNTED" : "UNMOUNTED")
                                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                                    .padding(.horizontal, 9)
                                                    .padding(.vertical, 5)
                                                    .background(cart.isMounted ? RheniumPalette.cryoCyan : RheniumPalette.titaniumElev2)
                                                    .foregroundStyle(cart.isMounted ? Color.black : RheniumPalette.textSecondary)
                                                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                            }
                                            .buttonStyle(.plain)

                                            Button {
                                                bridge.mathematicallyUnlearnCartridge(id: cart.id)
                                                RK4MotionEngine.triggerLevelChangeHaptic()
                                            } label: {
                                                Text("UNLEARN & ZERO")
                                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                                    .padding(.horizontal, 9)
                                                    .padding(.vertical, 5)
                                                    .background(RheniumPalette.alertCrimson.opacity(0.22))
                                                    .foregroundStyle(RheniumPalette.alertCrimson)
                                                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                            }
                                            .buttonStyle(.plain)
                                        }
                                    }
                                    .padding(9)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.84))
                                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                }
                            }
                        }
                    }
                }

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("CRYSTALLIZED WASM SKILL VAULT", "خزنة المهارات المبلورة (تجاوز الخبراء)"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            CryptographicSealBadge(label: "ZERO-EXPERT BYPASS", symbol: "bolt.fill", style: .verifiedEmerald)
                        }

                        ScrollView {
                            VStack(spacing: 7) {
                                ForEach(EngineeringEcosystemCatalog.crystallizedSkills) { skill in
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack {
                                            Text(skill.name)
                                                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.emerald)
                                            Spacer()
                                            Text("0 Experts · \(String(format: "%.1f µs", skill.deterministicLatencyUs))")
                                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.cryoCyan)
                                        }
                                        Text(skill.contractSignature)
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.textPrimary)
                                        Text("WASM SHA-256: \(skill.wasmSHA256.prefix(32))…")
                                            .font(.system(size: 8.5, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.textMuted)
                                    }
                                    .padding(9)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.84))
                                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                }
                            }
                        }
                    }
                }
                .frame(width: 460)
            }
        }
    }
}
