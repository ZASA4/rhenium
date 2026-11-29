import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 9: Governance, 8 Compliance Standards Matrix, 6 Security Exercise Teams & Lineage Trust Bridges.
public struct GovernanceAnd6TeamsView: View {
    @ObservedObject private var registry = SpatialPluginRegistry.shared
    @ObservedObject private var layout = StudioLayoutController.shared

    public init() {}

    public var body: some View {
        VStack(spacing: 12) {
            HStack(spacing: 12) {
                // 8 International Compliance Standards Matrix
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Label(
                                layout.localized("8 INTERNATIONAL COMPLIANCE FRAMEWORKS", "مصفوفة معايير الامتثال الدولية الثمانية"),
                                systemImage: "checkmark.shield.fill"
                            )
                            .font(.system(size: 11.5, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            CryptographicSealBadge(label: "ALL GATES ENFORCED", style: .verifiedEmerald)
                        }

                        ScrollView {
                            VStack(spacing: 6) {
                                ForEach(EngineeringEcosystemCatalog.eightComplianceFrameworks) { std in
                                    HStack(spacing: 10) {
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(std.standardCode)
                                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.cryoCyan)
                                            Text(layout.state.languageMode.isArabic ? std.titleAR : std.titleEN)
                                                .font(.system(size: 10, weight: .medium))
                                                .foregroundStyle(RheniumPalette.textPrimary)
                                        }
                                        Spacer()
                                        Text(std.lineageAnchor)
                                            .font(.system(size: 9, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.textSecondary)
                                        CryptographicSealBadge(label: "\(std.controlsVerified)/\(std.totalControls)", style: .verifiedEmerald)
                                    }
                                    .padding(8)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.84))
                                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                                }
                            }
                        }
                    }
                }

                // 6 Security Exercise Teams (Red / Blue / Purple / White / Green / Gold)
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#F59E0B", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("6 SECURITY EXERCISE TEAMS (RED/BLUE/PURPLE/WHITE/GREEN/GOLD)", "فرق التمارين الأمنية الستة"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                            Spacer()
                            CryptographicSealBadge(label: "CONTINUOUS DRILL", style: .sandboxAmber)
                        }

                        ScrollView {
                            VStack(spacing: 6) {
                                ForEach(EngineeringEcosystemCatalog.sixSecurityTeams) { team in
                                    VStack(alignment: .leading, spacing: 3) {
                                        HStack {
                                            Circle()
                                                .fill(RheniumPalette.color(fromHex: team.accentHex))
                                                .frame(width: 8, height: 8)
                                            Text(layout.state.languageMode.isArabic ? team.teamNameAR : team.teamNameEN)
                                                .font(.system(size: 10.5, weight: .black))
                                                .foregroundStyle(RheniumPalette.textPrimary)
                                            Spacer()
                                            Text(String(format: "%.1f%% PASS", team.passRate * 100))
                                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.emerald)
                                        }
                                        Text(team.mandate)
                                            .font(.system(size: 9.5))
                                            .foregroundStyle(RheniumPalette.textSecondary)
                                        Text("Active Drill: \(team.activeDrill)")
                                            .font(.system(size: 9, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.cryoCyan)
                                    }
                                    .padding(8)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.84))
                                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                                }
                            }
                        }
                    }
                }
            }

            // Bottom Strip: 6 Lineage Trust Bridges (EigenVault, TaintWire, ZeroShadow, MemDrift, ProofTensor, Mishkat)
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.0) {
                VStack(alignment: .leading, spacing: 8) {
                    Text(layout.localized("6 FOUNDATIONAL TRUST LINEAGE BRIDGES IN RHENIUM v1.0", "الجسور التأسيسية الستة لمنظومة الثقة"))
                        .font(.system(size: 10.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)

                    HStack(spacing: 8) {
                        ForEach(registry.manifest.lineage_trust_bridges) { br in
                            Button {
                                layout.mutate { $0.activeWorkspaceID = br.target_workspace }
                            } label: {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(br.codename)
                                        .font(.system(size: 11, weight: .black, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.emerald)
                                    Text(br.subsystem)
                                        .font(.system(size: 9, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.cryoCyan)
                                        .lineLimit(1)
                                    Text(br.role)
                                        .font(.system(size: 9))
                                        .foregroundStyle(RheniumPalette.textSecondary)
                                        .lineLimit(2)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(8)
                                .background(RheniumPalette.titaniumElev1)
                                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .frame(height: 128)
        }
    }
}
