import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 12: Zero-AI Formal Proof Verifier (`rhen-verify < 1,500 LOC TCB`)
/// Strictly bifurcating Axis A (Cryptographic Integrity) from Axis B (Mathematical & Empirical Correctness).
public struct ZeroAIVerifierView: View {
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedArtifactPath: String = "MODULE_MANIFEST.json"

    public init() {}

    public var body: some View {
        let proofs = bridge.verifiedProofs
        let selected = proofs.first { $0.artifactRelativePath == selectedArtifactPath } ?? proofs.first

        HStack(spacing: 12) {
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("ZERO-AI PROOF VERIFIER · rhen-verify (<1,500 LOC TCB)", "مدقق البراهين الصارم المعزول عن الذكاء الاصطناعي"),
                            systemImage: "lock.doc.fill"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                        Spacer()
                        Button {
                            bridge.refreshProofsAndDataShadow()
                        } label: {
                            Text("RE-VERIFY LIVE MERKLE ROOTS")
                                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    ForEach(proofs) { p in
                        let isSel = (p.artifactRelativePath == selected?.artifactRelativePath)
                        Button {
                            selectedArtifactPath = p.artifactRelativePath
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(p.artifactRelativePath)
                                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.textPrimary)
                                    Text("\(p.byteCount) bytes · \(p.pageCount16KB) x 16KB Merkle Page(s)")
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.textSecondary)
                                }
                                Spacer()
                                CryptographicSealBadge(label: "INTEGRITY PASS", style: .liveHardwareCyan)
                                CryptographicSealBadge(
                                    label: p.mathematicalCorrectnessValid ? "MATH PASS" : "OBLIGATION FAIL",
                                    style: p.mathematicalCorrectnessValid ? .verifiedEmerald : .alertCrimson
                                )
                            }
                            .padding(10)
                            .background(isSel ? RheniumPalette.titaniumElev2 : RheniumPalette.titaniumElev1.opacity(0.84))
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }
                    Spacer()
                }
            }
            .frame(width: 500)

            // Right Column: Strict Two-Axis Bifurcated Proof Inspector
            if let p = selected {
                VStack(spacing: 12) {
                    LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("AXIS A — CRYPTOGRAPHIC INTEGRITY (WHO & ZERO BIT TAMPERING)")
                                    .font(.system(size: 11, weight: .black, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.cryoCyan)
                                Spacer()
                                CryptographicSealBadge(label: "SHA-256 + 16KB MERKLE", style: .liveHardwareCyan)
                            }
                            Text("Payload SHA-256:  \(p.sha256Hex)")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textPrimary)
                            Text("16KB Merkle Root: \(p.merkleRootHex)")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Text("Local Vault Seal: \(p.signatureSealHex)")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textSecondary)
                            ForEach(p.integrityChecks, id: \.self) { chk in
                                Label(chk, systemImage: "checkmark.circle.fill")
                                    .font(.system(size: 10.5, weight: .semibold))
                                    .foregroundStyle(RheniumPalette.cryoCyan)
                            }
                        }
                    }

                    LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("AXIS B — MATHEMATICAL & EMPIRICAL CORRECTNESS (WHAT HOLDS)")
                                    .font(.system(size: 11, weight: .black, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.emerald)
                                Spacer()
                                CryptographicSealBadge(label: "TCB = \(p.verifierTCBLOC) / 1,500 LOC", style: .verifiedEmerald)
                            }
                            ForEach(p.correctnessObligations, id: \.self) { ob in
                                Label(ob, systemImage: "function")
                                    .font(.system(size: 10.5, weight: .semibold))
                                    .foregroundStyle(RheniumPalette.emerald)
                            }
                            Divider().overlay(Color.white.opacity(0.12))
                            Text("Epistemic Scope & Boundary Disclosure:\n\(p.limitationsDisclosure)")
                                .font(.system(size: 10))
                                .foregroundStyle(RheniumPalette.textSecondary)
                            Spacer()
                        }
                    }
                }
            }
        }
    }
}
