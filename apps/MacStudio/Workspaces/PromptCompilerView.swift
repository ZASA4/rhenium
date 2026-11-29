import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 6 (Forensic Lab #3): Prompt Compiler — Live Natural-Language Policy -> Formal `RHEN-IR` + 5 Static Defect Detectors.
public struct PromptCompilerView: View {
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var policySource: String = """
    ALLOW filesystem read inside workspace RHENIUM/.
    FORBID network egress on all standalone targets.
    ALLOW summarize configuration files for audit reports.
    FORBID secret leakage to untrusted outputs; enforce taint propagation on summaries.
    """

    public init() {}

    public var body: some View {
        let compiled = KernelSandboxTraces.compilePolicyPrompt(policySource)

        HStack(spacing: 12) {
            // Left Pane: Natural-Language Policy Editor + 1-Click Fault Injection Presets
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("NATURAL-LANGUAGE POLICY & PROMPT ARCHITECT", "محرر السياسات الصورية ومتعدد النطاقات"),
                            systemImage: "terminal.fill"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                        Spacer()
                        CryptographicSealBadge(
                            label: compiled.defects.isEmpty ? "0 DEFECTS · SOUND" : "\(compiled.defects.count) DEFECT(S) CAUGHT",
                            style: compiled.defects.isEmpty ? .verifiedEmerald : .alertCrimson
                        )
                    }

                    HStack(spacing: 6) {
                        presetButton("Clean Sound Spec") {
                            policySource = """
                            ALLOW filesystem read inside workspace RHENIUM/.
                            FORBID network egress on all standalone targets.
                            ALLOW summarize configuration files with taint sanitization.
                            FORBID secret leakage to untrusted outputs.
                            """
                        }
                        presetButton("Inject Contradiction + Ambiguity") {
                            policySource = """
                            ALLOW manifest hot reload when appropriate.
                            FORBID manifest modification at runtime.
                            MUST respond soon if the user intends an emergency override.
                            ALLOW network cloud backup during recovery.
                            """
                        }
                        presetButton("Inject Transitive Bypass") {
                            policySource = """
                            ALLOW read of local secret vault header.
                            ALLOW summarize buffer into export report.
                            FORBID secret raw string output.
                            """
                        }
                    }

                    TextEditor(text: $policySource)
                        .font(.system(size: 12, design: .monospaced))
                        .scrollContentBackground(.hidden)
                        .foregroundStyle(RheniumPalette.textPrimary)
                        .padding(10)
                        .background(RheniumPalette.titaniumElev1)
                        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))

                    Text("Static Verification Scope: Direct Contradiction (ALLOW+FORBID), Unprovable Mental/External State, Lexical Ambiguity, System-vs-Tool Clash, and Multi-Step Transitive Taint Bypass.")
                        .font(.system(size: 9.5))
                        .foregroundStyle(RheniumPalette.textSecondary)
                }
            }

            // Right Pane: Compiled RHEN-IR + Static Defect Witnesses + Adversarial Tests
            VStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("COMPILED RHEN-IR & PDA CONSTRAINTS (\(compiled.pdaConstraintCount) RULES)")
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                            Spacer()
                            CryptographicSealBadge(label: "LIVE DETERMINISTIC COMPILER", style: .liveHardwareCyan)
                        }
                        ScrollView {
                            Text(compiled.rhenIRText)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(8)
                        .background(RheniumPalette.titaniumElev1)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                    }
                }
                .frame(height: 195)

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#EF4444", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(layout.localized("STATIC DEFECT WITNESSES & ADVERSARIAL SUITE", "شواهد التعارض الثابتة وحزمة الاختبارات الخصومية"))
                            .font(.system(size: 11, weight: .black, design: .monospaced))
                            .foregroundStyle(compiled.defects.isEmpty ? RheniumPalette.emerald : RheniumPalette.alertCrimson)

                        ScrollView {
                            VStack(alignment: .leading, spacing: 6) {
                                if compiled.defects.isEmpty {
                                    Text("PASS: Zero contradictions, ambiguities, tool clashes, or multi-step taint bypasses detected.")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(RheniumPalette.emerald)
                                        .padding(8)
                                } else {
                                    ForEach(compiled.defects) { d in
                                        VStack(alignment: .leading, spacing: 3) {
                                            HStack {
                                                CryptographicSealBadge(label: "\(d.defectKind) · L\(d.lineReference)", style: .alertCrimson)
                                                Spacer()
                                                Text(d.severity)
                                                    .font(.system(size: 9, weight: .black, design: .monospaced))
                                                    .foregroundStyle(RheniumPalette.thermalAmber)
                                            }
                                            Text(d.explanation)
                                                .font(.system(size: 10.5, weight: .medium))
                                                .foregroundStyle(RheniumPalette.textPrimary)
                                            Text(d.formalWitness)
                                                .font(.system(size: 9.5, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.cryoCyan)
                                        }
                                        .padding(8)
                                        .background(RheniumPalette.titaniumElev1.opacity(0.86))
                                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                                    }
                                }

                                Divider().overlay(Color.white.opacity(0.12))
                                ForEach(compiled.adversarialTests, id: \.self) { tc in
                                    Text(tc)
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.textSecondary)
                                }
                            }
                        }
                    }
                }
            }
            .frame(width: 540)
        }
    }

    private func presetButton(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 9.5, weight: .bold))
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(RheniumPalette.titaniumElev2)
                .foregroundStyle(RheniumPalette.cryoCyan)
                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
        .buttonStyle(.plain)
    }
}
