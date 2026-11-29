import SwiftUI
import simd
import SharedCore
import RhenOpticalCompositor

/// Workspace 4 (Forensic Lab #1): Agent Autopsy Lab — 120Hz Causal DAG, First Point of Divergence & Counterfactual Replay.
public struct AgentAutopsyView: View {
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedNodeID: String? = "step.03"
    @State private var selectedCounterfactualID: String = "cf.preserve_taint"

    public init() {}

    public var body: some View {
        let steps = KernelSandboxTraces.autopsySteps
        let activeStep = steps.first { $0.id == selectedNodeID } ?? steps[2]
        let activeCF = KernelSandboxTraces.counterfactualBranches.first { $0.id == selectedCounterfactualID }
            ?? KernelSandboxTraces.counterfactualBranches[0]

        HStack(spacing: 12) {
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#F59E0B", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("AGENT AUTOPSY LAB · 120HZ CAUSAL DAG", "مختبر تشريح الوكلاء · المخطط السببي ١٢٠ هرتز"),
                            systemImage: "waveform.path.ecg.rectangle"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.thermalAmber)
                        Spacer()
                        CryptographicSealBadge(label: KernelSandboxTraces.provenanceTag, symbol: "waveform", style: .sandboxAmber)
                    }

                    MetalComputeGraphView(
                        nodes: causalNodes,
                        edges: causalEdges,
                        selectedNodeID: $selectedNodeID,
                        blastRadiusIDs: ["step.03", "step.04", "step.05"]
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                    // Failed vs Reference Timeline Diff
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text("INSPECTED NODE: Step \(activeStep.stepIndex) · \(activeStep.actor) · \(activeStep.operation)")
                                .font(.system(size: 11, weight: .bold, design: .monospaced))
                                .foregroundStyle(activeStep.isFirstPointOfDivergence ? RheniumPalette.alertCrimson : RheniumPalette.textPrimary)
                            Spacer()
                            Text("Confidence: \(String(format: "%.0f%%", activeStep.confidence * 100))")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                        }
                        Text("FAILED RUN: \(activeStep.failedTraceSummary)")
                            .font(.system(size: 10.5))
                            .foregroundStyle(RheniumPalette.alertCrimson)
                        Text("VERIFIED REF: \(activeStep.referenceTraceSummary)")
                            .font(.system(size: 10.5))
                            .foregroundStyle(RheniumPalette.emerald)
                    }
                    .padding(10)
                    .background(RheniumPalette.titaniumElev1.opacity(0.88))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
            }

            // Right Column: First Point of Divergence + Counterfactual Replay Branch Switcher
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    Text(layout.localized("COUNTERFACTUAL REPLAY & DIVERGENCE REPORT", "الإعادة المضادة للواقع وتقرير الانحراف الأول"))
                        .font(.system(size: 11, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)

                    ForEach(steps) { s in
                        Button {
                            selectedNodeID = s.id
                        } label: {
                            HStack {
                                Circle()
                                    .fill(s.isFirstPointOfDivergence ? RheniumPalette.alertCrimson : RheniumPalette.emerald)
                                    .frame(width: 8, height: 8)
                                Text("S\(s.stepIndex) · \(s.actor)")
                                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.textPrimary)
                                Spacer()
                                if s.isFirstPointOfDivergence {
                                    CryptographicSealBadge(label: "FIRST DIVERGENCE", symbol: "bolt.trianglebadge.exclamationmark.fill", style: .alertCrimson)
                                } else {
                                    Text(s.stateHash)
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.textMuted)
                                }
                            }
                            .padding(8)
                            .background((selectedNodeID == s.id ? RheniumPalette.cryoCyan.opacity(0.18) : RheniumPalette.titaniumElev1.opacity(0.82)))
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    Divider().overlay(Color.white.opacity(0.12))

                    Text("WHAT-IF COUNTERFACTUAL KV-TREE SWITCHER")
                        .font(.system(size: 10, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.thermalAmber)

                    ForEach(KernelSandboxTraces.counterfactualBranches) { cf in
                        let isSel = (cf.id == selectedCounterfactualID)
                        Button {
                            selectedCounterfactualID = cf.id
                        } label: {
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text(cf.title)
                                        .font(.system(size: 10.5, weight: .bold))
                                        .foregroundStyle(RheniumPalette.textPrimary)
                                    Spacer()
                                    CryptographicSealBadge(
                                        label: cf.outcomeVerdict,
                                        style: cf.divergenceEliminated ? .verifiedEmerald : .alertCrimson
                                    )
                                }
                                Text(cf.intervention)
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(RheniumPalette.textSecondary)
                            }
                            .padding(8)
                            .background(isSel ? RheniumPalette.titaniumElev2 : RheniumPalette.titaniumElev1.opacity(0.75))
                            .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    Text("Causal Delta: \(activeCF.causalDeltaSummary)\nKnown Limit: Non-instrumented external network side effects cannot be replayed without recorded mock transcripts.")
                        .font(.system(size: 9.5))
                        .foregroundStyle(RheniumPalette.textSecondary)
                        .padding(8)
                        .background(RheniumPalette.titaniumElev1)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

                    Spacer()
                }
            }
            .frame(width: 470)
        }
    }

    private var causalNodes: [SpatialGraphNodeItem] {
        [
            .init(id: "step.01", label: "S1 KV Fork", initialPosition: SIMD2<Float>(-240, -20), accentHex: "#76B900", radius: 12, pinned: true),
            .init(id: "step.02", label: "S2 FSRead", initialPosition: SIMD2<Float>(-120, -20), accentHex: "#38BDF8", radius: 12, pinned: true),
            .init(id: "step.03", label: "S3 FPOD!", initialPosition: SIMD2<Float>(0, -20), accentHex: "#EF4444", radius: 16, pinned: true),
            .init(id: "step.04", label: "S4 Shell Prop", initialPosition: SIMD2<Float>(130, 55), accentHex: "#F59E0B", radius: 12, pinned: true),
            .init(id: "step.05", label: "S5 Quarantined", initialPosition: SIMD2<Float>(250, 55), accentHex: "#EF4444", radius: 12, pinned: true),
            .init(id: "cf.ref", label: "CF Taint Preserved", initialPosition: SIMD2<Float>(160, -75), accentHex: "#76B900", radius: 13, pinned: true)
        ]
    }

    private var causalEdges: [SpatialGraphEdgeItem] {
        [
            .init(sourceID: "step.01", targetID: "step.02", accentHex: "#76B900", pulseSpeed: 0.7),
            .init(sourceID: "step.02", targetID: "step.03", accentHex: "#F59E0B", pulseSpeed: 0.9),
            .init(sourceID: "step.03", targetID: "step.04", accentHex: "#EF4444", pulseSpeed: 1.2),
            .init(sourceID: "step.04", targetID: "step.05", accentHex: "#EF4444", pulseSpeed: 1.2),
            .init(sourceID: "step.03", targetID: "cf.ref", accentHex: "#76B900", pulseSpeed: 0.8)
        ]
    }
}
