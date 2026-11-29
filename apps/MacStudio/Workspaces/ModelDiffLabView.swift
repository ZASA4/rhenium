import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 5 (Forensic Lab #2): Model Differential Lab — 120Hz Activation Drift Spectrogram, Metamorphic Dials & Minimal Counterexamples.
public struct ModelDiffLabView: View {
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedProfileID: String = "diff.fp16_vs_bitplane"
    @State private var driftGain: Double = 1.0

    public init() {}

    public var body: some View {
        let profiles = KernelSandboxTraces.diffProfiles
        let active = profiles.first { $0.id == selectedProfileID } ?? profiles[0]
        let amplifiedCandidate = active.candidateWaveform.enumerated().map { idx, val in
            let base = active.baselineWaveform[idx]
            return Float(Double(base) + Double(val - base) * driftGain)
        }

        VStack(spacing: 12) {
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("MODEL DIFFERENTIAL LAB · 120HZ ACTIVATION DRIFT SPECTROGRAM", "مختبر التباين التفاضلي للنماذج · طيف انحراف التفعيل"),
                            systemImage: "chart.xyaxis.line"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                        Spacer()
                        CryptographicSealBadge(label: KernelSandboxTraces.provenanceTag, symbol: "waveform", style: .sandboxAmber)
                    }

                    HStack(spacing: 8) {
                        ForEach(profiles) { p in
                            let isSel = (p.id == selectedProfileID)
                            Button {
                                selectedProfileID = p.id
                            } label: {
                                Text(p.label)
                                    .font(.system(size: 10.5, weight: .bold))
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 7)
                                    .background(isSel ? RheniumPalette.cryoCyan : RheniumPalette.titaniumElev2)
                                    .foregroundStyle(isSel ? Color.black : RheniumPalette.textPrimary)
                                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }
                        Spacer()
                        HStack(spacing: 6) {
                            Text("Magnify Drift: \(String(format: "%.1fx", driftGain))")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                            Slider(value: $driftGain, in: 1.0...6.0, step: 0.5)
                                .frame(width: 120)
                        }
                    }

                    MetalOscilloscopeView(
                        seriesA: active.baselineWaveform,
                        seriesB: amplifiedCandidate,
                        mode: .activationDriftSpectrogram,
                        channelAHex: "#76B900",
                        channelBHex: "#38BDF8"
                    )
                    .frame(height: 230)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                    HStack {
                        Text("Channel A (Emerald): \(active.baselineModel)")
                            .foregroundStyle(RheniumPalette.emerald)
                        Spacer()
                        Text("Channel B (Cryo Cyan): \(active.candidateModel)")
                            .foregroundStyle(RheniumPalette.cryoCyan)
                    }
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                }
            }

            HStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.0) {
                    HStack(spacing: 24) {
                        SpatialDialGauge(
                            title: "Cosine Parity",
                            valueText: String(format: "%.4f", active.cosineSimilarityMean),
                            subtitle: "Residual",
                            normalizedValue: active.cosineSimilarityMean,
                            accentHex: "#76B900"
                        )
                        SpatialDialGauge(
                            title: "JS Divergence",
                            valueText: String(format: "%.4f", active.jsDivergenceMean),
                            subtitle: "Logit KL/JS",
                            normalizedValue: min(1.0, active.jsDivergenceMean * 8.0),
                            accentHex: "#38BDF8"
                        )
                        SpatialDialGauge(
                            title: "Metamorphic",
                            valueText: String(format: "%.1f%%", active.metamorphicPassRate * 100),
                            subtitle: "Rename+RTL",
                            normalizedValue: active.metamorphicPassRate,
                            accentHex: "#76B900"
                        )
                    }
                    .frame(maxWidth: .infinity)
                }
                .frame(width: 390)

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#F59E0B", elevationDepth: 1.0) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(layout.localized("DELTA-DEBUGGED MINIMAL COUNTEREXAMPLE FINDER", "مكتشف المثال المضاد الأدنى للانحدار"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                            Spacer()
                            CryptographicSealBadge(label: "MemDrift Bridge", style: .liveHardwareCyan)
                        }
                        Text("Shrunk Trigger Input: `\(active.minimalCounterexamplePrompt)`")
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .foregroundStyle(RheniumPalette.textPrimary)
                        Text(active.minimalCounterexampleDelta)
                            .font(.system(size: 10.5))
                            .foregroundStyle(RheniumPalette.textSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }
}
