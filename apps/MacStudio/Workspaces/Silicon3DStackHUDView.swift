import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 2: Interactive 120Hz 3D Vertical Chiplet Stack (`ChipletStack3D.metal`) & Real M3 Pro Silicon Telemetry HUD.
public struct Silicon3DStackHUDView: View {
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedDieIndex: Int = 1

    public init() {}

    public var body: some View {
        let snap = telemetry.latest
        let selectedDie = ChipletStackCatalog.sevenDies[min(6, max(0, selectedDieIndex))]

        HStack(spacing: 12) {
            // Left Column: Live 120Hz 3D Vertical Silicon Stack + Die Inspector
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.2) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("3D VERTICAL SILICON STACK · 7 CHIPLETS", "مكدس الشرائح السيليكونية العمودي · ٧ طبقات"),
                            systemImage: "square.3.layers.3d.down.right"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                        Spacer()
                        CryptographicSealBadge(label: "LIVE M3 PRO TSV DRIVE", symbol: "bolt.horizontal.circle.fill", style: .verifiedEmerald)
                    }

                    MetalChipletStack3DView(selectedDieIndex: $selectedDieIndex)
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                    // Quick 7-Die Selector Bar
                    HStack(spacing: 5) {
                        ForEach(ChipletStackCatalog.sevenDies) { die in
                            let isSel = (die.dieIndex == selectedDieIndex)
                            Button {
                                selectedDieIndex = die.dieIndex
                            } label: {
                                Text("D\(die.dieIndex)")
                                    .font(.system(size: 10, weight: .black, design: .monospaced))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 6)
                                    .background(isSel ? RheniumPalette.color(fromHex: die.accentHex) : RheniumPalette.titaniumElev2)
                                    .foregroundStyle(isSel ? Color.black : RheniumPalette.textSecondary)
                                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("\(selectedDie.codeName) — \(layout.state.languageMode.isArabic ? selectedDie.titleAR : selectedDie.titleEN)")
                                .font(.system(size: 12, weight: .bold))
                                .foregroundStyle(RheniumPalette.color(fromHex: selectedDie.accentHex))
                            Spacer()
                            Text(selectedDie.subsystem)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textMuted)
                        }
                        Text(selectedDie.summary)
                            .font(.system(size: 10.5))
                            .foregroundStyle(RheniumPalette.textSecondary)
                    }
                    .padding(10)
                    .background(RheniumPalette.titaniumElev1.opacity(0.85))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
            }
            .frame(maxWidth: .infinity)

            // Right Column: Live M3 Pro Hardware Gauges, 120Hz Oscilloscopes, Bit-Plane Precision Matrix & Whitebox Probe
            VStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text(layout.localized("REAL-TIME APPLE SILICON TELEMETRY", "قياسات السيليكون الحقيقية المباشرة"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            CryptographicSealBadge(label: snap.deviceName, symbol: "cpu", style: .liveHardwareCyan)
                        }

                        HStack(spacing: 16) {
                            SpatialDialGauge(
                                title: "Unified RAM",
                                valueText: String(format: "%.1fG", snap.usedMemoryGB),
                                subtitle: "of \(Int(snap.physicalMemoryGB))GB",
                                normalizedValue: snap.memoryPressureRatio,
                                accentHex: "#38BDF8"
                            )
                            SpatialDialGauge(
                                title: "Wired Bank",
                                valueText: String(format: "%.2fG", snap.wiredMemoryGB),
                                subtitle: "16KB Pages",
                                normalizedValue: snap.wiredMemoryGB / max(1.0, snap.physicalMemoryGB),
                                accentHex: "#76B900"
                            )
                            SpatialDialGauge(
                                title: "Compositor",
                                valueText: String(format: "%.0f", snap.compositorFPS),
                                subtitle: String(format: "%.2f ms", snap.frameTimeMs),
                                normalizedValue: snap.compositorFPS / 120.0,
                                accentHex: "#76B900"
                            )
                            SpatialDialGauge(
                                title: "NVMe Free",
                                valueText: String(format: "%.0fG", snap.nvmeFreeGiB),
                                subtitle: "of \(Int(snap.nvmeTotalGiB))GiB",
                                normalizedValue: snap.nvmeFreeGiB / max(1.0, snap.nvmeTotalGiB),
                                accentHex: "#F59E0B"
                            )
                        }
                        .frame(maxWidth: .infinity)

                        MetalOscilloscopeView(
                            seriesA: telemetry.memoryPressureHistory,
                            seriesB: telemetry.wiredRatioHistory,
                            mode: .dualPhosphorWaveforms,
                            channelAHex: "#76B900",
                            channelBHex: "#38BDF8"
                        )
                        .frame(height: 104)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                        HStack {
                            Text("Active: \(String(format: "%.2f GB", snap.activeMemoryGB))")
                            Spacer()
                            Text("Compressed: \(String(format: "%.2f GB", snap.compressedMemoryGB))")
                            Spacer()
                            Text("GPU Max WS: \(String(format: "%.2f GB", snap.metalRecommendedGB))")
                            Spacer()
                            Text("Cores: \(snap.activeCores)")
                        }
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textSecondary)
                        .monospacedDigit()
                    }
                }

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#F59E0B", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 9) {
                        HStack {
                            Text(layout.localized(".rhen BIT-PLANE RESIDENCY & EPISTEMIC PROBE", "مصفوفة مستويات البت ومجس عدم اليقين"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                            Spacer()
                            CryptographicSealBadge(label: "16KB ALIGNED", style: .verifiedEmerald)
                        }

                        HStack(spacing: 8) {
                            bitPlaneTile(plane: "P0 · MSB", state: "RESIDENT (UM)", color: RheniumPalette.emerald)
                            bitPlaneTile(plane: "P1 · MAG", state: "RESIDENT (UM)", color: RheniumPalette.emerald)
                            bitPlaneTile(plane: "P2 · REF", state: "NVMe STREAM", color: RheniumPalette.cryoCyan)
                            bitPlaneTile(plane: "P3 · LSB", state: "NVMe STREAM", color: RheniumPalette.cryoCyan)
                            bitPlaneTile(plane: "TOP 1%", state: "FP16 OUTLIER", color: RheniumPalette.thermalAmber)
                        }

                        MetalOscilloscopeView(
                            seriesA: telemetry.tsvPulseHistory,
                            seriesB: telemetry.memoryPressureHistory,
                            mode: .memoryResidencyHeatmap,
                            channelAHex: "#38BDF8",
                            channelBHex: "#F59E0B"
                        )
                        .frame(height: 92)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                        Text("Whitebox Probe Contract (Block 2 Spec Lock): Epistemic entropy > τ_stream triggers asynchronous MTLIOCommandQueue P2..P3 page-in without stalling Die 1 LUT-GEMM.")
                            .font(.system(size: 9.5))
                            .foregroundStyle(RheniumPalette.textSecondary)
                    }
                }
            }
            .frame(width: 560)
        }
    }

    private func bitPlaneTile(plane: String, state: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(plane)
                .font(.system(size: 10, weight: .black, design: .monospaced))
                .foregroundStyle(color)
            Text(state)
                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(RheniumPalette.textSecondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(7)
        .background(RheniumPalette.titaniumElev1.opacity(0.85))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}
