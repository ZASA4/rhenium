import SwiftUI
import SharedCore

/// Draggable Picture-in-Picture (PiP) Liquid-Glass Telemetry Loupe running `TelemetryScope120Hz.metal` live.
public struct FloatingTelemetryLoupe: View {
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var dragOffset: CGSize = .zero
    @State private var accumulatedOffset: CGSize = .zero

    public init() {}

    public var body: some View {
        LiquidGlassSlab(outerRadius: 18, padding: 11, accentHex: "#76B900", elevationDepth: 1.5) {
            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Circle().fill(RheniumPalette.emerald).frame(width: 6, height: 6)
                    Text(layout.localized("LIVE M3 PRO LOUPE", "عدسة القياس الحي"))
                        .font(.system(size: 9.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Text(telemetry.latest.thermalLabel)
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(telemetry.latest.thermalLevel == 0 ? RheniumPalette.emerald : RheniumPalette.thermalAmber)
                    Button {
                        layout.mutate { $0.showFloatingTelemetryLoupe = false }
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(RheniumPalette.textMuted)
                    }
                    .buttonStyle(.plain)
                }

                MetalOscilloscopeView(
                    seriesA: telemetry.memoryPressureHistory,
                    seriesB: telemetry.tsvPulseHistory,
                    mode: .dualPhosphorWaveforms,
                    channelAHex: "#76B900",
                    channelBHex: "#38BDF8"
                )
                .frame(height: 54)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

                HStack {
                    Text("UM \(String(format: "%.2f GB", telemetry.latest.usedMemoryGB))")
                    Spacer()
                    Text("WIRED \(String(format: "%.2f GB", telemetry.latest.wiredMemoryGB))")
                    Spacer()
                    Text("\(String(format: "%.0f Hz", telemetry.latest.compositorFPS))")
                        .foregroundStyle(RheniumPalette.emerald)
                }
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(RheniumPalette.textSecondary)
                .monospacedDigit()
            }
        }
        .frame(width: 268, height: 122)
        .offset(
            x: accumulatedOffset.width + dragOffset.width,
            y: accumulatedOffset.height + dragOffset.height
        )
        .gesture(
            DragGesture()
                .onChanged { val in
                    dragOffset = val.translation
                }
                .onEnded { val in
                    accumulatedOffset.width += val.translation.width
                    accumulatedOffset.height += val.translation.height
                    dragOffset = .zero
                }
        )
    }
}
