import SwiftUI

/// Precision Nsight-grade circular arc instrument dial with tabular SF Mono readout.
public struct SpatialDialGauge: View {
    public let title: String
    public let valueText: String
    public let subtitle: String
    public let normalizedValue: Double
    public let accentHex: String

    public init(
        title: String,
        valueText: String,
        subtitle: String = "",
        normalizedValue: Double,
        accentHex: String = "#76B900"
    ) {
        self.title = title
        self.valueText = valueText
        self.subtitle = subtitle
        self.normalizedValue = min(1.0, max(0.0, normalizedValue))
        self.accentHex = accentHex
    }

    public var body: some View {
        let accent = RheniumPalette.color(fromHex: accentHex)
        VStack(spacing: 6) {
            ZStack {
                Circle()
                    .trim(from: 0.14, to: 0.86)
                    .stroke(Color.white.opacity(0.10), style: StrokeStyle(lineWidth: 6, lineCap: .round))
                    .rotationEffect(.degrees(90))

                Circle()
                    .trim(from: 0.14, to: 0.14 + 0.72 * normalizedValue)
                    .stroke(
                        AngularGradient(
                            colors: [accent.opacity(0.65), accent],
                            center: .center
                        ),
                        style: StrokeStyle(lineWidth: 6, lineCap: .round)
                    )
                    .rotationEffect(.degrees(90))

                VStack(spacing: 1) {
                    Text(valueText)
                        .font(.system(size: 13.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                        .monospacedDigit()
                    if !subtitle.isEmpty {
                        Text(subtitle)
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(accent)
                    }
                }
            }
            .frame(width: 82, height: 82)

            Text(title)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(RheniumPalette.textSecondary)
                .lineLimit(1)
        }
    }
}
