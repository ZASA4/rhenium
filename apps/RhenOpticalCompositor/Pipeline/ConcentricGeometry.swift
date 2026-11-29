import SwiftUI

/// Calibrated Obsidian + Precision Telemetry Palette (ZERO generic purple AI gradients).
public enum RheniumPalette {
    public static let obsidianVoid      = Color(red: 0.000, green: 0.000, blue: 0.000) // #000000
    public static let titaniumElev1     = Color(red: 0.027, green: 0.035, blue: 0.051) // #07090D
    public static let titaniumElev2     = Color(red: 0.055, green: 0.071, blue: 0.094) // #0E1218
    public static let emerald           = Color(red: 0.463, green: 0.725, blue: 0.000) // #76B900
    public static let cryoCyan          = Color(red: 0.220, green: 0.741, blue: 0.973) // #38BDF8
    public static let thermalAmber      = Color(red: 0.961, green: 0.620, blue: 0.043) // #F59E0B
    public static let alertCrimson      = Color(red: 0.937, green: 0.267, blue: 0.267) // #EF4444
    public static let textPrimary       = Color(red: 0.945, green: 0.965, blue: 0.988)
    public static let textSecondary     = Color(red: 0.600, green: 0.665, blue: 0.745)
    public static let textMuted         = Color(red: 0.400, green: 0.460, blue: 0.540)

    public static func color(fromHex hex: String) -> Color {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        guard cleaned.count == 6, let val = UInt64(cleaned, radix: 16) else {
            return cryoCyan
        }
        let r = Double((val >> 16) & 0xFF) / 255.0
        let g = Double((val >> 8) & 0xFF) / 255.0
        let b = Double(val & 0xFF) / 255.0
        return Color(red: r, green: g, blue: b)
    }

    public static func simdRGBA(fromHex hex: String, alpha: Float = 1.0) -> SIMD4<Float> {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        guard cleaned.count == 6, let val = UInt64(cleaned, radix: 16) else {
            return SIMD4<Float>(0.220, 0.741, 0.973, alpha)
        }
        let r = Float((val >> 16) & 0xFF) / 255.0
        let g = Float((val >> 8) & 0xFF) / 255.0
        let b = Float(val & 0xFF) / 255.0
        return SIMD4<Float>(r, g, b, alpha)
    }
}

/// Mathematical Concentric Squircle Law: R_outer = R_inner + padding
/// Ensures nested bezels share a single geometric center of curvature with continuous G3 corners.
public struct ConcentricGeometry: Sendable, Equatable {
    public static let windowOuterRadius: CGFloat = 24.0
    public static let primarySlabRadius: CGFloat = 20.0

    public static func innerRadius(outerRadius: CGFloat, padding: CGFloat, minimum: CGFloat = 6.0) -> CGFloat {
        max(minimum, outerRadius - padding)
    }

    public static func outerRadius(innerRadius: CGFloat, padding: CGFloat) -> CGFloat {
        innerRadius + padding
    }

    public static func continuousShape(radius: CGFloat) -> RoundedRectangle {
        RoundedRectangle(cornerRadius: radius, style: .continuous)
    }
}

private struct ConcentricOuterRadiusKey: EnvironmentKey {
    static let defaultValue: CGFloat = ConcentricGeometry.primarySlabRadius
}

extension EnvironmentValues {
    public var concentricOuterRadius: CGFloat {
        get { self[ConcentricOuterRadiusKey.self] }
        set { self[ConcentricOuterRadiusKey.self] = newValue }
    }
}
