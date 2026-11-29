import SwiftUI

public enum CryptographicSealStyle: Sendable {
    case verifiedEmerald
    case liveHardwareCyan
    case sandboxAmber
    case alertCrimson
    case neutralTitanium

    public var color: Color {
        switch self {
        case .verifiedEmerald: return RheniumPalette.emerald
        case .liveHardwareCyan: return RheniumPalette.cryoCyan
        case .sandboxAmber: return RheniumPalette.thermalAmber
        case .alertCrimson: return RheniumPalette.alertCrimson
        case .neutralTitanium: return RheniumPalette.textSecondary
        }
    }
}

/// Precision cryptographic, provenance, and ZeroShadow 3-state verdict badge.
public struct CryptographicSealBadge: View {
    public let label: String
    public let symbol: String
    public let style: CryptographicSealStyle

    public init(label: String, symbol: String = "checkmark.seal.fill", style: CryptographicSealStyle = .verifiedEmerald) {
        self.label = label
        self.symbol = symbol
        self.style = style
    }

    public static func forDeletionVerdict(_ verdict: String) -> CryptographicSealBadge {
        switch verdict {
        case "VERIFIED_DELETED":
            return CryptographicSealBadge(label: "VERIFIED_DELETED", symbol: "checkmark.shield.fill", style: .verifiedEmerald)
        case "NOT_FOUND":
            return CryptographicSealBadge(label: "NOT_FOUND", symbol: "magnifyingglass.circle.fill", style: .liveHardwareCyan)
        default:
            return CryptographicSealBadge(label: "UNVERIFIABLE", symbol: "exclamationmark.triangle.fill", style: .sandboxAmber)
        }
    }

    public var body: some View {
        HStack(spacing: 5) {
            Image(systemName: symbol)
                .font(.system(size: 9.5, weight: .bold))
            Text(label)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .lineLimit(1)
        }
        .foregroundStyle(style.color)
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(style.color.opacity(0.14))
        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .strokeBorder(style.color.opacity(0.38), lineWidth: 0.6)
        )
    }
}
