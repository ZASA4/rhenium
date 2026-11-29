import SwiftUI
import SharedCore

/// Bottom Magnetic Spatial Dock powered by `LiquidSquircleSDF.metal` smooth-min coalescence
/// and `RK4MotionEngine` Gaussian magnification + tactile alignment detents.
public struct MorphingSpatialDock: View {
    @ObservedObject private var registry = SpatialPluginRegistry.shared
    @ObservedObject private var layout = StudioLayoutController.shared

    @State private var hoverX: CGFloat?
    @State private var blobNormX: Float = 0.5

    public init() {}

    public var body: some View {
        let items = registry.activeDockWorkspaces

        GeometryReader { geo in
            ZStack {
                MetalSquircleCoalescenceSurface(
                    blobNormX: blobNormX,
                    cornerRadiusPx: 24.0,
                    sminRadiusPx: 30.0
                )

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(Array(items.enumerated()), id: \.element.id) { idx, ws in
                            let isSelected = (layout.state.activeWorkspaceID == ws.id)
                            let isSplitSecondary = (layout.state.secondarySplitWorkspaceID == ws.id)
                            let approxCenter = CGFloat(idx + 1) * (max(geo.size.width, 600) / CGFloat(max(items.count + 1, 2)))
                            let mag = RK4MotionEngine.magneticDockMagnification(
                                itemCenterX: approxCenter,
                                hoverX: hoverX,
                                sigma: 76.0,
                                maxBoost: 0.14
                            )
                            let accent = RheniumPalette.color(fromHex: ws.accent_hex)

                            Button {
                                layout.mutate { $0.activeWorkspaceID = ws.id }
                                blobNormX = Float(idx + 1) / Float(max(items.count + 1, 2))
                                RK4MotionEngine.triggerAlignmentDetentHaptic()
                            } label: {
                                HStack(spacing: 6) {
                                    Image(systemName: ws.symbol)
                                        .font(.system(size: 12, weight: .bold))
                                        .foregroundStyle(isSelected ? Color.black : accent)
                                    Text("\(idx + 1). \(ws.title(for: layout.state.languageMode))")
                                        .font(.system(size: 10.5, weight: isSelected ? .bold : .medium))
                                        .foregroundStyle(isSelected ? Color.black : RheniumPalette.textPrimary)
                                        .lineLimit(1)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 7)
                                .background(
                                    Group {
                                        if isSelected {
                                            accent
                                        } else if isSplitSecondary {
                                            accent.opacity(0.25)
                                        } else {
                                            RheniumPalette.titaniumElev2.opacity(0.75)
                                        }
                                    }
                                )
                                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                                        .strokeBorder(isSelected ? Color.white.opacity(0.45) : accent.opacity(0.28), lineWidth: 0.6)
                                )
                                .scaleEffect(mag)
                                .animation(.interpolatingSpring(stiffness: layout.state.opticalUniforms.rk4Stiffness, damping: layout.state.opticalUniforms.rk4Damping), value: mag)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 14)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.18), lineWidth: 0.6)
            )
            .onContinuousHover { phase in
                switch phase {
                case .active(let pt):
                    hoverX = pt.x
                    blobNormX = Float(min(0.95, max(0.05, pt.x / max(geo.size.width, 1.0))))
                case .ended:
                    hoverX = nil
                }
            }
        }
        .frame(height: 54)
    }
}
