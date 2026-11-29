import SwiftUI
import MetalKit
import simd
import SharedCore

/// Reusable `MTKView` surface running `LiquidSquircleSDF.metal` smooth-min (`smin`) liquid coalescence
/// for both `DynamicOpticalCapsule` and `MorphingSpatialDock`.
public struct MetalSquircleCoalescenceSurface: View {
    public var blobNormX: Float
    public var cornerRadiusPx: Float
    public var sminRadiusPx: Float

    public init(blobNormX: Float = 0.5, cornerRadiusPx: Float = 22.0, sminRadiusPx: Float = 26.0) {
        self.blobNormX = blobNormX
        self.cornerRadiusPx = cornerRadiusPx
        self.sminRadiusPx = sminRadiusPx
    }

    public var body: some View {
        SquircleCoalescenceMTKRepresentable(
            blobNormX: blobNormX,
            cornerRadiusPx: cornerRadiusPx,
            sminRadiusPx: sminRadiusPx,
            squircleExp: Float(StudioLayoutController.shared.state.opticalUniforms.squircleExponent)
        )
        .allowsHitTesting(false)
    }
}

private struct SquircleCoalescenceUniformsCPU {
    var resolution: SIMD2<Float>
    var primaryCenterPx: SIMD2<Float>
    var primaryHalfSizePx: SIMD2<Float>
    var blobCenterPx: SIMD2<Float>
    var blobHalfSizePx: SIMD2<Float>
    var cornerRadiusPx: Float
    var sminRadiusPx: Float
    var squircleExponent: Float
    var time: Float
    var primaryAccent: SIMD4<Float>
    var secondaryAccent: SIMD4<Float>
}

@MainActor
private final class SquircleCoalescenceRenderer: NSObject, MTKViewDelegate {
    var blobNormX: Float = 0.5
    var cornerRadiusPx: Float = 22.0
    var sminRadiusPx: Float = 26.0
    var squircleExp: Float = 4.4

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let ctx = MetalContextSingleton.shared
        guard let pso = ctx.liquidSquirclePipeline,
              let queue = ctx.commandQueue,
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }

        let w = Float(max(view.drawableSize.width, 32))
        let h = Float(max(view.drawableSize.height, 24))
        let scale = Float(max(1.0, view.drawableSize.width / max(1.0, view.bounds.width)))

        var u = SquircleCoalescenceUniformsCPU(
            resolution: SIMD2<Float>(w, h),
            primaryCenterPx: SIMD2<Float>(w * 0.5, h * 0.5),
            primaryHalfSizePx: SIMD2<Float>(w * 0.5 - 3.0 * scale, h * 0.5 - 3.0 * scale),
            blobCenterPx: SIMD2<Float>(w * min(0.92, max(0.08, blobNormX)), h * 0.5),
            blobHalfSizePx: SIMD2<Float>(54.0 * scale, h * 0.46),
            cornerRadiusPx: cornerRadiusPx * scale,
            sminRadiusPx: sminRadiusPx * scale,
            squircleExponent: squircleExp,
            time: Float(CFAbsoluteTimeGetCurrent().truncatingRemainder(dividingBy: 10000.0)),
            primaryAccent: SIMD4<Float>(0.463, 0.725, 0.0, 1.0),
            secondaryAccent: SIMD4<Float>(0.220, 0.741, 0.973, 1.0)
        )

        enc.setRenderPipelineState(pso)
        enc.setFragmentBytes(&u, length: MemoryLayout<SquircleCoalescenceUniformsCPU>.stride, index: 0)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

#if os(macOS)
private struct SquircleCoalescenceMTKRepresentable: NSViewRepresentable {
    var blobNormX: Float
    var cornerRadiusPx: Float
    var sminRadiusPx: Float
    var squircleExp: Float

    func makeCoordinator() -> SquircleCoalescenceRenderer { SquircleCoalescenceRenderer() }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        v.layer?.isOpaque = false
        v.preferredFramesPerSecond = 60
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.blobNormX = blobNormX
        context.coordinator.cornerRadiusPx = cornerRadiusPx
        context.coordinator.sminRadiusPx = sminRadiusPx
        context.coordinator.squircleExp = squircleExp
    }
}
#else
private struct SquircleCoalescenceMTKRepresentable: UIViewRepresentable {
    var blobNormX: Float
    var cornerRadiusPx: Float
    var sminRadiusPx: Float
    var squircleExp: Float

    func makeCoordinator() -> SquircleCoalescenceRenderer { SquircleCoalescenceRenderer() }

    func makeUIView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        v.isOpaque = false
        v.preferredFramesPerSecond = 60
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.blobNormX = blobNormX
        context.coordinator.cornerRadiusPx = cornerRadiusPx
        context.coordinator.sminRadiusPx = sminRadiusPx
        context.coordinator.squircleExp = squircleExp
    }
}
#endif

/// Top Dynamic Optical Capsule powered by `LiquidSquircleSDF.metal` providing live M3 Pro telemetry,
/// 1-click Floating Desktop Widgets toggle, Split-View toggle, `Cmd+K` palette, and `EN (LTR) <-> AR (RTL)` mirroring.
public struct DynamicOpticalCapsule: View {
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @ObservedObject private var floatingDesktop = DesktopFloatingWidgetController.shared

    public var onToggleDesktopWidgets: () -> Void
    public var onToggleSplitPane: () -> Void

    @State private var hoverNormX: Float = 0.5

    public init(
        onToggleDesktopWidgets: @escaping () -> Void,
        onToggleSplitPane: @escaping () -> Void
    ) {
        self.onToggleDesktopWidgets = onToggleDesktopWidgets
        self.onToggleSplitPane = onToggleSplitPane
    }

    public var body: some View {
        ZStack {
            MetalSquircleCoalescenceSurface(blobNormX: hoverNormX, cornerRadiusPx: 22.0, sminRadiusPx: 28.0)

            HStack(spacing: 12) {
                // Traffic light clearance on frameless macOS window
                Spacer().frame(width: 58)

                HStack(spacing: 7) {
                    Circle()
                        .fill(RheniumPalette.emerald)
                        .frame(width: 7, height: 7)
                    Text("RHENIUM v1.0")
                        .font(.system(size: 12, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Text(layout.localized("SOVEREIGN SPATIAL OS", "نظام التشغيل المكاني السيادي"))
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                }

                Divider().frame(height: 16).overlay(Color.white.opacity(0.14))

                // Live M3 Pro Hardware Readout
                HStack(spacing: 10) {
                    Label(
                        "\(telemetry.latest.deviceName) · \(String(format: "%.1f/%.0f GB", telemetry.latest.usedMemoryGB, telemetry.latest.physicalMemoryGB))",
                        systemImage: "memorychip"
                    )
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(RheniumPalette.textPrimary)
                    .monospacedDigit()

                    Text("\(String(format: "%.0f FPS · %.2f ms", telemetry.latest.compositorFPS, telemetry.latest.frameTimeMs))")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                        .monospacedDigit()

                    Text("NVMe \(String(format: "%.0f GiB Free", telemetry.latest.nvmeFreeGiB))")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textSecondary)
                        .monospacedDigit()
                }

                Spacer()

                // Action Capsules
                HStack(spacing: 8) {
                    Button(action: onToggleSplitPane) {
                        HStack(spacing: 4) {
                            Image(systemName: "rectangle.split.2x1.fill")
                            Text(layout.state.secondarySplitWorkspaceID == nil
                                 ? layout.localized("Split View", "تقسيم العرض")
                                 : layout.localized("Single Pane", "عرض مفرد"))
                        }
                        .font(.system(size: 10.5, weight: .semibold))
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(
                            (layout.state.secondarySplitWorkspaceID != nil ? RheniumPalette.cryoCyan : RheniumPalette.titaniumElev2)
                                .opacity(0.85)
                        )
                        .foregroundStyle(layout.state.secondarySplitWorkspaceID != nil ? Color.black : RheniumPalette.textPrimary)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button(action: onToggleDesktopWidgets) {
                        HStack(spacing: 4) {
                            Image(systemName: "pip.enter")
                            Text(floatingDesktop.isFloatingVisible
                                 ? layout.localized("Desktop Widgets: ON", "ودجت سطح المكتب: مفعل")
                                 : layout.localized("Float Desktop Widgets", "تعويم ودجت سطح المكتب"))
                        }
                        .font(.system(size: 10.5, weight: .bold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            (floatingDesktop.isFloatingVisible ? RheniumPalette.emerald : RheniumPalette.titaniumElev2)
                                .opacity(0.92)
                        )
                        .foregroundStyle(floatingDesktop.isFloatingVisible ? Color.black : RheniumPalette.emerald)
                        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        layout.mutate { $0.showFloatingTelemetryLoupe.toggle() }
                    } label: {
                        Image(systemName: "waveform.path.ecg")
                            .font(.system(size: 11, weight: .bold))
                            .padding(6)
                            .background(RheniumPalette.titaniumElev2)
                            .foregroundStyle(layout.state.showFloatingTelemetryLoupe ? RheniumPalette.cryoCyan : RheniumPalette.textMuted)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        layout.showCommandPalette.toggle()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "command")
                            Text("K")
                        }
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(RheniumPalette.titaniumElev2)
                        .foregroundStyle(RheniumPalette.textPrimary)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        layout.toggleLanguage()
                        RK4MotionEngine.triggerAlignmentDetentHaptic()
                    } label: {
                        Text(layout.state.languageMode.displayBadge)
                            .font(.system(size: 10.5, weight: .bold))
                            .padding(.horizontal, 9)
                            .padding(.vertical, 5)
                            .background(RheniumPalette.cryoCyan.opacity(0.22))
                            .foregroundStyle(RheniumPalette.cryoCyan)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 14)
        }
        .frame(height: 46)
        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(Color.white.opacity(0.18), lineWidth: 0.6)
        )
        .onContinuousHover { phase in
            if case .active(let pt) = phase {
                hoverNormX = Float(min(0.95, max(0.05, pt.x / 1460.0)))
            }
        }
    }
}
