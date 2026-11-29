import SwiftUI
import MetalKit
import simd
import SharedCore

/// Pixel-bound Liquid-Glass elevation slab rendering `DualKawaseBlur.metal` + `LiquidGlassPixelEffect.metal`
/// directly behind content while enforcing exact Concentric Squircle curvature (`R_inner = R_outer - padding`).
public struct LiquidGlassSlab<Content: View>: View {
    public let outerRadius: CGFloat
    public let paddingInset: CGFloat
    public let accentHex: String
    public let elevationDepth: Double
    private let content: Content

    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var cursorUV: SIMD2<Float> = SIMD2<Float>(0.5, 0.25)
    @State private var cursorVelocity: SIMD2<Float> = .zero
    @State private var lastHoverPoint: CGPoint?
    @State private var lastHoverTimestamp: CFTimeInterval = 0

    public init(
        outerRadius: CGFloat = ConcentricGeometry.primarySlabRadius,
        padding: CGFloat = 14.0,
        accentHex: String = "#38BDF8",
        elevationDepth: Double = 1.0,
        @ViewBuilder content: () -> Content
    ) {
        self.outerRadius = outerRadius
        self.paddingInset = padding
        self.accentHex = accentHex
        self.elevationDepth = elevationDepth
        self.content = content()
    }

    public var innerConcentricRadius: CGFloat {
        ConcentricGeometry.innerRadius(outerRadius: outerRadius, padding: paddingInset)
    }

    public var body: some View {
        ZStack {
            MetalLiquidGlassSurfaceRepresentable(
                cursorUV: cursorUV,
                cursorVelocity: cursorVelocity,
                cornerRadiusPx: Float(outerRadius),
                elevationDepth: Float(elevationDepth * layout.state.opticalUniforms.kawaseBlurDepth),
                accentRGBA: RheniumPalette.simdRGBA(fromHex: accentHex, alpha: 0.72),
                optical: layout.state.opticalUniforms
            )
            .allowsHitTesting(false)

            content
                .padding(paddingInset)
                .environment(\.concentricOuterRadius, innerConcentricRadius)
        }
        .clipShape(ConcentricGeometry.continuousShape(radius: outerRadius))
        .overlay(
            ConcentricGeometry.continuousShape(radius: outerRadius)
                .strokeBorder(
                    LinearGradient(
                        colors: [
                            Color.white.opacity(0.28),
                            RheniumPalette.color(fromHex: accentHex).opacity(0.32),
                            Color.white.opacity(0.05)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    lineWidth: 0.65
                )
        )
        .onContinuousHover { phase in
            switch phase {
            case .active(let pt):
                let now = CFAbsoluteTimeGetCurrent()
                if let prev = lastHoverPoint, now - lastHoverTimestamp > 0.002 {
                    let dt = Float(now - lastHoverTimestamp)
                    cursorVelocity = SIMD2<Float>(
                        Float(pt.x - prev.x) / dt,
                        Float(pt.y - prev.y) / dt
                    )
                }
                lastHoverPoint = pt
                lastHoverTimestamp = now
                // Normalize conservatively over typical slab span
                cursorUV = SIMD2<Float>(
                    Float(min(1.0, max(0.0, pt.x / 520.0))),
                    Float(min(1.0, max(0.0, pt.y / 360.0)))
                )
            case .ended:
                cursorVelocity = .zero
            }
        }
    }
}

private struct LiquidGlassUniformsCPU {
    var resolution: SIMD2<Float>
    var cursorUV: SIMD2<Float>
    var cursorVelocity: SIMD2<Float>
    var time: Float
    var ior: Float
    var fresnelPower: Float
    var chromaticDispersion: Float
    var kawaseDepth: Float
    var opticalGrain: Float
    var squircleExponent: Float
    var cornerRadiusPx: Float
    var tintRGBA: SIMD4<Float>
}

@MainActor
private final class LiquidGlassSurfaceRenderer: NSObject, MTKViewDelegate {
    var cursorUV = SIMD2<Float>(0.5, 0.25)
    var cursorVelocity = SIMD2<Float>(0, 0)
    var cornerRadiusPx: Float = 20.0
    var elevationDepth: Float = 1.0
    var accentRGBA = SIMD4<Float>(0.22, 0.74, 0.97, 0.72)
    var optical = OpticalUniformsConfig.factoryDefault

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let ctx = MetalContextSingleton.shared
        ctx.updateKawaseBackdropIfNeeded()

        guard let pso = ctx.liquidGlassPipeline,
              let backdrop = ctx.kawaseBlurredBackdropTexture,
              let queue = ctx.commandQueue,
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }

        let scale = Float(max(1.0, view.drawableSize.width / max(1.0, view.bounds.width)))
        var u = LiquidGlassUniformsCPU(
            resolution: SIMD2<Float>(Float(max(view.drawableSize.width, 16)), Float(max(view.drawableSize.height, 16))),
            cursorUV: cursorUV,
            cursorVelocity: cursorVelocity,
            time: Float(CFAbsoluteTimeGetCurrent().truncatingRemainder(dividingBy: 10000.0)),
            ior: Float(optical.ior),
            fresnelPower: Float(optical.fresnelPower),
            chromaticDispersion: Float(optical.chromaticDispersion),
            kawaseDepth: elevationDepth,
            opticalGrain: Float(optical.opticalGrain),
            squircleExponent: Float(optical.squircleExponent),
            cornerRadiusPx: cornerRadiusPx * scale,
            tintRGBA: accentRGBA
        )

        enc.setRenderPipelineState(pso)
        enc.setFragmentBytes(&u, length: MemoryLayout<LiquidGlassUniformsCPU>.stride, index: 0)
        enc.setFragmentTexture(backdrop, index: 0)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

#if os(macOS)
private struct MetalLiquidGlassSurfaceRepresentable: NSViewRepresentable {
    var cursorUV: SIMD2<Float>
    var cursorVelocity: SIMD2<Float>
    var cornerRadiusPx: Float
    var elevationDepth: Float
    var accentRGBA: SIMD4<Float>
    var optical: OpticalUniformsConfig

    func makeCoordinator() -> LiquidGlassSurfaceRenderer { LiquidGlassSurfaceRenderer() }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        v.layer?.isOpaque = false
        v.preferredFramesPerSecond = 30
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.cursorUV = cursorUV
        context.coordinator.cursorVelocity = cursorVelocity
        context.coordinator.cornerRadiusPx = cornerRadiusPx
        context.coordinator.elevationDepth = elevationDepth
        context.coordinator.accentRGBA = accentRGBA
        context.coordinator.optical = optical
    }
}
#else
private struct MetalLiquidGlassSurfaceRepresentable: UIViewRepresentable {
    var cursorUV: SIMD2<Float>
    var cursorVelocity: SIMD2<Float>
    var cornerRadiusPx: Float
    var elevationDepth: Float
    var accentRGBA: SIMD4<Float>
    var optical: OpticalUniformsConfig

    func makeCoordinator() -> LiquidGlassSurfaceRenderer { LiquidGlassSurfaceRenderer() }

    func makeUIView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        v.isOpaque = false
        v.preferredFramesPerSecond = 30
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.cursorUV = cursorUV
        context.coordinator.cursorVelocity = cursorVelocity
        context.coordinator.cornerRadiusPx = cornerRadiusPx
        context.coordinator.elevationDepth = elevationDepth
        context.coordinator.accentRGBA = accentRGBA
        context.coordinator.optical = optical
    }
}
#endif
