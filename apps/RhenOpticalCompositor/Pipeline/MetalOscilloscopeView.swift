import SwiftUI
import MetalKit
import simd

public enum TelemetryScopeMode: UInt32, Sendable {
    case dualPhosphorWaveforms = 0
    case activationDriftSpectrogram = 1
    case memoryResidencyHeatmap = 2
}

/// 120Hz Nsight-grade multi-channel phosphor oscilloscope & drift spectrogram powered live by `TelemetryScope120Hz.metal`.
public struct MetalOscilloscopeView: View {
    public let seriesA: [Float]
    public let seriesB: [Float]
    public let mode: TelemetryScopeMode
    public let channelAHex: String
    public let channelBHex: String

    public init(
        seriesA: [Float],
        seriesB: [Float] = [],
        mode: TelemetryScopeMode = .dualPhosphorWaveforms,
        channelAHex: String = "#76B900",
        channelBHex: String = "#38BDF8"
    ) {
        self.seriesA = seriesA
        self.seriesB = seriesB.isEmpty ? seriesA.map { $0 * 0.65 } : seriesB
        self.mode = mode
        self.channelAHex = channelAHex
        self.channelBHex = channelBHex
    }

    public var body: some View {
        OscilloscopeMTKRepresentable(
            seriesA: seriesA,
            seriesB: seriesB,
            mode: mode,
            channelAColor: RheniumPalette.simdRGBA(fromHex: channelAHex, alpha: 1.0),
            channelBColor: RheniumPalette.simdRGBA(fromHex: channelBHex, alpha: 1.0)
        )
    }
}

private struct TelemetryScopeUniformsCPU {
    var resolution: SIMD2<Float>
    var time: Float
    var sampleCount: UInt32
    var mode: UInt32
    var channelAColor: SIMD4<Float>
    var channelBColor: SIMD4<Float>
}

@MainActor
private final class OscilloscopeRenderer: NSObject, MTKViewDelegate {
    var seriesA: [Float] = Array(repeating: 0.5, count: 64)
    var seriesB: [Float] = Array(repeating: 0.3, count: 64)
    var mode: TelemetryScopeMode = .dualPhosphorWaveforms
    var channelAColor = SIMD4<Float>(0.463, 0.725, 0.0, 1.0)
    var channelBColor = SIMD4<Float>(0.220, 0.741, 0.973, 1.0)

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let ctx = MetalContextSingleton.shared
        guard let pso = ctx.telemetryScopePipeline,
              let queue = ctx.commandQueue,
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }

        let count = min(256, min(seriesA.count, seriesB.count))
        guard count > 1 else {
            enc.endEncoding()
            return
        }

        let sliceA = Array(seriesA.suffix(count))
        let sliceB = Array(seriesB.suffix(count))
        var uniforms = TelemetryScopeUniformsCPU(
            resolution: SIMD2<Float>(Float(max(view.drawableSize.width, 16)), Float(max(view.drawableSize.height, 16))),
            time: Float(CFAbsoluteTimeGetCurrent().truncatingRemainder(dividingBy: 10000.0)),
            sampleCount: UInt32(count),
            mode: mode.rawValue,
            channelAColor: channelAColor,
            channelBColor: channelBColor
        )

        enc.setRenderPipelineState(pso)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<TelemetryScopeUniformsCPU>.stride, index: 0)
        sliceA.withUnsafeBytes { ptr in
            enc.setFragmentBytes(ptr.baseAddress!, length: ptr.count, index: 1)
        }
        sliceB.withUnsafeBytes { ptr in
            enc.setFragmentBytes(ptr.baseAddress!, length: ptr.count, index: 2)
        }
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

#if os(macOS)
private struct OscilloscopeMTKRepresentable: NSViewRepresentable {
    var seriesA: [Float]
    var seriesB: [Float]
    var mode: TelemetryScopeMode
    var channelAColor: SIMD4<Float>
    var channelBColor: SIMD4<Float>

    func makeCoordinator() -> OscilloscopeRenderer { OscilloscopeRenderer() }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0.015, green: 0.022, blue: 0.032, alpha: 1.0)
        v.preferredFramesPerSecond = 60
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.seriesA = seriesA
        context.coordinator.seriesB = seriesB
        context.coordinator.mode = mode
        context.coordinator.channelAColor = channelAColor
        context.coordinator.channelBColor = channelBColor
    }
}
#else
private struct OscilloscopeMTKRepresentable: UIViewRepresentable {
    var seriesA: [Float]
    var seriesB: [Float]
    var mode: TelemetryScopeMode
    var channelAColor: SIMD4<Float>
    var channelBColor: SIMD4<Float>

    func makeCoordinator() -> OscilloscopeRenderer { OscilloscopeRenderer() }

    func makeUIView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0.015, green: 0.022, blue: 0.032, alpha: 1.0)
        v.preferredFramesPerSecond = 60
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.seriesA = seriesA
        context.coordinator.seriesB = seriesB
        context.coordinator.mode = mode
        context.coordinator.channelAColor = channelAColor
        context.coordinator.channelBColor = channelBColor
    }
}
#endif
