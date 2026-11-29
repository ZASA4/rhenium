import SwiftUI
import MetalKit
import simd
import SharedCore

public struct ChipletDieDescriptor: Identifiable, Sendable, Equatable {
    public var id: Int { dieIndex }
    public let dieIndex: Int
    public let codeName: String
    public let titleEN: String
    public let titleAR: String
    public let subsystem: String
    public let accentHex: String
    public let summary: String
}

public enum ChipletStackCatalog {
    public static let sevenDies: [ChipletDieDescriptor] = [
        .init(dieIndex: 0, codeName: "DIE-0 · NVMe VAULT", titleEN: "NVMe 16KB Bit-Plane Vault", titleAR: "خزنة مستويات البت ١٦ك.ب", subsystem: "rhen_core::bitplane_io", accentHex: "#38BDF8", summary: "16KB page-aligned P0..P3 super-blocks + SHA-256 Merkle pages + MTLIOCommandQueue."),
        .init(dieIndex: 1, codeName: "DIE-1 · LUT-GEMM", titleEN: "Fused Bit-Serial LUT-GEMM", titleAR: "نواة الضرب الجدولي المدمجة", subsystem: "rhen_core::lut_gemm", accentHex: "#76B900", summary: "No FP16 unpack, Top-1% FP16 outlier lanes, fixed-tree bit-exact GPU determinism."),
        .init(dieIndex: 2, codeName: "DIE-2 · CoW KV-TREE", titleEN: "Copy-on-Write Paged KV-Tree", titleAR: "شجرة الذاكرة المؤقتة المنسوخة عند الكتابة", subsystem: "rhen_cc::cow_kv_tree", accentHex: "#38BDF8", summary: "Zero-copy shared 16KB prefix pages across parallel multi-agent debate & counterfactual branches."),
        .init(dieIndex: 3, codeName: "DIE-3 · WHITEBOX PROBES", titleEN: "EigenVault Residual Probes", titleAR: "مجسات الفضاء الجزئي واليقين", subsystem: "rhen_core::whitebox_probes", accentHex: "#F59E0B", summary: "Epistemic uncertainty entropy triggers P2..P3 streaming + orthogonal steering + injection filter."),
        .init(dieIndex: 4, codeName: "DIE-4 · SYMBOLIC PDA", titleEN: "Compiled PDA + E-Graph/CEGIS", titleAR: "آلة الدفع المترجمة والإشباع الصوري", subsystem: "symbolic_engine::cegis", accentHex: "#76B900", summary: "Zero-probability illegal token masking + TaintWire slice graph + Zero-Expert WASM skill bypass."),
        .init(dieIndex: 5, codeName: "DIE-5 · ZERO-AI TCB", titleEN: "rhen-verify (<1,500 LOC C++20)", titleAR: "النواة المصغرة للتحقق بدون ذكاء اصطناعي", subsystem: "rhen-verify::microkernel", accentHex: "#E2E8F0", summary: "Pure C++20 formal microkernel bifurcating Cryptographic Integrity from Mathematical Correctness."),
        .init(dieIndex: 6, codeName: "DIE-6 · MISHKAT 120HZ", titleEN: "Pixel-Bound Optical Compositor", titleAR: "المؤلف البصري الزجاجي ١٢٠ هرتز", subsystem: "RhenOpticalCompositor", accentHex: "#38BDF8", summary: "Snell IOR=1.48 Liquid Glass, Dual-Kawase Z-blur, Concentric Squircles, RK4 spring physics.")
    ]
}

/// Interactive 120Hz 3D Vertical Silicon Stack powered live by `ChipletStack3D.metal` with orbit drag, zoom, and click-to-select die.
public struct MetalChipletStack3DView: View {
    @Binding public var selectedDieIndex: Int
    @State private var yawRadians: Float = -0.58
    @State private var pitchRadians: Float = 0.36
    @State private var zoom: Float = 1.05
    @State private var dragStartYaw: Float = -0.58
    @State private var dragStartPitch: Float = 0.36
    @State private var isDragging: Bool = false

    public init(selectedDieIndex: Binding<Int>) {
        self._selectedDieIndex = selectedDieIndex
    }

    public var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .bottomLeading) {
                ChipletStackMTKRepresentable(
                    selectedDieIndex: selectedDieIndex,
                    yawRadians: yawRadians,
                    pitchRadians: pitchRadians,
                    zoom: zoom,
                    autoSpin: !isDragging
                )
                .gesture(
                    DragGesture(minimumDistance: 2)
                        .onChanged { val in
                            if !isDragging {
                                isDragging = true
                                dragStartYaw = yawRadians
                                dragStartPitch = pitchRadians
                            }
                            yawRadians = dragStartYaw + Float(val.translation.width) * 0.0085
                            pitchRadians = min(1.15, max(-0.85, dragStartPitch + Float(val.translation.height) * 0.0065))
                        }
                        .onEnded { _ in
                            isDragging = false
                        }
                )
                .simultaneousGesture(
                    SpatialTapGesture()
                        .onEnded { event in
                            let normalizedY = 1.0 - (event.location.y / max(geo.size.height, 1.0))
                            let mappedDie = min(6, max(0, Int((normalizedY * 7.0).rounded(.down))))
                            selectedDieIndex = mappedDie
                            RK4MotionEngine.triggerAlignmentDetentHaptic()
                        }
                )

                HStack(spacing: 8) {
                    Button {
                        zoom = min(1.85, zoom + 0.15)
                    } label: {
                        Image(systemName: "plus.magnifyingglass")
                            .font(.system(size: 11, weight: .semibold))
                            .padding(6)
                            .background(RheniumPalette.titaniumElev2.opacity(0.88))
                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        zoom = max(0.68, zoom - 0.15)
                    } label: {
                        Image(systemName: "minus.magnifyingglass")
                            .font(.system(size: 11, weight: .semibold))
                            .padding(6)
                            .background(RheniumPalette.titaniumElev2.opacity(0.88))
                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        yawRadians = -0.58
                        pitchRadians = 0.36
                        zoom = 1.05
                    } label: {
                        Text("RESET ORBIT")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 6)
                            .background(RheniumPalette.titaniumElev2.opacity(0.88))
                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
                .foregroundStyle(RheniumPalette.textSecondary)
                .padding(10)
            }
        }
    }
}

private struct ChipletStackUniformsCPU {
    var resolution: SIMD2<Float>
    var time: Float
    var yawRadians: Float
    var pitchRadians: Float
    var zoom: Float
    var selectedDieIndex: Int32
    var tsvGlowIntensity: Float
    var memoryPressure: Float
    var gpuUtilization: Float
    var dieActivities: (Float, Float, Float, Float, Float, Float, Float, Float)
}

@MainActor
private final class ChipletStackRenderer: NSObject, MTKViewDelegate {
    var selectedDieIndex: Int = 1
    var yawRadians: Float = -0.58
    var pitchRadians: Float = 0.36
    var zoom: Float = 1.05
    var autoSpin: Bool = true
    private var spinAccum: Float = 0

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let ctx = MetalContextSingleton.shared
        guard let pso = ctx.chipletStack3DPipeline,
              let queue = ctx.commandQueue,
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }

        SiliconTelemetryEngine.shared.recordRenderedFrame()
        let snap = SiliconTelemetryEngine.shared.latest
        let opt = StudioLayoutController.shared.state.opticalUniforms
        let now = Float(CFAbsoluteTimeGetCurrent().truncatingRemainder(dividingBy: 10000.0))
        if autoSpin {
            spinAccum += 0.0045
        }

        let memP = Float(snap.memoryPressureRatio)
        let tsvP = Float(snap.tsvBusUtilization)
        var uniforms = ChipletStackUniformsCPU(
            resolution: SIMD2<Float>(Float(max(view.drawableSize.width, 16)), Float(max(view.drawableSize.height, 16))),
            time: now,
            yawRadians: yawRadians + spinAccum,
            pitchRadians: pitchRadians,
            zoom: zoom,
            selectedDieIndex: Int32(selectedDieIndex),
            tsvGlowIntensity: Float(opt.tsvGlowIntensity),
            memoryPressure: memP,
            gpuUtilization: tsvP,
            dieActivities: (
                0.42 + 0.35 * memP,
                0.68 + 0.25 * tsvP,
                0.55 + 0.30 * memP,
                0.48 + 0.28 * abs(sin(now * 0.9)),
                0.62 + 0.22 * tsvP,
                0.85,
                0.92,
                0.0
            )
        )

        enc.setRenderPipelineState(pso)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<ChipletStackUniformsCPU>.stride, index: 0)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

#if os(macOS)
private struct ChipletStackMTKRepresentable: NSViewRepresentable {
    var selectedDieIndex: Int
    var yawRadians: Float
    var pitchRadians: Float
    var zoom: Float
    var autoSpin: Bool

    func makeCoordinator() -> ChipletStackRenderer { ChipletStackRenderer() }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        v.preferredFramesPerSecond = 120
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.selectedDieIndex = selectedDieIndex
        context.coordinator.yawRadians = yawRadians
        context.coordinator.pitchRadians = pitchRadians
        context.coordinator.zoom = zoom
        context.coordinator.autoSpin = autoSpin
    }
}
#else
private struct ChipletStackMTKRepresentable: UIViewRepresentable {
    var selectedDieIndex: Int
    var yawRadians: Float
    var pitchRadians: Float
    var zoom: Float
    var autoSpin: Bool

    func makeCoordinator() -> ChipletStackRenderer { ChipletStackRenderer() }

    func makeUIView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        v.preferredFramesPerSecond = 120
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        return v
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.selectedDieIndex = selectedDieIndex
        context.coordinator.yawRadians = yawRadians
        context.coordinator.pitchRadians = pitchRadians
        context.coordinator.zoom = zoom
        context.coordinator.autoSpin = autoSpin
    }
}
#endif
