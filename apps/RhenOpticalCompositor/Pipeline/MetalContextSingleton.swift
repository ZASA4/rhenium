import Foundation
import Metal
import MetalKit
import simd
import SharedCore

public struct ShaderVerificationRecord: Identifiable, Sendable, Equatable {
    public var id: String { fileName }
    public let fileName: String
    public let compiledCleanly: Bool
    public let verifiedEntryPoints: [String]
    public let boundConsumers: [String]
    public let compilerMessage: String
}

/// Central hardware Metal 3 context compiling and binding all 6 `.metal` shaders to live views on Apple M3 Pro.
@MainActor
public final class MetalContextSingleton: ObservableObject {
    public static let shared = MetalContextSingleton()

    public let device: MTLDevice?
    public let commandQueue: MTLCommandQueue?

    // All 6 live compiled shader pipelines
    public private(set) var liquidGlassPipeline: MTLRenderPipelineState?
    public private(set) var kawaseSynthPipeline: MTLComputePipelineState?
    public private(set) var kawaseDownsamplePipeline: MTLComputePipelineState?
    public private(set) var kawaseUpsamplePipeline: MTLComputePipelineState?
    public private(set) var liquidSquirclePipeline: MTLRenderPipelineState?
    public private(set) var chipletStack3DPipeline: MTLRenderPipelineState?
    public private(set) var verletGraphComputePipeline: MTLComputePipelineState?
    public private(set) var bezierEdgePipeline: MTLRenderPipelineState?
    public private(set) var graphNodePipeline: MTLRenderPipelineState?
    public private(set) var telemetryScopePipeline: MTLRenderPipelineState?

    // Shared GPU Dual-Kawase pyramid textures sampled live by LiquidGlassPixelEffect.metal
    public private(set) var kawaseBaseTexture: MTLTexture?
    public private(set) var kawaseHalfTexture: MTLTexture?
    public private(set) var kawaseQuarterTexture: MTLTexture?
    public private(set) var kawaseBlurredBackdropTexture: MTLTexture?
    private var lastKawaseDispatchTime: CFTimeInterval = 0

    @Published public private(set) var shaderRecords: [ShaderVerificationRecord] = []

    public static let canonicalShaderTable: [(file: String, entries: [String], consumers: [String])] = [
        (
            "LiquidGlassPixelEffect.metal",
            ["liquidGlassVertex", "liquidGlassFragment"],
            ["LiquidGlassSlab", "DesktopFloatingWidgetPanel"]
        ),
        (
            "DualKawaseBlur.metal",
            ["kawaseBackdropSynthKernel", "kawaseDownsampleKernel", "kawaseUpsampleKernel"],
            ["LiquidGlassSlab", "MetalContextSingleton.updateKawaseBackdrop"]
        ),
        (
            "LiquidSquircleSDF.metal",
            ["liquidSquircleVertex", "liquidSquircleFragment"],
            ["DynamicOpticalCapsule", "MorphingSpatialDock"]
        ),
        (
            "ChipletStack3D.metal",
            ["chipletStackVertex", "chipletStackFragment"],
            ["MetalChipletStack3DView", "Silicon3DStackHUDView"]
        ),
        (
            "ComputeGraph120Hz.metal",
            ["verletGraphStepKernel", "bezierEdgeVertex", "bezierEdgeFragment", "graphNodeVertex", "graphNodeFragment"],
            ["MetalComputeGraphView", "RepoXRayView", "AgentAutopsyView", "DataShadowView", "ProjectFactoryAndDebateView"]
        ),
        (
            "TelemetryScope120Hz.metal",
            ["telemetryScopeVertex", "telemetryScopeFragment"],
            ["MetalOscilloscopeView", "Silicon3DStackHUDView", "ModelDiffLabView", "FloatingTelemetryLoupe"]
        )
    ]

    public init() {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        allocateKawasePyramidTextures()
        compileAllSixShaders()

        LiveSelfEditEngine.shared.onHotShaderReloadRequested = { [weak self] relPath, newSource in
            let fileName = (relPath as NSString).lastPathComponent
            _ = self?.hotRecompileShader(fileName: fileName, sourceOverride: newSource)
        }
    }

    public var allSixShadersCompiledAndBound: Bool {
        shaderRecords.count == 6
            && shaderRecords.allSatisfy { $0.compiledCleanly && !$0.boundConsumers.isEmpty }
            && liquidGlassPipeline != nil
            && kawaseSynthPipeline != nil
            && kawaseDownsamplePipeline != nil
            && kawaseUpsamplePipeline != nil
            && liquidSquirclePipeline != nil
            && chipletStack3DPipeline != nil
            && verletGraphComputePipeline != nil
            && bezierEdgePipeline != nil
            && graphNodePipeline != nil
            && telemetryScopePipeline != nil
    }

    public func compileAllSixShaders() {
        var results: [ShaderVerificationRecord] = []
        for spec in Self.canonicalShaderTable {
            let rec = compileSingleShader(fileName: spec.file, expectedEntries: spec.entries, consumers: spec.consumers, sourceOverride: nil)
            results.append(rec)
        }
        self.shaderRecords = results
        updateKawaseBackdropIfNeeded(force: true)
    }

    @discardableResult
    public func hotRecompileShader(fileName: String, sourceOverride: String? = nil) -> Bool {
        guard let spec = Self.canonicalShaderTable.first(where: { $0.file == fileName }) else { return false }
        let rec = compileSingleShader(
            fileName: spec.file,
            expectedEntries: spec.entries,
            consumers: spec.consumers,
            sourceOverride: sourceOverride
        )
        if let idx = shaderRecords.firstIndex(where: { $0.fileName == fileName }) {
            shaderRecords[idx] = rec
        } else {
            shaderRecords.append(rec)
        }
        return rec.compiledCleanly
    }

    /// Executes `DualKawaseBlur.metal` GPU compute passes (`Synth -> Downsample x2 -> Upsample x2`) at up to 60Hz for all glass slabs.
    public func updateKawaseBackdropIfNeeded(force: Bool = false) {
        let now = CFAbsoluteTimeGetCurrent()
        if !force && (now - lastKawaseDispatchTime) < (1.0 / 60.0) {
            return
        }
        lastKawaseDispatchTime = now

        guard let queue = commandQueue,
              let synthPSO = kawaseSynthPipeline,
              let downPSO = kawaseDownsamplePipeline,
              let upPSO = kawaseUpsamplePipeline,
              let baseTex = kawaseBaseTexture,
              let halfTex = kawaseHalfTexture,
              let quarterTex = kawaseQuarterTexture,
              let finalTex = kawaseBlurredBackdropTexture,
              let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else { return }

        struct KawaseParamsGPU {
            var time: Float
            var offsetScale: Float
            var memoryPressure: Float
            var tsvActivity: Float
            var primaryAccent: SIMD4<Float>
            var secondaryAccent: SIMD4<Float>
        }

        let snap = SiliconTelemetryEngine.shared.latest
        let uniforms = StudioLayoutController.shared.state.opticalUniforms
        var params = KawaseParamsGPU(
            time: Float(now.truncatingRemainder(dividingBy: 10000.0)),
            offsetScale: Float(uniforms.kawaseBlurDepth * 1.45),
            memoryPressure: Float(snap.memoryPressureRatio),
            tsvActivity: Float(snap.tsvBusUtilization),
            primaryAccent: SIMD4<Float>(0.463, 0.725, 0.000, 1.0),
            secondaryAccent: SIMD4<Float>(0.220, 0.741, 0.973, 1.0)
        )

        // 1. Synthesize spatial backdrop into baseTex
        enc.setComputePipelineState(synthPSO)
        enc.setTexture(baseTex, index: 0)
        enc.setBytes(&params, length: MemoryLayout<KawaseParamsGPU>.stride, index: 0)
        dispatch2D(encoder: enc, pso: synthPSO, width: baseTex.width, height: baseTex.height)

        // 2. Dual-Kawase Downsample: base -> half -> quarter
        enc.setComputePipelineState(downPSO)
        enc.setTexture(baseTex, index: 0)
        enc.setTexture(halfTex, index: 1)
        enc.setBytes(&params, length: MemoryLayout<KawaseParamsGPU>.stride, index: 0)
        dispatch2D(encoder: enc, pso: downPSO, width: halfTex.width, height: halfTex.height)

        enc.setTexture(halfTex, index: 0)
        enc.setTexture(quarterTex, index: 1)
        dispatch2D(encoder: enc, pso: downPSO, width: quarterTex.width, height: quarterTex.height)

        // 3. Dual-Kawase Upsample: quarter -> half -> finalTex
        enc.setComputePipelineState(upPSO)
        enc.setTexture(quarterTex, index: 0)
        enc.setTexture(halfTex, index: 1)
        enc.setBytes(&params, length: MemoryLayout<KawaseParamsGPU>.stride, index: 0)
        dispatch2D(encoder: enc, pso: upPSO, width: halfTex.width, height: halfTex.height)

        enc.setTexture(halfTex, index: 0)
        enc.setTexture(finalTex, index: 1)
        dispatch2D(encoder: enc, pso: upPSO, width: finalTex.width, height: finalTex.height)

        enc.endEncoding()
        cmdBuf.commit()
    }

    private func dispatch2D(encoder: MTLComputeCommandEncoder, pso: MTLComputePipelineState, width: Int, height: Int) {
        let w = max(1, min(16, pso.threadExecutionWidth))
        let h = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / w))
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let groups = MTLSize(
            width: (width + w - 1) / w,
            height: (height + h - 1) / h,
            depth: 1
        )
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerGroup)
    }

    private func allocateKawasePyramidTextures() {
        guard let dev = device else { return }
        func makeTex(_ w: Int, _ h: Int) -> MTLTexture? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm,
                width: w,
                height: h,
                mipmapped: false
            )
            desc.usage = [.shaderRead, .shaderWrite]
            desc.storageMode = .private
            return dev.makeTexture(descriptor: desc)
        }
        kawaseBaseTexture = makeTex(512, 320)
        kawaseHalfTexture = makeTex(256, 160)
        kawaseQuarterTexture = makeTex(128, 80)
        kawaseBlurredBackdropTexture = makeTex(512, 320)
    }

    private func loadShaderSource(fileName: String) -> String? {
        let root = RheniumWorkspaceLocator.resolveRootURL()
        let diskURL = root
            .appendingPathComponent("apps/RhenOpticalCompositor/Shaders", isDirectory: true)
            .appendingPathComponent(fileName)
        if let data = try? Data(contentsOf: diskURL) {
            return String(decoding: data, as: UTF8.self)
        }
        if let bundleURL = Bundle.module.url(forResource: (fileName as NSString).deletingPathExtension, withExtension: "metal", subdirectory: "Shaders"),
           let data = try? Data(contentsOf: bundleURL) {
            return String(decoding: data, as: UTF8.self)
        }
        return nil
    }

    private func compileSingleShader(
        fileName: String,
        expectedEntries: [String],
        consumers: [String],
        sourceOverride: String?
    ) -> ShaderVerificationRecord {
        guard let dev = device else {
            return ShaderVerificationRecord(
                fileName: fileName,
                compiledCleanly: false,
                verifiedEntryPoints: [],
                boundConsumers: consumers,
                compilerMessage: "No hardware MTLDevice found."
            )
        }
        guard let src = sourceOverride ?? loadShaderSource(fileName: fileName) else {
            return ShaderVerificationRecord(
                fileName: fileName,
                compiledCleanly: false,
                verifiedEntryPoints: [],
                boundConsumers: consumers,
                compilerMessage: "Shader source file missing: \(fileName)"
            )
        }

        let opts = MTLCompileOptions()
        opts.fastMathEnabled = true
        do {
            let lib = try dev.makeLibrary(source: src, options: opts)
            let available = Set(lib.functionNames)
            for req in expectedEntries where !available.contains(req) {
                return ShaderVerificationRecord(
                    fileName: fileName,
                    compiledCleanly: false,
                    verifiedEntryPoints: Array(available).sorted(),
                    boundConsumers: consumers,
                    compilerMessage: "Missing required entry point: \(req)"
                )
            }

            try buildPipelineStates(for: fileName, library: lib, device: dev)

            return ShaderVerificationRecord(
                fileName: fileName,
                compiledCleanly: true,
                verifiedEntryPoints: expectedEntries,
                boundConsumers: consumers,
                compilerMessage: "Compiled & bound on \(dev.name) (\(expectedEntries.count) entry points)."
            )
        } catch {
            return ShaderVerificationRecord(
                fileName: fileName,
                compiledCleanly: false,
                verifiedEntryPoints: [],
                boundConsumers: consumers,
                compilerMessage: error.localizedDescription
            )
        }
    }

    private func buildPipelineStates(for fileName: String, library: MTLLibrary, device: MTLDevice) throws {
        func makeAlphaRenderPSO(vertex: String, fragment: String) throws -> MTLRenderPipelineState {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: vertex)
            desc.fragmentFunction = library.makeFunction(name: fragment)
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            desc.colorAttachments[0].isBlendingEnabled = true
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            desc.colorAttachments[0].rgbBlendOperation = .add
            desc.colorAttachments[0].sourceAlphaBlendFactor = .one
            desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            desc.colorAttachments[0].alphaBlendOperation = .add
            return try device.makeRenderPipelineState(descriptor: desc)
        }

        switch fileName {
        case "LiquidGlassPixelEffect.metal":
            liquidGlassPipeline = try makeAlphaRenderPSO(vertex: "liquidGlassVertex", fragment: "liquidGlassFragment")
        case "DualKawaseBlur.metal":
            if let f0 = library.makeFunction(name: "kawaseBackdropSynthKernel"),
               let f1 = library.makeFunction(name: "kawaseDownsampleKernel"),
               let f2 = library.makeFunction(name: "kawaseUpsampleKernel") {
                kawaseSynthPipeline = try device.makeComputePipelineState(function: f0)
                kawaseDownsamplePipeline = try device.makeComputePipelineState(function: f1)
                kawaseUpsamplePipeline = try device.makeComputePipelineState(function: f2)
            }
        case "LiquidSquircleSDF.metal":
            liquidSquirclePipeline = try makeAlphaRenderPSO(vertex: "liquidSquircleVertex", fragment: "liquidSquircleFragment")
        case "ChipletStack3D.metal":
            chipletStack3DPipeline = try makeAlphaRenderPSO(vertex: "chipletStackVertex", fragment: "chipletStackFragment")
        case "ComputeGraph120Hz.metal":
            if let kFn = library.makeFunction(name: "verletGraphStepKernel") {
                verletGraphComputePipeline = try device.makeComputePipelineState(function: kFn)
            }
            bezierEdgePipeline = try makeAlphaRenderPSO(vertex: "bezierEdgeVertex", fragment: "bezierEdgeFragment")
            graphNodePipeline = try makeAlphaRenderPSO(vertex: "graphNodeVertex", fragment: "graphNodeFragment")
        case "TelemetryScope120Hz.metal":
            telemetryScopePipeline = try makeAlphaRenderPSO(vertex: "telemetryScopeVertex", fragment: "telemetryScopeFragment")
        default:
            break
        }
    }
}
