import SwiftUI
import MetalKit
import simd
import SharedCore

public struct SpatialGraphNodeItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let initialPosition: SIMD2<Float>
    public let accentHex: String
    public let radius: Float
    public let pinned: Bool

    public init(
        id: String,
        label: String,
        initialPosition: SIMD2<Float>,
        accentHex: String,
        radius: Float,
        pinned: Bool
    ) {
        self.id = id
        self.label = label
        self.initialPosition = initialPosition
        self.accentHex = accentHex
        self.radius = radius
        self.pinned = pinned
    }
}

public struct SpatialGraphEdgeItem: Identifiable, Equatable, Sendable {
    public var id: String { "\(sourceID)->\(targetID)" }
    public let sourceID: String
    public let targetID: String
    public let accentHex: String
    public let pulseSpeed: Float

    public init(sourceID: String, targetID: String, accentHex: String, pulseSpeed: Float) {
        self.sourceID = sourceID
        self.targetID = targetID
        self.accentHex = accentHex
        self.pulseSpeed = pulseSpeed
    }
}

/// Interactive 120Hz GPU Verlet Force-Directed & Cubic Bezier Spline Graph powered live by `ComputeGraph120Hz.metal`.
public struct MetalComputeGraphView: View {
    public let nodes: [SpatialGraphNodeItem]
    public let edges: [SpatialGraphEdgeItem]
    @Binding public var selectedNodeID: String?
    public var blastRadiusIDs: Set<String>

    @State private var panOffset: SIMD2<Float> = .zero
    @State private var dragStartPan: SIMD2<Float> = .zero
    @State private var isDragging: Bool = false
    @State private var zoom: Float = 0.92

    public init(
        nodes: [SpatialGraphNodeItem],
        edges: [SpatialGraphEdgeItem],
        selectedNodeID: Binding<String?>,
        blastRadiusIDs: Set<String> = []
    ) {
        self.nodes = nodes
        self.edges = edges
        self._selectedNodeID = selectedNodeID
        self.blastRadiusIDs = blastRadiusIDs
    }

    public var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .topTrailing) {
                ComputeGraphMTKRepresentable(
                    nodes: nodes,
                    edges: edges,
                    selectedNodeID: selectedNodeID,
                    blastRadiusIDs: blastRadiusIDs,
                    panOffset: panOffset,
                    zoom: zoom,
                    onSelectNode: { clickedID in
                        selectedNodeID = clickedID
                        RK4MotionEngine.triggerAlignmentDetentHaptic()
                    }
                )
                .gesture(
                    DragGesture(minimumDistance: 3)
                        .onChanged { val in
                            if !isDragging {
                                isDragging = true
                                dragStartPan = panOffset
                            }
                            panOffset = SIMD2<Float>(
                                dragStartPan.x + Float(val.translation.width),
                                dragStartPan.y + Float(val.translation.height)
                            )
                        }
                        .onEnded { _ in
                            isDragging = false
                        }
                )

                HStack(spacing: 6) {
                    Text("\(nodes.count) NODES · \(edges.count) EDGES · 120HZ VERLET")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(RheniumPalette.titaniumElev1.opacity(0.88))
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))

                    Button {
                        zoom = min(2.4, zoom * 1.18)
                    } label: {
                        Image(systemName: "plus")
                            .font(.system(size: 10, weight: .bold))
                            .frame(width: 22, height: 22)
                            .background(RheniumPalette.titaniumElev2)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        zoom = max(0.35, zoom / 1.18)
                    } label: {
                        Image(systemName: "minus")
                            .font(.system(size: 10, weight: .bold))
                            .frame(width: 22, height: 22)
                            .background(RheniumPalette.titaniumElev2)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        panOffset = .zero
                        zoom = 0.92
                    } label: {
                        Image(systemName: "scope")
                            .font(.system(size: 10, weight: .bold))
                            .frame(width: 22, height: 22)
                            .background(RheniumPalette.titaniumElev2)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
                .foregroundStyle(RheniumPalette.textPrimary)
                .padding(10)
            }
            .simultaneousGesture(
                SpatialTapGesture()
                    .onEnded { tap in
                        pickNearestNode(at: tap.location, in: geo.size)
                    }
            )
        }
    }

    private func pickNearestNode(at pt: CGPoint, in size: CGSize) {
        let worldX = (Float(pt.x) - Float(size.width * 0.5) - panOffset.x) / max(0.25, zoom)
        let worldY = (Float(pt.y) - Float(size.height * 0.5) - panOffset.y) / max(0.25, zoom)
        let probe = SIMD2<Float>(worldX, worldY)
        var bestID: String?
        var bestDist: Float = 38.0
        for n in nodes {
            let d = simd_distance(probe, n.initialPosition)
            if d < bestDist {
                bestDist = d
                bestID = n.id
            }
        }
        if let hit = bestID {
            selectedNodeID = hit
            RK4MotionEngine.triggerAlignmentDetentHaptic()
        }
    }
}

private struct GraphNodeGPUCPU {
    var position: SIMD2<Float>
    var prevPosition: SIMD2<Float>
    var color: SIMD4<Float>
    var radius: Float
    var pinned: UInt32
    var highlighted: UInt32
    var dimmed: UInt32
}

private struct GraphEdgeGPUCPU {
    var srcIndex: UInt32
    var dstIndex: UInt32
    var color: SIMD4<Float>
    var pulseSpeed: Float
    var highlighted: UInt32
}

private struct GraphSimUniformsCPU {
    var viewportSize: SIMD2<Float>
    var panOffset: SIMD2<Float>
    var zoom: Float
    var time: Float
    var dt: Float
    var nodeCount: UInt32
    var edgeCount: UInt32
    var selectedNodeIndex: Int32
}

@MainActor
private final class ComputeGraphRenderer: NSObject, MTKViewDelegate {
    private var nodeBuffer: MTLBuffer?
    private var edgeBuffer: MTLBuffer?
    private var cachedSignature: Int = 0
    private var nodeCount: Int = 0
    private var edgeCount: Int = 0
    private var selectedIndex: Int32 = -1

    var panOffset: SIMD2<Float> = .zero
    var zoom: Float = 0.92

    func rebuildBuffersIfNeeded(
        nodes: [SpatialGraphNodeItem],
        edges: [SpatialGraphEdgeItem],
        selectedNodeID: String?,
        blastRadiusIDs: Set<String>
    ) {
        var hasher = Hasher()
        hasher.combine(nodes.map(\.id))
        hasher.combine(edges.map(\.id))
        hasher.combine(selectedNodeID)
        hasher.combine(blastRadiusIDs.sorted())
        let sig = hasher.finalize()
        guard sig != cachedSignature, let dev = MetalContextSingleton.shared.device else { return }
        cachedSignature = sig

        guard !nodes.isEmpty else {
            nodeCount = 0
            edgeCount = 0
            return
        }

        var idToIdx: [String: Int] = [:]
        for (i, n) in nodes.enumerated() { idToIdx[n.id] = i }
        selectedIndex = Int32(selectedNodeID.flatMap { idToIdx[$0] } ?? -1)
        let hasFocusFilter = (selectedNodeID != nil) && !blastRadiusIDs.isEmpty

        let gpuNodes: [GraphNodeGPUCPU] = nodes.map { n in
            let isSel = (n.id == selectedNodeID)
            let inBlast = blastRadiusIDs.contains(n.id)
            let hi: UInt32 = (isSel || inBlast) ? 1 : 0
            let dim: UInt32 = (hasFocusFilter && !isSel && !inBlast) ? 1 : 0
            return GraphNodeGPUCPU(
                position: n.initialPosition,
                prevPosition: n.initialPosition,
                color: RheniumPalette.simdRGBA(fromHex: n.accentHex, alpha: 1.0),
                radius: n.radius,
                pinned: n.pinned ? 1 : 0,
                highlighted: hi,
                dimmed: dim
            )
        }

        let gpuEdges: [GraphEdgeGPUCPU] = edges.compactMap { e in
            guard let s = idToIdx[e.sourceID], let d = idToIdx[e.targetID] else { return nil }
            let hi: UInt32 = (e.sourceID == selectedNodeID || e.targetID == selectedNodeID || blastRadiusIDs.contains(e.sourceID)) ? 1 : 0
            return GraphEdgeGPUCPU(
                srcIndex: UInt32(s),
                dstIndex: UInt32(d),
                color: RheniumPalette.simdRGBA(fromHex: e.accentHex, alpha: 0.85),
                pulseSpeed: e.pulseSpeed,
                highlighted: hi
            )
        }

        nodeCount = gpuNodes.count
        edgeCount = gpuEdges.count
        nodeBuffer = gpuNodes.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: max(16, $0.count), options: .storageModeShared) }
        if !gpuEdges.isEmpty {
            edgeBuffer = gpuEdges.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
        } else {
            edgeBuffer = nil
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let ctx = MetalContextSingleton.shared
        guard nodeCount > 0,
              let nBuf = nodeBuffer,
              let verletPSO = ctx.verletGraphComputePipeline,
              let edgePSO = ctx.bezierEdgePipeline,
              let nodePSO = ctx.graphNodePipeline,
              let queue = ctx.commandQueue,
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmdBuf = queue.makeCommandBuffer() else { return }

        let scale = Float(view.windowScaleFactorSafe)
        let viewPtSize = SIMD2<Float>(
            Float(view.drawableSize.width) / scale,
            Float(view.drawableSize.height) / scale
        )
        var uniforms = GraphSimUniformsCPU(
            viewportSize: max(viewPtSize, SIMD2<Float>(32, 32)),
            panOffset: panOffset,
            zoom: zoom,
            time: Float(CFAbsoluteTimeGetCurrent().truncatingRemainder(dividingBy: 10000.0)),
            dt: 1.0 / 120.0,
            nodeCount: UInt32(nodeCount),
            edgeCount: UInt32(edgeCount),
            selectedNodeIndex: selectedIndex
        )

        // 1. Compute Verlet step
        if let cEnc = cmdBuf.makeComputeCommandEncoder() {
            cEnc.setComputePipelineState(verletPSO)
            cEnc.setBuffer(nBuf, offset: 0, index: 0)
            cEnc.setBytes(&uniforms, length: MemoryLayout<GraphSimUniformsCPU>.stride, index: 1)
            let w = max(1, min(64, verletPSO.maxTotalThreadsPerThreadgroup))
            let groups = (nodeCount + w - 1) / w
            cEnc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
            cEnc.endEncoding()
        }

        // 2. Render Bezier splines + glowing nodes
        if let rEnc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) {
            if edgeCount > 0, let eBuf = edgeBuffer {
                rEnc.setRenderPipelineState(edgePSO)
                rEnc.setVertexBuffer(nBuf, offset: 0, index: 0)
                rEnc.setVertexBuffer(eBuf, offset: 0, index: 1)
                rEnc.setVertexBytes(&uniforms, length: MemoryLayout<GraphSimUniformsCPU>.stride, index: 2)
                rEnc.setFragmentBytes(&uniforms, length: MemoryLayout<GraphSimUniformsCPU>.stride, index: 0)
                rEnc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 66, instanceCount: edgeCount)
            }

            rEnc.setRenderPipelineState(nodePSO)
            rEnc.setVertexBuffer(nBuf, offset: 0, index: 0)
            rEnc.setVertexBytes(&uniforms, length: MemoryLayout<GraphSimUniformsCPU>.stride, index: 1)
            rEnc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: nodeCount)
            rEnc.endEncoding()
        }

        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

private extension MTKView {
    var windowScaleFactorSafe: CGFloat {
        #if os(macOS)
        return window?.backingScaleFactor ?? 2.0
        #else
        return contentScaleFactor
        #endif
    }
}

#if os(macOS)
private struct ComputeGraphMTKRepresentable: NSViewRepresentable {
    var nodes: [SpatialGraphNodeItem]
    var edges: [SpatialGraphEdgeItem]
    var selectedNodeID: String?
    var blastRadiusIDs: Set<String>
    var panOffset: SIMD2<Float>
    var zoom: Float
    var onSelectNode: (String) -> Void

    func makeCoordinator() -> ComputeGraphRenderer { ComputeGraphRenderer() }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0.012, green: 0.016, blue: 0.024, alpha: 1.0)
        v.preferredFramesPerSecond = 120
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        context.coordinator.rebuildBuffersIfNeeded(nodes: nodes, edges: edges, selectedNodeID: selectedNodeID, blastRadiusIDs: blastRadiusIDs)
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.panOffset = panOffset
        context.coordinator.zoom = zoom
        context.coordinator.rebuildBuffersIfNeeded(nodes: nodes, edges: edges, selectedNodeID: selectedNodeID, blastRadiusIDs: blastRadiusIDs)
    }
}
#else
private struct ComputeGraphMTKRepresentable: UIViewRepresentable {
    var nodes: [SpatialGraphNodeItem]
    var edges: [SpatialGraphEdgeItem]
    var selectedNodeID: String?
    var blastRadiusIDs: Set<String>
    var panOffset: SIMD2<Float>
    var zoom: Float
    var onSelectNode: (String) -> Void

    func makeCoordinator() -> ComputeGraphRenderer { ComputeGraphRenderer() }

    func makeUIView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero, device: MetalContextSingleton.shared.device)
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 0.012, green: 0.016, blue: 0.024, alpha: 1.0)
        v.preferredFramesPerSecond = 120
        v.isPaused = false
        v.enableSetNeedsDisplay = false
        v.delegate = context.coordinator
        context.coordinator.rebuildBuffersIfNeeded(nodes: nodes, edges: edges, selectedNodeID: selectedNodeID, blastRadiusIDs: blastRadiusIDs)
        return v
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.panOffset = panOffset
        context.coordinator.zoom = zoom
        context.coordinator.rebuildBuffersIfNeeded(nodes: nodes, edges: edges, selectedNodeID: selectedNodeID, blastRadiusIDs: blastRadiusIDs)
    }
}
#endif
