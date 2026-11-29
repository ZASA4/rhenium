import SwiftUI
import simd
import SharedCore
import RhenOpticalCompositor

/// Workspace 7 (Forensic Lab #4): Data Shadow Lab — 8-Store Sensitivity & Taint Reachability Flow + Strict 3-State ZeroShadow Badges.
public struct DataShadowView: View {
    @ObservedObject private var bridge = RheniumEngineBridge.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedNodeID: String? = "ds.agent_episodic"

    public init() {}

    public var body: some View {
        HStack(spacing: 12) {
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#EF4444", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("DATA SHADOW · TAINTWIRE LINEAGE & REACHABILITY (120HZ)", "مختبر ظل البيانات · تتبع التلوث وإمكانية الوصول"),
                            systemImage: "shield.lefthalf.filled.badge.checkmark"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.alertCrimson)
                        Spacer()
                        Button {
                            bridge.refreshProofsAndDataShadow()
                        } label: {
                            Text("RESCAN LIVE DISK")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(RheniumPalette.cryoCyan)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    MetalComputeGraphView(
                        nodes: taintNodes,
                        edges: taintEdges,
                        selectedNodeID: $selectedNodeID
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                    HStack {
                        Text(bridge.reemergenceProbeStatus)
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundStyle(RheniumPalette.emerald)
                            .lineLimit(2)
                        Spacer()
                        Button {
                            bridge.runCacheMemoryReemergenceTest()
                            RK4MotionEngine.triggerAlignmentDetentHaptic()
                        } label: {
                            Text("TRIGGER RE-EMERGENCE PROBE")
                                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            // Right Column: 8 Monitored Store Classes + Strict 3-State ZeroShadow Verdicts
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(layout.localized("8 MONITORED STORES · ZEROSHADOW 3-STATE AUDIT", "المخازن الثمانية المراقبة · التصنيف الثلاثي الصارم"))
                            .font(.system(size: 11, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.cryoCyan)
                        Spacer()
                        CryptographicSealBadge(label: "ZeroShadow", style: .verifiedEmerald)
                    }

                    ScrollView {
                        VStack(spacing: 7) {
                            ForEach(bridge.dataShadowFindings) { item in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        Text(item.storeName)
                                            .font(.system(size: 10.5, weight: .bold))
                                            .foregroundStyle(RheniumPalette.textPrimary)
                                        Spacer()
                                        CryptographicSealBadge.forDeletionVerdict(item.deletionVerdict)
                                    }
                                    HStack {
                                        Text(item.itemReference)
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.cryoCyan)
                                        Spacer()
                                        if item.taintReachable {
                                            Button {
                                                bridge.triggerDataShadowCryptographicScrub(findingID: item.id)
                                            } label: {
                                                Text("SCRUB & VERIFY")
                                                    .font(.system(size: 8.5, weight: .black, design: .monospaced))
                                                    .padding(.horizontal, 8)
                                                    .padding(.vertical, 3)
                                                    .background(RheniumPalette.emerald)
                                                    .foregroundStyle(Color.black)
                                                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                            }
                                            .buttonStyle(.plain)
                                        }
                                    }
                                    Text(item.evidenceNote)
                                        .font(.system(size: 9.5))
                                        .foregroundStyle(RheniumPalette.textSecondary)
                                }
                                .padding(9)
                                .background(RheniumPalette.titaniumElev1.opacity(0.85))
                                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                            }
                        }
                    }
                }
            }
            .frame(width: 520)
        }
    }

    private var taintNodes: [SpatialGraphNodeItem] {
        bridge.dataShadowFindings.enumerated().map { idx, item in
            let angle = Float(idx) * (.pi * 2.0 / Float(max(1, bridge.dataShadowFindings.count)))
            let pos = SIMD2<Float>(cos(angle) * 195.0, sin(angle) * 135.0)
            let hex: String = {
                switch item.deletionVerdict {
                case "VERIFIED_DELETED": return "#76B900"
                case "NOT_FOUND": return "#38BDF8"
                default: return "#F59E0B"
                }
            }()
            return SpatialGraphNodeItem(
                id: item.id,
                label: item.storeName,
                initialPosition: pos,
                accentHex: hex,
                radius: item.taintReachable ? 14 : 11,
                pinned: true
            )
        }
    }

    private var taintEdges: [SpatialGraphEdgeItem] {
        guard bridge.dataShadowFindings.count >= 7 else { return [] }
        let ids = bridge.dataShadowFindings.map(\.id)
        return [
            .init(sourceID: ids[0], targetID: ids[1], accentHex: "#38BDF8", pulseSpeed: 0.7),
            .init(sourceID: ids[1], targetID: ids[2], accentHex: "#F59E0B", pulseSpeed: 1.0),
            .init(sourceID: ids[1], targetID: ids[3], accentHex: "#EF4444", pulseSpeed: 1.1),
            .init(sourceID: ids[3], targetID: ids[6], accentHex: "#76B900", pulseSpeed: 0.8),
            .init(sourceID: ids[4], targetID: ids[5], accentHex: "#38BDF8", pulseSpeed: 0.6)
        ]
    }
}
