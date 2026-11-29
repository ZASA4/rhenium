import SwiftUI
import simd
import SharedCore
import RhenOpticalCompositor

/// Workspace 1: Autonomous 11-Stage / 16-Sector Project Factory, 10 Mandatory Artifact Builders & Multi-Agent CoW KV-Tree Debate Console.
public struct ProjectFactoryAndDebateView: View {
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedSectorID: String = "sec.01"
    @State private var selectedStageID: String = "stg.05"
    @State private var selectedDebateNodeID: String? = "deb.cegis"
    @State private var engineeringDirectiveText: String = "Architect a 16KB page-aligned lock-free ring buffer with zero heap allocations after init and formal TaintWire non-interference."
    @State private var stages: [AutonomousStageItem] = EngineeringEcosystemCatalog.elevenLifecycleStages
    @State private var artifacts: [MandatoryArtifactItem] = EngineeringEcosystemCatalog.tenMandatoryArtifacts
    @State private var synthesisLog: String = "READY · Select any of the 16 engineering sectors and dispatch an autonomous 11-stage synthesis pass."

    public init() {}

    public var body: some View {
        let activeSector = EngineeringEcosystemCatalog.sixteenSectors.first { $0.id == selectedSectorID }
            ?? EngineeringEcosystemCatalog.sixteenSectors[0]

        VStack(spacing: 12) {
            // Top Row: 16-Sector Engineering Console + 11-Stage Pipeline
            HStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Label(
                                layout.localized("AUTONOMOUS PROJECT FACTORY · 16 SECTORS", "مصنع المشاريع الذاتي · ١٦ قطاعاً هندسياً"),
                                systemImage: "cpu.fill"
                            )
                            .font(.system(size: 11.5, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            CryptographicSealBadge(label: activeSector.defaultCartridgeID, symbol: "cube.transparent.fill", style: .liveHardwareCyan)
                        }

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 6) {
                                ForEach(EngineeringEcosystemCatalog.sixteenSectors) { sector in
                                    let isSel = (sector.id == selectedSectorID)
                                    Button {
                                        selectedSectorID = sector.id
                                    } label: {
                                        HStack(spacing: 5) {
                                            Image(systemName: sector.symbol)
                                                .font(.system(size: 10, weight: .bold))
                                            Text("\(sector.index). \(layout.state.languageMode.isArabic ? sector.nameAR : sector.nameEN)")
                                                .font(.system(size: 10, weight: .semibold))
                                        }
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 6)
                                        .background(isSel ? RheniumPalette.emerald : RheniumPalette.titaniumElev2)
                                        .foregroundStyle(isSel ? Color.black : RheniumPalette.textPrimary)
                                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }

                        TextEditor(text: $engineeringDirectiveText)
                            .font(.system(size: 11.5, design: .monospaced))
                            .scrollContentBackground(.hidden)
                            .foregroundStyle(RheniumPalette.textPrimary)
                            .padding(8)
                            .frame(height: 62)
                            .background(RheniumPalette.titaniumElev1)
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                        HStack(spacing: 8) {
                            ForEach(activeSector.formalInvariants, id: \.self) { inv in
                                CryptographicSealBadge(label: inv, symbol: "checkmark.shield", style: .verifiedEmerald)
                            }
                            Spacer()
                            Button {
                                runAutonomousSynthesisPreview(sector: activeSector)
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: "play.fill")
                                    Text(layout.localized("EXECUTE 11-STAGE PIPELINE", "تنفيذ المسار ذي الـ ١١ مرحلة"))
                                }
                                .font(.system(size: 10.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 7)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }

                        Text(synthesisLog)
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundStyle(RheniumPalette.cryoCyan)
                            .lineLimit(2)
                    }
                }
                .frame(maxWidth: .infinity)

                // 11-Stage Autonomous Lifecycle Matrix
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("11-STAGE LIFECYCLE & HITL GATES", "مسار الـ ١١ مرحلة وبوابات الاعتماد"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                            Spacer()
                            Text("\(stages.filter { $0.status == "VERIFIED" }.count)/11 SEALED")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                        }

                        ScrollView {
                            VStack(spacing: 5) {
                                ForEach(stages.indices, id: \.self) { idx in
                                    let stg = stages[idx]
                                    HStack {
                                        Text(String(format: "S%02d", stg.stageNumber))
                                            .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.cryoCyan)
                                            .frame(width: 28, alignment: .leading)
                                        Text(layout.state.languageMode.isArabic ? stg.nameAR : stg.nameEN)
                                            .font(.system(size: 10.5, weight: .semibold))
                                            .foregroundStyle(RheniumPalette.textPrimary)
                                            .lineLimit(1)
                                        Spacer()
                                        Text(stg.gateOwner)
                                            .font(.system(size: 9, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.textMuted)
                                        Button {
                                            stages[idx].status = (stages[idx].status == "VERIFIED") ? "ACTIVE" : "VERIFIED"
                                        } label: {
                                            Text(stg.status)
                                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 3)
                                                .background((stg.status == "VERIFIED" ? RheniumPalette.emerald : RheniumPalette.thermalAmber).opacity(0.20))
                                                .foregroundStyle(stg.status == "VERIFIED" ? RheniumPalette.emerald : RheniumPalette.thermalAmber)
                                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                        }
                                        .buttonStyle(.plain)
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 5)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.78))
                                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                }
                            }
                        }
                    }
                }
                .frame(width: 440)
            }
            .frame(height: 270)

            // Bottom Row: CoW KV-Tree Multi-Agent Adversarial Debate Graph + 10 Mandatory Artifacts
            HStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.0) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("MULTI-AGENT DEBATE & CoW PAGED KV-TREE (120HZ)", "مناظرة الوكلاء وشجرة الذاكرة المنسوخة عند الكتابة"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                            Spacer()
                            CryptographicSealBadge(label: "KERNEL SANDBOX TRACE", symbol: "waveform", style: .sandboxAmber)
                        }

                        MetalComputeGraphView(
                            nodes: debateNodes,
                            edges: debateEdges,
                            selectedNodeID: $selectedDebateNodeID
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                        HStack {
                            Text("Selected Branch: \(selectedDebateNodeID ?? "deb.root")")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            Text("PDA Illegal Token Mask: ACTIVE · CEGIS Pruned Branches: 1 (Counterexample Killed)")
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textSecondary)
                        }
                    }
                }

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.0) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("10 MANDATORY PROJECT ARTIFACTS", "المخرجات الهندسية العشرة الإلزامية"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Spacer()
                            Text("10/10 TRACKED")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                        }

                        ScrollView {
                            VStack(spacing: 6) {
                                ForEach(artifacts) { art in
                                    VStack(alignment: .leading, spacing: 3) {
                                        HStack {
                                            Text(layout.state.languageMode.isArabic ? art.titleAR : art.titleEN)
                                                .font(.system(size: 10.5, weight: .bold))
                                                .foregroundStyle(RheniumPalette.textPrimary)
                                            Spacer()
                                            CryptographicSealBadge(label: art.verificationSeal, style: .verifiedEmerald)
                                        }
                                        Text(art.generatedSummary)
                                            .font(.system(size: 9.5))
                                            .foregroundStyle(RheniumPalette.textSecondary)
                                            .lineLimit(2)
                                    }
                                    .padding(8)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.82))
                                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                                }
                            }
                        }
                    }
                }
                .frame(width: 470)
            }
        }
    }

    private func runAutonomousSynthesisPreview(sector: EngineeringSectorItem) {
        for i in stages.indices {
            stages[i].status = "VERIFIED"
        }
        synthesisLog = "[KERNEL SANDBOX TRACE] Sector '\(sector.nameEN)' routed to '\(sector.defaultCartridgeID)' -> 6 CoW KV-Tree branches forked -> 1 Red-Team counterexample pruned -> 10/10 artifacts sealed."
    }

    private var debateNodes: [SpatialGraphNodeItem] {
        [
            .init(id: "deb.root", label: "Root KV Page #0", initialPosition: SIMD2<Float>(-250, 0), accentHex: "#38BDF8", radius: 13, pinned: true),
            .init(id: "deb.arch", label: "Architect Branch", initialPosition: SIMD2<Float>(-95, -95), accentHex: "#38BDF8", radius: 11, pinned: true),
            .init(id: "deb.impl", label: "PDA Code Synth", initialPosition: SIMD2<Float>(-95, 0), accentHex: "#76B900", radius: 11, pinned: true),
            .init(id: "deb.red", label: "Red-Team Attack (KILLED)", initialPosition: SIMD2<Float>(-95, 95), accentHex: "#EF4444", radius: 11, pinned: true),
            .init(id: "deb.blue", label: "Blue Taint Guard", initialPosition: SIMD2<Float>(80, -48), accentHex: "#38BDF8", radius: 11, pinned: true),
            .init(id: "deb.cegis", label: "E-Graph / CEGIS", initialPosition: SIMD2<Float>(80, 52), accentHex: "#F59E0B", radius: 12, pinned: true),
            .init(id: "deb.meta", label: "rhen-verify Seal", initialPosition: SIMD2<Float>(245, 0), accentHex: "#76B900", radius: 14, pinned: true)
        ]
    }

    private var debateEdges: [SpatialGraphEdgeItem] {
        [
            .init(sourceID: "deb.root", targetID: "deb.arch", accentHex: "#38BDF8", pulseSpeed: 0.7),
            .init(sourceID: "deb.root", targetID: "deb.impl", accentHex: "#76B900", pulseSpeed: 0.9),
            .init(sourceID: "deb.root", targetID: "deb.red", accentHex: "#EF4444", pulseSpeed: 0.5),
            .init(sourceID: "deb.arch", targetID: "deb.blue", accentHex: "#38BDF8", pulseSpeed: 0.8),
            .init(sourceID: "deb.impl", targetID: "deb.cegis", accentHex: "#76B900", pulseSpeed: 1.0),
            .init(sourceID: "deb.red", targetID: "deb.cegis", accentHex: "#EF4444", pulseSpeed: 0.6),
            .init(sourceID: "deb.blue", targetID: "deb.meta", accentHex: "#76B900", pulseSpeed: 1.1),
            .init(sourceID: "deb.cegis", targetID: "deb.meta", accentHex: "#76B900", pulseSpeed: 1.1)
        ]
    }
}
