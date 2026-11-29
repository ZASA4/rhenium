import SwiftUI
import simd
import SharedCore
import RhenOpticalCompositor
#if os(macOS)
import AppKit
#endif

/// Workspace 8 (Forensic Lab #5): 100% LIVE Repo X-Ray scanning `RHENIUM/` (or any folder via `NSOpenPanel`)
/// into the 120Hz Metal Blast-Radius Centrality Graph + Cycle/Orphan/Drift/Hollow-Test Auditors.
public struct RepoXRayView: View {
    @ObservedObject private var scanner = LiveWorkspaceXRayScanner.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var searchFilter: String = ""

    public init() {}

    public var body: some View {
        let report = scanner.latestReport

        HStack(spacing: 12) {
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(
                            layout.localized("LIVE REPO X-RAY · 120HZ BLAST-RADIUS CENTRALITY GRAPH", "الأشعة السينية الحية للمستودع · مخطط نصف قطر التأثير"),
                            systemImage: "point.3.connected.trianglepath.dotted"
                        )
                        .font(.system(size: 11.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                        Spacer()
                        CryptographicSealBadge(label: "100% LIVE FILESYSTEM SCAN", symbol: "internaldrive.fill", style: .verifiedEmerald)

                        Button {
                            Task { await scanner.scanWorkspace() }
                        } label: {
                            Text(scanner.isScanning ? "SCANNING…" : "RESCAN RHENIUM/")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        }
                        .buttonStyle(.plain)

                        Button {
                            pickExternalRepository()
                        } label: {
                            Text(layout.localized("PICK FOLDER…", "اختر مجلداً…"))
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(RheniumPalette.titaniumElev2)
                                .foregroundStyle(RheniumPalette.cryoCyan)
                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    if let rep = report {
                        HStack(spacing: 16) {
                            Text("Files: \(rep.totalFiles)")
                            Text("LOC: \(rep.totalLinesOfCode)")
                            Text("Edges: \(rep.edges.count)")
                            Text(String(format: "Scan: %.1f ms", rep.scanDurationMs))
                            Text("Tree SHA-256: \(rep.aggregateTreeSHA256.prefix(16))…")
                                .foregroundStyle(RheniumPalette.emerald)
                        }
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textSecondary)
                        .monospacedDigit()

                        MetalComputeGraphView(
                            nodes: buildGraphNodes(from: rep),
                            edges: buildGraphEdges(from: rep),
                            selectedNodeID: $scanner.selectedNodeID,
                            blastRadiusIDs: computeBlastSet(in: rep, for: scanner.selectedNodeID)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    } else {
                        Spacer()
                        ProgressView("Scanning live repository…")
                            .frame(maxWidth: .infinity)
                        Spacer()
                    }
                }
            }

            // Right Column: Evidence-Linked Change-Impact Drawer & Hygiene Findings
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 9) {
                    Text(layout.localized("EVIDENCE-LINKED CHANGE IMPACT & HYGIENE AUDIT", "تحليل أثر التغيير المرتبط بالأدلة وفحص النظافة"))
                        .font(.system(size: 11, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)

                    TextField(layout.localized("Filter real files…", "تصفية الملفات الحقيقية…"), text: $searchFilter)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11, design: .monospaced))
                        .padding(7)
                        .background(RheniumPalette.titaniumElev1)
                        .foregroundStyle(RheniumPalette.textPrimary)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

                    if let rep = report {
                        if let selNode = rep.nodes.first(where: { $0.id == scanner.selectedNodeID }) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(selNode.id)
                                    .font(.system(size: 10.5, weight: .black, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.cryoCyan)
                                HStack {
                                    Text("\(selNode.language) · \(selNode.lineCount) LOC")
                                    Spacer()
                                    Text("Blast Radius: \(selNode.transitiveBlastRadius) module(s)")
                                        .foregroundStyle(RheniumPalette.thermalAmber)
                                }
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(RheniumPalette.textPrimary)
                                Text("SHA-256: \(selNode.sha256.prefix(36))…")
                                    .font(.system(size: 8.5, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.textMuted)
                            }
                            .padding(9)
                            .background(RheniumPalette.titaniumElev1)
                            .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                        }

                        ScrollView {
                            VStack(alignment: .leading, spacing: 5) {
                                ForEach(filteredNodes(in: rep)) { node in
                                    Button {
                                        scanner.selectedNodeID = node.id
                                    } label: {
                                        HStack {
                                            Text(node.fileName)
                                                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                                .foregroundStyle(scanner.selectedNodeID == node.id ? RheniumPalette.emerald : RheniumPalette.textPrimary)
                                                .lineLimit(1)
                                            Spacer()
                                            Text("\(node.lineCount)L · B:\(node.transitiveBlastRadius)")
                                                .font(.system(size: 9, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.textSecondary)
                                                .monospacedDigit()
                                        }
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background((scanner.selectedNodeID == node.id ? RheniumPalette.emerald.opacity(0.16) : RheniumPalette.titaniumElev1.opacity(0.75)))
                                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                    }
                                    .buttonStyle(.plain)
                                }

                                Divider().overlay(Color.white.opacity(0.12))
                                Text("HYGIENE AUDITORS (CYCLES / DRIFT / HOLLOW TESTS): \(rep.findings.count)")
                                    .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                    .foregroundStyle(RheniumPalette.cryoCyan)

                                if rep.findings.isEmpty {
                                    Text("0 Cycles · 0 Manifest Drifts · 0 Hollow Tests.")
                                        .font(.system(size: 10, weight: .semibold))
                                        .foregroundStyle(RheniumPalette.emerald)
                                } else {
                                    ForEach(rep.findings.prefix(10)) { f in
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text("[\(f.category)] \(f.summary)")
                                                .font(.system(size: 9.5, weight: .bold))
                                                .foregroundStyle(f.severity == "HIGH" ? RheniumPalette.alertCrimson : RheniumPalette.thermalAmber)
                                            Text("\(f.filePath):\(f.lineNumber)")
                                                .font(.system(size: 8.5, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.textMuted)
                                        }
                                        .padding(6)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .frame(width: 460)
        }
        .task {
            if scanner.latestReport == nil {
                await scanner.scanWorkspace()
            }
        }
    }

    private func filteredNodes(in rep: WorkspaceXRayReport) -> [XRayFileNode] {
        let q = searchFilter.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let base = rep.nodes.sorted { $0.transitiveBlastRadius > $1.transitiveBlastRadius }
        guard !q.isEmpty else { return base }
        return base.filter { $0.id.lowercased().contains(q) || $0.language.lowercased().contains(q) }
    }

    private func buildGraphNodes(from rep: WorkspaceXRayReport) -> [SpatialGraphNodeItem] {
        let count = max(1, rep.nodes.count)
        return rep.nodes.enumerated().map { idx, n in
            let ring = Float(idx / 12 + 1) * 92.0
            let theta = Float(idx % 12) * (.pi * 2.0 / 12.0) + Float(idx / 12) * 0.25
            let hex: String = {
                switch n.language {
                case "Metal": return "#F59E0B"
                case "Swift": return "#38BDF8"
                case "C/C++": return "#76B900"
                default: return "#94A3B8"
                }
            }()
            let _ = count
            return SpatialGraphNodeItem(
                id: n.id,
                label: n.fileName,
                initialPosition: SIMD2<Float>(cos(theta) * ring, sin(theta) * ring * 0.72),
                accentHex: hex,
                radius: Float(8.0 + min(8.0, Double(n.transitiveBlastRadius) * 0.4)),
                pinned: false
            )
        }
    }

    private func buildGraphEdges(from rep: WorkspaceXRayReport) -> [SpatialGraphEdgeItem] {
        rep.edges.prefix(180).map { e in
            SpatialGraphEdgeItem(
                sourceID: e.sourceID,
                targetID: e.targetID,
                accentHex: e.kind == "ManifestBinding" ? "#76B900" : "#38BDF8",
                pulseSpeed: 0.75
            )
        }
    }

    private func computeBlastSet(in rep: WorkspaceXRayReport, for nodeID: String?) -> Set<String> {
        guard let target = nodeID else { return [] }
        var set: Set<String> = [target]
        for e in rep.edges where e.targetID == target || e.sourceID == target {
            set.insert(e.sourceID)
            set.insert(e.targetID)
        }
        return set
    }

    private func pickExternalRepository() {
        #if os(macOS)
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "X-Ray Scan"
        if panel.runModal() == .OK, let url = panel.url {
            Task { await scanner.scanWorkspace(at: url) }
        }
        #endif
    }
}
