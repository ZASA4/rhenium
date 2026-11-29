import Foundation
import CryptoKit

public struct XRayFileNode: Identifiable, Equatable, Sendable {
    public let id: String            // relative path
    public let fileName: String
    public let language: String
    public let byteSize: Int
    public let lineCount: Int
    public let sha256: String
    public let imports: [String]
    public var inDegree: Int
    public var outDegree: Int
    public var transitiveBlastRadius: Int
    public var centralityScore: Double
    public var isOrphanCandidate: Bool
}

public struct XRayDependencyEdge: Identifiable, Equatable, Sendable {
    public var id: String { "\(sourceID)->\(targetID)" }
    public let sourceID: String
    public let targetID: String
    public let evidenceLine: Int
    public let kind: String          // "SwiftTargetImport", "CInclude", "ManifestBinding"
}

public struct XRayHygieneFinding: Identifiable, Equatable, Sendable {
    public let id: String
    public let category: String      // "CYCLE", "ORPHAN", "DOC_CODE_DRIFT", "HOLLOW_TEST"
    public let severity: String      // "INFO", "WARN", "HIGH"
    public let filePath: String
    public let lineNumber: Int
    public let summary: String
    public let evidenceDetail: String
}

public struct WorkspaceXRayReport: Equatable, Sendable {
    public let scannedRootPath: String
    public let scannedAt: Date
    public let scanDurationMs: Double
    public let totalFiles: Int
    public let totalLinesOfCode: Int
    public let totalBytes: Int
    public let aggregateTreeSHA256: String
    public let languageCounts: [String: Int]
    public let nodes: [XRayFileNode]
    public let edges: [XRayDependencyEdge]
    public let findings: [XRayHygieneFinding]
}

/// Asynchronous 100% live repository scanner computing real LOC, CryptoKit SHA-256 digests, dependency edges, blast radius, and hygiene audits.
@MainActor
public final class LiveWorkspaceXRayScanner: ObservableObject {
    public static let shared = LiveWorkspaceXRayScanner()

    @Published public private(set) var latestReport: WorkspaceXRayReport?
    @Published public private(set) var isScanning: Bool = false
    @Published public var selectedNodeID: String?

    public init() {}

    @discardableResult
    public func scanWorkspace(at rootURL: URL = RheniumWorkspaceLocator.resolveRootURL()) async -> WorkspaceXRayReport {
        isScanning = true
        let report = await Task.detached(priority: .userInitiated) {
            Self.performScanSynchronous(rootURL: rootURL)
        }.value
        self.latestReport = report
        if selectedNodeID == nil || !(report.nodes.contains { $0.id == selectedNodeID }) {
            selectedNodeID = report.nodes.first?.id
        }
        isScanning = false
        return report
    }

    nonisolated public static func performScanSynchronous(rootURL: URL) -> WorkspaceXRayReport {
        let start = CFAbsoluteTimeGetCurrent()
        let fm = FileManager.default
        let skippedDirs: Set<String> = [
            ".git", ".build", "build", "DerivedData", ".swiftpm",
            "_LOCAL_5X_REPLICAS", "_quarantine", "models_weights", "__pycache__", ".venv"
        ]
        let allowedExts: Set<String> = [
            "swift", "metal", "h", "hpp", "c", "cpp", "md", "json", "sh", "txt", "cmake"
        ]

        var rawFiles: [(relPath: String, url: URL, lang: String, content: String, data: Data)] = []

        if let enumerator = fm.enumerator(
            at: rootURL,
            includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) {
            while let itemURL = enumerator.nextObject() as? URL {
                let name = itemURL.lastPathComponent
                if skippedDirs.contains(name) {
                    enumerator.skipDescendants()
                    continue
                }
                let values = try? itemURL.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])
                if values?.isDirectory == true {
                    continue
                }
                guard values?.isRegularFile == true else { continue }
                let ext = itemURL.pathExtension.lowercased()
                let isCMake = (name == "CMakeLists.txt")
                let isLicense = (name == "LICENSE")
                guard allowedExts.contains(ext) || isCMake || isLicense else { continue }

                guard let data = try? Data(contentsOf: itemURL), data.count <= 2_000_000 else { continue }
                let content = String(decoding: data, as: UTF8.self)
                let relPath = itemURL.path.replacingOccurrences(of: rootURL.path + "/", with: "")
                let lang = classifyLanguage(ext: ext, name: name)
                rawFiles.append((relPath, itemURL, lang, content, data))
            }
        }

        rawFiles.sort { $0.relPath < $1.relPath }

        var langCounts: [String: Int] = [:]
        var totalLOC = 0
        var totalBytes = 0
        var combinedDigestString = ""

        // Map target folder prefixes to representative hub files for Swift module imports
        let moduleAnchorMap: [String: String] = [
            "RhenCABI": "rhen_core/include/rhen/rhen_c_api.h",
            "SharedCore": "apps/SharedCore/SiliconTelemetryEngine.swift",
            "RhenOpticalCompositor": "apps/RhenOpticalCompositor/Pipeline/MetalContextSingleton.swift",
            "RheniumWidgets": "apps/Widgets/RheniumWidgetBundle.swift",
            "RheniumEdgePro": "apps/iPadEdgePro/EdgeProSpatialShell.swift",
            "RheniumPocket": "apps/iPhonePocket/PocketSpatialShell.swift",
            "RheniumStudio": "apps/MacStudio/SpatialStudioShell.swift"
        ]

        let existingPathSet = Set(rawFiles.map(\.relPath))
        var basenameToPath: [String: String] = [:]
        for f in rawFiles {
            basenameToPath[(f.relPath as NSString).lastPathComponent] = f.relPath
        }

        var edges: [XRayDependencyEdge] = []
        var seenEdges: Set<String> = []
        var findings: [XRayHygieneFinding] = []
        var preliminaryNodes: [XRayFileNode] = []

        for file in rawFiles {
            let lines = file.content.split(separator: "\n", omittingEmptySubsequences: false)
            let loc = lines.count
            totalLOC += loc
            totalBytes += file.data.count
            langCounts[file.lang, default: 0] += 1

            let sha = SHA256.hash(data: file.data).map { String(format: "%02x", $0) }.joined()
            combinedDigestString.append("\(file.relPath):\(sha)\n")

            var parsedImports: [String] = []
            for (idx, rawLine) in lines.enumerated() {
                let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("import ") {
                    let token = trimmed
                        .replacingOccurrences(of: "import ", with: "")
                        .split(separator: " ").first.map(String.init) ?? ""
                    if !token.isEmpty {
                        parsedImports.append(token)
                        if let anchor = moduleAnchorMap[token],
                           existingPathSet.contains(anchor),
                           anchor != file.relPath {
                            let edge = XRayDependencyEdge(
                                sourceID: file.relPath,
                                targetID: anchor,
                                evidenceLine: idx + 1,
                                kind: "SwiftTargetImport"
                            )
                            if seenEdges.insert(edge.id).inserted {
                                edges.append(edge)
                            }
                        }
                    }
                } else if trimmed.hasPrefix("#include \"") {
                    let parts = trimmed.split(separator: "\"")
                    if parts.count >= 2 {
                        let inc = String(parts[1])
                        parsedImports.append(inc)
                        let base = (inc as NSString).lastPathComponent
                        if let target = basenameToPath[base], target != file.relPath {
                            let edge = XRayDependencyEdge(
                                sourceID: file.relPath,
                                targetID: target,
                                evidenceLine: idx + 1,
                                kind: "CInclude"
                            )
                            if seenEdges.insert(edge.id).inserted {
                                edges.append(edge)
                            }
                        }
                    }
                }

                // Detect references inside MODULE_MANIFEST.json or Package.swift or Swift views to shader/source filenames
                if file.relPath == "MODULE_MANIFEST.json" || file.relPath.hasSuffix("MetalContextSingleton.swift") || file.relPath.hasSuffix("SpatialStudioShell.swift") {
                    for (candidateBase, candidateRel) in basenameToPath where candidateRel != file.relPath {
                        if candidateBase.count > 6 && trimmed.contains(candidateBase) {
                            let edge = XRayDependencyEdge(
                                sourceID: file.relPath,
                                targetID: candidateRel,
                                evidenceLine: idx + 1,
                                kind: "ManifestBinding"
                            )
                            if seenEdges.insert(edge.id).inserted {
                                edges.append(edge)
                            }
                        }
                    }
                }
            }

            // Hollow / inadequate test auditor
            if file.relPath.hasPrefix("tests/") && file.relPath.hasSuffix(".swift") {
                let assertCount = lines.filter {
                    $0.contains("XCTAssert") || $0.contains("#expect") || $0.contains("#require")
                }.count
                if assertCount == 0 {
                    findings.append(XRayHygieneFinding(
                        id: "hollow.\(file.relPath)",
                        category: "HOLLOW_TEST",
                        severity: "HIGH",
                        filePath: file.relPath,
                        lineNumber: 1,
                        summary: "Test suite contains zero executable assertions",
                        evidenceDetail: "\(file.relPath) declares test code without XCTAssert/#expect verification."
                    ))
                }
            }

            preliminaryNodes.append(XRayFileNode(
                id: file.relPath,
                fileName: (file.relPath as NSString).lastPathComponent,
                language: file.lang,
                byteSize: file.data.count,
                lineCount: loc,
                sha256: sha,
                imports: parsedImports,
                inDegree: 0,
                outDegree: 0,
                transitiveBlastRadius: 0,
                centralityScore: 0,
                isOrphanCandidate: false
            ))
        }

        // Intra-module sibling linkage: link files within same target directory to target anchor so blast radius reflects module cohesion
        for node in preliminaryNodes where node.language == "Swift" {
            for (_, anchor) in moduleAnchorMap where existingPathSet.contains(anchor) && node.id != anchor {
                let anchorDir = (anchor as NSString).deletingLastPathComponent
                let topModuleDir = anchorDir.split(separator: "/").prefix(2).joined(separator: "/")
                if !topModuleDir.isEmpty && node.id.hasPrefix(topModuleDir + "/") {
                    let edge = XRayDependencyEdge(
                        sourceID: anchor,
                        targetID: node.id,
                        evidenceLine: 1,
                        kind: "ModuleCohesion"
                    )
                    if seenEdges.insert(edge.id).inserted {
                        edges.append(edge)
                    }
                }
            }
        }

        // Doc-vs-Code drift audit on MODULE_MANIFEST.json paths
        let manifestURL = rootURL.appendingPathComponent("MODULE_MANIFEST.json")
        if let mData = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(RheniumModuleManifest.self, from: mData) {
            for core in manifest.immutable_core_kernel where !existingPathSet.contains(core.path) {
                findings.append(XRayHygieneFinding(
                    id: "drift.core.\(core.id)",
                    category: "DOC_CODE_DRIFT",
                    severity: "HIGH",
                    filePath: "MODULE_MANIFEST.json",
                    lineNumber: 1,
                    summary: "Manifest core path missing on disk: \(core.path)",
                    evidenceDetail: "Immutable core descriptor '\(core.id)' points to missing file '\(core.path)'."
                ))
            }
            for sh in manifest.hot_editable_shaders where !existingPathSet.contains(sh.path) {
                findings.append(XRayHygieneFinding(
                    id: "drift.shader.\(sh.id)",
                    category: "DOC_CODE_DRIFT",
                    severity: "HIGH",
                    filePath: "MODULE_MANIFEST.json",
                    lineNumber: 1,
                    summary: "Manifest shader path missing on disk: \(sh.path)",
                    evidenceDetail: "Shader descriptor '\(sh.id)' points to missing file '\(sh.path)'."
                ))
            }
            for ws in manifest.hot_editable_workspaces where !ws.id.hasPrefix("ws.custom.") && !existingPathSet.contains(ws.source_path) {
                findings.append(XRayHygieneFinding(
                    id: "drift.ws.\(ws.id)",
                    category: "DOC_CODE_DRIFT",
                    severity: "WARN",
                    filePath: "MODULE_MANIFEST.json",
                    lineNumber: 1,
                    summary: "Workspace source missing on disk: \(ws.source_path)",
                    evidenceDetail: "Workspace '\(ws.id)' references '\(ws.source_path)' which was not found."
                ))
            }
        }

        // Compute degrees, reverse-dependency transitive blast radius, cycles, and orphans
        var outAdj: [String: [String]] = [:]
        var revAdj: [String: [String]] = [:]
        for e in edges {
            outAdj[e.sourceID, default: []].append(e.targetID)
            revAdj[e.targetID, default: []].append(e.sourceID)
        }

        let maxNodes = max(1, preliminaryNodes.count)
        for idx in preliminaryNodes.indices {
            let id = preliminaryNodes[idx].id
            let outD = outAdj[id]?.count ?? 0
            let inD = revAdj[id]?.count ?? 0

            // BFS over reverse edges (who breaks if `id` changes?)
            var visited: Set<String> = [id]
            var queue: [String] = [id]
            var head = 0
            while head < queue.count {
                let curr = queue[head]
                head += 1
                for dependent in revAdj[curr] ?? [] where visited.insert(dependent).inserted {
                    queue.append(dependent)
                }
            }
            let blast = visited.count - 1
            let centrality = Double(inD * 2 + outD + blast) / Double(maxNodes * 2)
            let isCodeFile = (preliminaryNodes[idx].language == "Swift" || preliminaryNodes[idx].language == "Metal")
            let isEntrypoint = id.hasSuffix("App.swift") || id.hasPrefix("tests/") || id == "Package.swift"
            let orphan = isCodeFile && !isEntrypoint && inD == 0 && outD == 0

            preliminaryNodes[idx].inDegree = inD
            preliminaryNodes[idx].outDegree = outD
            preliminaryNodes[idx].transitiveBlastRadius = blast
            preliminaryNodes[idx].centralityScore = min(1.0, centrality)
            preliminaryNodes[idx].isOrphanCandidate = orphan

            if orphan {
                findings.append(XRayHygieneFinding(
                    id: "orphan.\(id)",
                    category: "ORPHAN",
                    severity: "INFO",
                    filePath: id,
                    lineNumber: 1,
                    summary: "Isolated source unit with zero inbound/outbound edges",
                    evidenceDetail: "\(id) has inDegree=0 and outDegree=0 in current dependency scan."
                ))
            }
        }

        // Cycle check via 3-color DFS on SwiftTargetImport/CInclude edges
        var color: [String: Int] = [:] // 0=unvisited, 1=visiting, 2=done
        let codeEdges = edges.filter { $0.kind == "SwiftTargetImport" || $0.kind == "CInclude" }
        var strictAdj: [String: [String]] = [:]
        for ce in codeEdges {
            strictAdj[ce.sourceID, default: []].append(ce.targetID)
        }
        func dfsCycle(_ u: String) {
            color[u] = 1
            for v in strictAdj[u] ?? [] {
                if color[v] == 1 {
                    findings.append(XRayHygieneFinding(
                        id: "cycle.\(u)->\(v)",
                        category: "CYCLE",
                        severity: "HIGH",
                        filePath: u,
                        lineNumber: 1,
                        summary: "Circular dependency detected: \(u) <-> \(v)",
                        evidenceDetail: "Direct/transitive import cycle discovered between \(u) and \(v)."
                    ))
                } else if (color[v] ?? 0) == 0 {
                    dfsCycle(v)
                }
            }
            color[u] = 2
        }
        for n in preliminaryNodes where (color[n.id] ?? 0) == 0 {
            dfsCycle(n.id)
        }

        let aggSHA = SHA256.hash(data: Data(combinedDigestString.utf8))
            .map { String(format: "%02x", $0) }.joined()
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0

        return WorkspaceXRayReport(
            scannedRootPath: rootURL.path,
            scannedAt: Date(),
            scanDurationMs: elapsedMs,
            totalFiles: preliminaryNodes.count,
            totalLinesOfCode: totalLOC,
            totalBytes: totalBytes,
            aggregateTreeSHA256: aggSHA,
            languageCounts: langCounts,
            nodes: preliminaryNodes,
            edges: edges,
            findings: findings
        )
    }

    nonisolated private static func classifyLanguage(ext: String, name: String) -> String {
        if name == "CMakeLists.txt" || ext == "cmake" { return "CMake" }
        switch ext {
        case "swift": return "Swift"
        case "metal": return "Metal"
        case "h", "hpp", "c", "cpp": return "C/C++"
        case "md": return "Markdown"
        case "json": return "JSON"
        case "sh": return "Shell"
        default: return "Text"
        }
    }
}
