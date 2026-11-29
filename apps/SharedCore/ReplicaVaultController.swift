import Foundation
import CryptoKit
#if os(macOS)
import AppKit
#endif

public struct LocalReplicaSlotStatus: Identifiable, Equatable, Sendable {
    public var id: String { folderName }
    public let index: Int
    public let folderName: String
    public let roleTitleEN: String
    public let roleTitleAR: String
    public let isImmutableGoldenMaster: Bool
    public var existsOnDisk: Bool
    public var isReadOnlyLocked: Bool
    public var fileCount: Int
    public var manifestSHA256: String
    public var matchesGoldenMaster: Bool
    public var driftedFiles: [String]
}

/// Manages the 5 standalone APFS Copy-on-Write (`cp -cR`) replicas inside gitignored `RHENIUM/_LOCAL_5X_REPLICAS/`.
@MainActor
public final class ReplicaVaultController: ObservableObject {
    public static let shared = ReplicaVaultController()

    public static let canonicalSlots: [(Int, String, String, String, Bool)] = [
        (1, "replica_01_GOLDEN_MASTER", "Immutable Read-Only Reference", "النسخة المرجعية الذهبية المحمية", true),
        (2, "replica_02_ACTIVE_DEV", "Safe Daily Active Development", "نسخة التطوير النشط اليومية", false),
        (3, "replica_03_LAB_EXPERIMENTS", "Forensic & Model Lab Sandbox", "مختبر التجارب الجنائية والنماذج", false),
        (4, "replica_04_UI_DESIGN_SANDBOX", "Optical Shader & UI Sandbox", "صندوق تجارب الشيدر والواجهة البصرية", false),
        (5, "replica_05_EMERGENCY_RESERVE", "Untouched Clean Standby Reserve", "نسخة الطوارئ الاحتياطية النظيفة", false)
    ]

    @Published public private(set) var slots: [LocalReplicaSlotStatus] = []
    @Published public private(set) var lastVaultOperationSummary: String = "Vault initialized."
    @Published public private(set) var isBusy: Bool = false

    public let workspaceRoot: URL
    public var vaultRootURL: URL { workspaceRoot.appendingPathComponent("_LOCAL_5X_REPLICAS", isDirectory: true) }

    public init(workspaceRoot: URL = RheniumWorkspaceLocator.resolveRootURL()) {
        self.workspaceRoot = workspaceRoot
        refreshVaultStatus()
    }

    public func refreshVaultStatus() {
        let fm = FileManager.default
        let goldenDir = vaultRootURL.appendingPathComponent("replica_01_GOLDEN_MASTER", isDirectory: true)
        let goldenMap = Self.computeDirectoryFileHashes(at: goldenDir)
        let goldenRootDigest = Self.aggregateHash(from: goldenMap)

        var updated: [LocalReplicaSlotStatus] = []
        for (idx, name, titleEN, titleAR, isGolden) in Self.canonicalSlots {
            let slotURL = vaultRootURL.appendingPathComponent(name, isDirectory: true)
            let exists = fm.fileExists(atPath: slotURL.path)
            var isReadOnly = false
            var count = 0
            var digest = "NOT_CREATED"
            var matchesGolden = false
            var diffs: [String] = []

            if exists {
                let probeFile = slotURL.appendingPathComponent("MODULE_MANIFEST.json")
                if fm.fileExists(atPath: probeFile.path) {
                    isReadOnly = !fm.isWritableFile(atPath: probeFile.path)
                }
                let slotMap = Self.computeDirectoryFileHashes(at: slotURL)
                count = slotMap.count
                digest = Self.aggregateHash(from: slotMap)
                if !goldenMap.isEmpty {
                    diffs = Self.diffMaps(golden: goldenMap, candidate: slotMap)
                    matchesGolden = diffs.isEmpty && (digest == goldenRootDigest)
                }
            }

            updated.append(LocalReplicaSlotStatus(
                index: idx,
                folderName: name,
                roleTitleEN: titleEN,
                roleTitleAR: titleAR,
                isImmutableGoldenMaster: isGolden,
                existsOnDisk: exists,
                isReadOnlyLocked: isReadOnly,
                fileCount: count,
                manifestSHA256: digest,
                matchesGoldenMaster: matchesGolden,
                driftedFiles: diffs
            ))
        }
        self.slots = updated
    }

    @discardableResult
    public func runVaultScriptCommand(_ subcommand: String) -> (success: Bool, output: String) {
        #if os(macOS)
        isBusy = true
        defer {
            isBusy = false
            refreshVaultStatus()
        }
        let scriptURL = workspaceRoot.appendingPathComponent("tools/manage_5x_replicas.sh")
        guard FileManager.default.fileExists(atPath: scriptURL.path) else {
            let msg = "Script missing at \(scriptURL.path)"
            lastVaultOperationSummary = msg
            return (false, msg)
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
        proc.currentDirectoryURL = workspaceRoot
        proc.arguments = [scriptURL.path, subcommand]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            proc.waitUntilExit()
            let out = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            lastVaultOperationSummary = out.components(separatedBy: "\n").last ?? "Completed \(subcommand)."
            return (proc.terminationStatus == 0, out)
        } catch {
            lastVaultOperationSummary = error.localizedDescription
            return (false, error.localizedDescription)
        }
        #else
        return (false, "APFS 5x Vault is managed on macOS Studio host.")
        #endif
    }

    /// Restores a specific relative file (or MODULE_MANIFEST.json) from `replica_01_GOLDEN_MASTER` or any chosen replica slot.
    @discardableResult
    public func restoreFileFromReplica(slotFolderName: String = "replica_01_GOLDEN_MASTER", relativePath: String) -> Bool {
        let cleaned = relativePath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let sourceURL = vaultRootURL
            .appendingPathComponent(slotFolderName, isDirectory: true)
            .appendingPathComponent(cleaned)
        guard let data = try? Data(contentsOf: sourceURL) else {
            lastVaultOperationSummary = "Restore source not found: \(slotFolderName)/\(cleaned)"
            return false
        }
        let event = LiveSelfEditEngine.shared.applyTransactionalEdit(
            relativePath: cleaned,
            proposedContent: String(decoding: data, as: UTF8.self),
            mode: "REPLICA_RESTORE"
        )
        lastVaultOperationSummary = "Restored \(cleaned) from \(slotFolderName) -> \(event.status)"
        refreshVaultStatus()
        return event.status == "COMMITTED" || event.status == "AUTO_REPAIRED"
    }

    public func revealSlotInFinder(_ slotFolderName: String) {
        #if os(macOS)
        let url = vaultRootURL.appendingPathComponent(slotFolderName, isDirectory: true)
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: url.path)
        } else {
            NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: workspaceRoot.path)
        }
        #endif
    }

    nonisolated public static func computeDirectoryFileHashes(at root: URL) -> [String: String] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: root.path) else { return [:] }
        let skip: Set<String> = [
            ".git", ".build", "build", "_LOCAL_5X_REPLICAS", "_quarantine",
            "models_weights", ".DS_Store", "REPLICA_SHA256.manifest"
        ]
        var result: [String: String] = [:]
        if let enumerator = fm.enumerator(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey],
            options: []
        ) {
            while let url = enumerator.nextObject() as? URL {
                let name = url.lastPathComponent
                if skip.contains(name) {
                    enumerator.skipDescendants()
                    continue
                }
                let vals = try? url.resourceValues(forKeys: [.isRegularFileKey])
                guard vals?.isRegularFile == true,
                      let data = try? Data(contentsOf: url),
                      data.count <= 2_000_000 else { continue }
                let rel = url.path.replacingOccurrences(of: root.path + "/", with: "")
                result[rel] = SpatialPluginRegistry.sha256Hex(of: data)
            }
        }
        return result
    }

    nonisolated public static func aggregateHash(from map: [String: String]) -> String {
        guard !map.isEmpty else { return "EMPTY" }
        let joined = map.keys.sorted().map { "\($0):\(map[$0]!)" }.joined(separator: "\n")
        return SpatialPluginRegistry.sha256Hex(of: Data(joined.utf8))
    }

    nonisolated public static func diffMaps(golden: [String: String], candidate: [String: String]) -> [String] {
        var diffs: [String] = []
        let allKeys = Set(golden.keys).union(candidate.keys).sorted()
        for k in allKeys {
            switch (golden[k], candidate[k]) {
            case let (g?, c?) where g != c:
                diffs.append("MODIFIED: \(k)")
            case (_?, nil):
                diffs.append("MISSING: \(k)")
            case (nil, _?):
                diffs.append("ADDED: \(k)")
            default:
                break
            }
        }
        return diffs
    }
}
