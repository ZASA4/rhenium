import Foundation
import CryptoKit
import RhenCABI

public struct SelfHealAuditEvent: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public let timestamp: Date
    public let mode: String             // "MANUAL_EDIT", "AUTO_REPAIR", "CHAOS_DRILL", "REPLICA_RESTORE"
    public let targetPath: String
    public let status: String           // "COMMITTED", "AUTO_REPAIRED", "QUARANTINED_AND_HEALED"
    public let preEditSHA256: String
    public let finalSHA256: String
    public let checkpointPath: String
    public let quarantineArtifactPath: String?
    public let diagnostics: [String]
}

public struct ChaosDrillResult: Sendable, Equatable {
    public let allPassed: Bool
    public let corruptedManifestQuarantinedAndRestored: Bool
    public let driftedManifestAutoRepaired: Bool
    public let brokenMetalShaderQuarantinedAndRestored: Bool
    public let ring0WriteBlocked: Bool
    public let events: [SelfHealAuditEvent]
}

/// Transactional source/shader/manifest self-editing engine with pre-edit checkpointing, AutoHealDoctor gating, and non-destructive quarantine rollback.
@MainActor
public final class LiveSelfEditEngine: ObservableObject {
    public static let shared = LiveSelfEditEngine()

    @Published public private(set) var auditLog: [SelfHealAuditEvent] = []
    @Published public private(set) var lastChaosDrillResult: ChaosDrillResult?

    public let workspaceRoot: URL
    public var quarantineRoot: URL { workspaceRoot.appendingPathComponent("_quarantine", isDirectory: true) }
    public var checkpointsRoot: URL { quarantineRoot.appendingPathComponent("checkpoints", isDirectory: true) }

    public var onHotShaderReloadRequested: ((String, String) -> Void)?

    public init(workspaceRoot: URL = RheniumWorkspaceLocator.resolveRootURL()) {
        self.workspaceRoot = workspaceRoot
        loadPersistedAuditLog()
    }

    public func readEditableFile(relativePath: String) throws -> String {
        let cleaned = relativePath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let url = workspaceRoot.appendingPathComponent(cleaned)
        let data = try Data(contentsOf: url)
        return String(decoding: data, as: UTF8.self)
    }

    /// Executes an atomic transactional edit with automatic pre-edit snapshot, validation gate, drift auto-repair, or quarantine + rollback.
    @discardableResult
    public func applyTransactionalEdit(
        relativePath: String,
        proposedContent: String,
        mode: String = "MANUAL_EDIT",
        runSwiftBuildGate: Bool = false
    ) -> SelfHealAuditEvent {
        let cleaned = relativePath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let targetURL = workspaceRoot.appendingPathComponent(cleaned)
        let txID = "tx_\(Int(Date().timeIntervalSince1970 * 1000))_\(UUID().uuidString.prefix(6))"
        let txDir = checkpointsRoot.appendingPathComponent(txID, isDirectory: true)
        let fm = FileManager.default
        try? fm.createDirectory(at: txDir, withIntermediateDirectories: true)

        let registry = SpatialPluginRegistry.shared
        let immutableSet = Set(registry.manifest.immutable_core_kernel.map(\.path))
        let requiredShaderFns = registry.manifest.hot_editable_shaders
            .first(where: { $0.path == cleaned })?.entry_points ?? []

        let originalData = try? Data(contentsOf: targetURL)
        let preSHA = originalData.map { SpatialPluginRegistry.sha256Hex(of: $0) } ?? "NEW_FILE"

        // Phase 1: Pre-edit checkpoint snapshot
        let backupFileURL = txDir.appendingPathComponent((cleaned as NSString).lastPathComponent + ".bak")
        if let orig = originalData {
            try? orig.write(to: backupFileURL, options: .atomic)
        }

        // Phase 2: Candidate write (unless Ring-0 immediately blocks before touching disk)
        if immutableSet.contains(cleaned) {
            let blockedEvent = SelfHealAuditEvent(
                id: txID,
                timestamp: Date(),
                mode: mode,
                targetPath: cleaned,
                status: "QUARANTINED_AND_HEALED",
                preEditSHA256: preSHA,
                finalSHA256: preSHA,
                checkpointPath: txDir.path,
                quarantineArtifactPath: nil,
                diagnostics: ["RING-0 WRITE SHIELD: Blocked mutation attempt against immutable core file '\(cleaned)'."]
            )
            record(blockedEvent)
            return blockedEvent
        }

        let candidateData = Data(proposedContent.utf8)
        try? fm.createDirectory(at: targetURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? candidateData.write(to: targetURL, options: .atomic)

        // Phase 3: Isolated AutoHealDoctor validation gate
        let outcome = AutoHealDoctor.validateCandidateEdit(
            relativePath: cleaned,
            candidateData: candidateData,
            immutablePaths: immutableSet,
            requiredShaderEntryPoints: requiredShaderFns,
            runSwiftBuildGate: runSwiftBuildGate,
            workspaceRoot: workspaceRoot
        )

        if outcome.passed {
            // Phase 4A: Commit (or write auto-repaired payload)
            let finalBytes = outcome.repairedData ?? candidateData
            if outcome.autoRepaired {
                try? finalBytes.write(to: targetURL, options: .atomic)
            }
            let finalSHA = SpatialPluginRegistry.sha256Hex(of: finalBytes)
            if cleaned == "MODULE_MANIFEST.json" {
                try? registry.reloadFromDisk()
            } else if cleaned.hasSuffix(".metal") {
                onHotShaderReloadRequested?(cleaned, String(decoding: finalBytes, as: UTF8.self))
            }

            let event = SelfHealAuditEvent(
                id: txID,
                timestamp: Date(),
                mode: outcome.autoRepaired ? "AUTO_REPAIR" : mode,
                targetPath: cleaned,
                status: outcome.autoRepaired ? "AUTO_REPAIRED" : "COMMITTED",
                preEditSHA256: preSHA,
                finalSHA256: finalSHA,
                checkpointPath: txDir.path,
                quarantineArtifactPath: nil,
                diagnostics: outcome.diagnostics
            )
            record(event)
            return event
        } else {
            // Phase 4B: Isolate broken edit into _quarantine/ (non-destructive isolation) and restore verified checkpoint (or GOLDEN_MASTER fallback)
            let safeName = cleaned.replacingOccurrences(of: "/", with: "__")
            let quarantineFileURL = quarantineRoot.appendingPathComponent("quarantined_\(txID)_\(safeName)")
            try? candidateData.write(to: quarantineFileURL, options: .atomic)

            var restoredSHA = "UNCREATED"
            var healNotes = outcome.diagnostics
            if let orig = originalData {
                try? orig.write(to: targetURL, options: .atomic)
                restoredSHA = SpatialPluginRegistry.sha256Hex(of: (try? Data(contentsOf: targetURL)) ?? orig)
                healNotes.append("AUTO-HEAL ROLLBACK COMPLETE: Quarantined broken edit to '\(quarantineFileURL.lastPathComponent)' and restored verified checkpoint (SHA-256 parity = \(restoredSHA == preSHA)).")
            } else if let goldenData = loadFromGoldenMasterFallback(relativePath: cleaned) {
                try? goldenData.write(to: targetURL, options: .atomic)
                restoredSHA = SpatialPluginRegistry.sha256Hex(of: goldenData)
                healNotes.append("AUTO-HEAL GOLDEN RESTORE: Restored '\(cleaned)' from immutable replica_01_GOLDEN_MASTER.")
            } else {
                // Newly created invalid file: move out of workspace tree into quarantine without deleting bytes
                if fm.fileExists(atPath: targetURL.path) {
                    let movedURL = quarantineRoot.appendingPathComponent("unlinked_new_\(txID)_\(safeName)")
                    try? fm.moveItem(at: targetURL, to: movedURL)
                }
                healNotes.append("AUTO-HEAL ISOLATION: Moved invalid newly created file into _quarantine/.")
            }

            if cleaned == "MODULE_MANIFEST.json" {
                try? registry.reloadFromDisk()
            }

            let event = SelfHealAuditEvent(
                id: txID,
                timestamp: Date(),
                mode: mode,
                targetPath: cleaned,
                status: "QUARANTINED_AND_HEALED",
                preEditSHA256: preSHA,
                finalSHA256: restoredSHA,
                checkpointPath: txDir.path,
                quarantineArtifactPath: quarantineFileURL.path,
                diagnostics: healNotes
            )
            record(event)
            return event
        }
    }

    /// Executes a real 4-stage chaos self-healing test against live manifest, shader, and Ring-0 boundaries, leaving the workspace 100% intact.
    @discardableResult
    public func runLiveChaosSelfHealDrill() -> ChaosDrillResult {
        var drillEvents: [SelfHealAuditEvent] = []

        // 1. Ring-0 immutable write block test
        let e1 = applyTransactionalEdit(
            relativePath: "rhen_core/include/rhen/rhen_c_api.h",
            proposedContent: "/* illegal mutation */",
            mode: "CHAOS_DRILL"
        )
        drillEvents.append(e1)
        let ring0OK = (e1.status == "QUARANTINED_AND_HEALED") && (e1.preEditSHA256 == e1.finalSHA256)

        // 2. Corrupt MODULE_MANIFEST.json syntax -> must quarantine & restore exact SHA-256
        let manifestBefore = (try? Data(contentsOf: workspaceRoot.appendingPathComponent("MODULE_MANIFEST.json"))) ?? Data()
        let manifestSHABefore = SpatialPluginRegistry.sha256Hex(of: manifestBefore)
        let e2 = applyTransactionalEdit(
            relativePath: "MODULE_MANIFEST.json",
            proposedContent: "{ BROKEN_JSON_CHAOS ::: [",
            mode: "CHAOS_DRILL"
        )
        drillEvents.append(e2)
        let manifestAfter = (try? Data(contentsOf: workspaceRoot.appendingPathComponent("MODULE_MANIFEST.json"))) ?? Data()
        let corruptManifestOK = (e2.status == "QUARANTINED_AND_HEALED")
            && (SpatialPluginRegistry.sha256Hex(of: manifestAfter) == manifestSHABefore)
            && (e2.quarantineArtifactPath != nil)

        // 3. Inject drifted identity ("RHENIUM v2.0") into sandbox manifest copy -> verify AutoHealDoctor auto-repairs back to "RHENIUM v1.0", then restore exact original bytes
        var driftedJSON = String(decoding: manifestBefore, as: UTF8.self)
            .replacingOccurrences(of: "\"platform_identity\": \"RHENIUM v1.0\"", with: "\"platform_identity\": \"RHENIUM v2.0-DRIFT\"")
        if !driftedJSON.contains("v2.0-DRIFT") {
            driftedJSON = driftedJSON.replacingOccurrences(of: "RHENIUM v1.0", with: "RHENIUM v2.0-DRIFT")
        }
        let e3 = applyTransactionalEdit(
            relativePath: "MODULE_MANIFEST.json",
            proposedContent: driftedJSON,
            mode: "CHAOS_DRILL"
        )
        drillEvents.append(e3)
        let driftedOK = (e3.status == "AUTO_REPAIRED")
        // Restore exact byte-for-byte original formatting of MODULE_MANIFEST.json
        try? manifestBefore.write(to: workspaceRoot.appendingPathComponent("MODULE_MANIFEST.json"), options: .atomic)
        try? SpatialPluginRegistry.shared.reloadFromDisk()

        // 4. Inject broken Metal shader syntax into LiquidGlassPixelEffect.metal -> live M3 Pro compiler catches error, quarantines, and restores 100% exact shader SHA-256
        let shaderRelPath = "apps/RhenOpticalCompositor/Shaders/LiquidGlassPixelEffect.metal"
        let shaderURL = workspaceRoot.appendingPathComponent(shaderRelPath)
        let shaderBefore = (try? Data(contentsOf: shaderURL)) ?? Data()
        let shaderSHABefore = SpatialPluginRegistry.sha256Hex(of: shaderBefore)
        let e4 = applyTransactionalEdit(
            relativePath: shaderRelPath,
            proposedContent: "#include <metal_stdlib>\nvertex float4 brokenSyntax((( { SYNTAX_FAULT; }",
            mode: "CHAOS_DRILL"
        )
        drillEvents.append(e4)
        let shaderAfter = (try? Data(contentsOf: shaderURL)) ?? Data()
        let shaderOK = (e4.status == "QUARANTINED_AND_HEALED")
            && (SpatialPluginRegistry.sha256Hex(of: shaderAfter) == shaderSHABefore)
            && (e4.quarantineArtifactPath != nil)

        let res = ChaosDrillResult(
            allPassed: ring0OK && corruptManifestOK && driftedOK && shaderOK,
            corruptedManifestQuarantinedAndRestored: corruptManifestOK,
            driftedManifestAutoRepaired: driftedOK,
            brokenMetalShaderQuarantinedAndRestored: shaderOK,
            ring0WriteBlocked: ring0OK,
            events: drillEvents
        )
        self.lastChaosDrillResult = res
        return res
    }

    private func loadFromGoldenMasterFallback(relativePath: String) -> Data? {
        let goldenURL = workspaceRoot
            .appendingPathComponent("_LOCAL_5X_REPLICAS", isDirectory: true)
            .appendingPathComponent("replica_01_GOLDEN_MASTER", isDirectory: true)
            .appendingPathComponent(relativePath)
        return try? Data(contentsOf: goldenURL)
    }

    private func record(_ event: SelfHealAuditEvent) {
        auditLog.insert(event, at: 0)
        if auditLog.count > 100 {
            auditLog = Array(auditLog.prefix(100))
        }
        try? FileManager.default.createDirectory(at: quarantineRoot, withIntermediateDirectories: true)
        let logURL = quarantineRoot.appendingPathComponent("autoheal_audit_log.json")
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(auditLog) {
            try? data.write(to: logURL, options: .atomic)
        }
    }

    private func loadPersistedAuditLog() {
        let logURL = quarantineRoot.appendingPathComponent("autoheal_audit_log.json")
        if let data = try? Data(contentsOf: logURL),
           let decoded = try? JSONDecoder().decode([SelfHealAuditEvent].self, from: data) {
            self.auditLog = decoded
        }
    }
}
