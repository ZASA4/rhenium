import Foundation
import Metal
import CryptoKit
import RhenCABI

public struct DoctorValidationOutcome: Sendable, Equatable {
    public let passed: Bool
    public let autoRepaired: Bool
    public let repairedData: Data?
    public let metalGatePassed: Bool
    public let manifestABIGatePassed: Bool
    public let diagnostics: [String]
}

/// Isolated validation & automatic drift-repair gate protecting RHENIUM v1.0 during manual and automated self-edits.
public enum AutoHealDoctor {

    /// Validates a candidate file edit against Ring-0 protection, JSON/Manifest ABI schemas, and live Apple M3 Pro Metal 3 shader compilation.
    public static func validateCandidateEdit(
        relativePath: String,
        candidateData: Data,
        immutablePaths: Set<String>,
        requiredShaderEntryPoints: [String] = [],
        runSwiftBuildGate: Bool = false,
        workspaceRoot: URL = RheniumWorkspaceLocator.resolveRootURL()
    ) -> DoctorValidationOutcome {
        let cleaned = relativePath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        var logs: [String] = []

        // Gate 0: Ring-0 Immutable Core Protection
        if immutablePaths.contains(cleaned) {
            return DoctorValidationOutcome(
                passed: false,
                autoRepaired: false,
                repairedData: nil,
                metalGatePassed: true,
                manifestABIGatePassed: false,
                diagnostics: ["RING-0 VIOLATION: '\(cleaned)' is locked under IMMUTABLE_CORE and cannot be mutated at runtime."]
            )
        }

        // Gate 1: JSON / MODULE_MANIFEST / StudioLayoutSchema validation + Auto-Repair
        if cleaned == "MODULE_MANIFEST.json" {
            return validateOrAutoRepairManifest(candidateData: candidateData)
        } else if cleaned.hasSuffix(".json") {
            do {
                _ = try JSONSerialization.jsonObject(with: candidateData, options: [])
                logs.append("JSON schema syntax verified for \(cleaned).")
            } catch {
                return DoctorValidationOutcome(
                    passed: false,
                    autoRepaired: false,
                    repairedData: nil,
                    metalGatePassed: true,
                    manifestABIGatePassed: false,
                    diagnostics: ["JSON PARSE FAILURE in \(cleaned): \(error.localizedDescription)"]
                )
            }
        }

        // Gate 2: Live Hardware Metal 3 Compiler Gate on Apple M3 Pro
        if cleaned.hasSuffix(".metal") {
            let source = String(decoding: candidateData, as: UTF8.self)
            let metalResult = compileAndVerifyMetalSource(
                source: source,
                requiredFunctions: requiredShaderEntryPoints
            )
            if !metalResult.passed {
                return DoctorValidationOutcome(
                    passed: false,
                    autoRepaired: false,
                    repairedData: nil,
                    metalGatePassed: false,
                    manifestABIGatePassed: true,
                    diagnostics: metalResult.messages
                )
            }
            logs.append(contentsOf: metalResult.messages)
        }

        // Gate 3: Optional isolated swift build verification for Swift source edits
        if runSwiftBuildGate && cleaned.hasSuffix(".swift") {
            let buildRes = runSwiftBuildSyntaxCheck(workspaceRoot: workspaceRoot)
            if !buildRes.passed {
                return DoctorValidationOutcome(
                    passed: false,
                    autoRepaired: false,
                    repairedData: nil,
                    metalGatePassed: true,
                    manifestABIGatePassed: false,
                    diagnostics: ["SWIFT BUILD GATE FAILED: \(buildRes.output)"]
                )
            }
            logs.append("Isolated Swift 6 build verification passed.")
        }

        if logs.isEmpty {
            logs.append("Candidate edit verified cleanly for \(cleaned).")
        }

        return DoctorValidationOutcome(
            passed: true,
            autoRepaired: false,
            repairedData: nil,
            metalGatePassed: true,
            manifestABIGatePassed: true,
            diagnostics: logs
        )
    }

    /// Compiles MSL source directly on the live Apple Silicon MTLDevice and verifies required kernel/vertex/fragment functions exist.
    public static func compileAndVerifyMetalSource(
        source: String,
        requiredFunctions: [String]
    ) -> (passed: Bool, messages: [String]) {
        guard !source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return (false, ["METAL GATE: Empty shader source rejected."])
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            return (false, ["METAL GATE: Hardware MTLDevice unavailable."])
        }
        let options = MTLCompileOptions()
        options.fastMathEnabled = true
        do {
            let library = try device.makeLibrary(source: source, options: options)
            let exported = Set(library.functionNames)
            for fn in requiredFunctions where !exported.contains(fn) {
                return (
                    false,
                    ["METAL ENTRYPOINT MISSING: Required function '\(fn)' not found in compiled MTLLibrary (found: \(exported.sorted().joined(separator: ", ")))."]
                )
            }
            return (
                true,
                ["METAL 3 HARDWARE COMPILER PASS on \(device.name): verified functions [\(library.functionNames.sorted().joined(separator: ", "))]."]
            )
        } catch {
            return (false, ["METAL 3 COMPILER ERROR on \(device.name): \(error.localizedDescription)"])
        }
    }

    /// Validates MODULE_MANIFEST.json and automatically heals recoverable drift (such as drifted version identity or all-disabled workspaces).
    private static func validateOrAutoRepairManifest(candidateData: Data) -> DoctorValidationOutcome {
        do {
            var decoded = try JSONDecoder().decode(RheniumModuleManifest.self, from: candidateData)
            var repaired = false
            var notes: [String] = []

            if decoded.platform_identity != String(cString: rhen_abi_identity_banner()) {
                decoded.platform_identity = "RHENIUM v1.0"
                repaired = true
                notes.append("AUTO-REPAIR: Restored locked platform_identity='RHENIUM v1.0'.")
            }

            if decoded.hot_editable_workspaces.isEmpty {
                return DoctorValidationOutcome(
                    passed: false,
                    autoRepaired: false,
                    repairedData: nil,
                    metalGatePassed: true,
                    manifestABIGatePassed: false,
                    diagnostics: ["MANIFEST ABI VIOLATION: hot_editable_workspaces cannot be empty."]
                )
            }

            if !decoded.hot_editable_workspaces.contains(where: \.enabled) {
                decoded.hot_editable_workspaces[0].enabled = true
                decoded.hot_editable_workspaces[0].pinned_in_dock = true
                repaired = true
                notes.append("AUTO-REPAIR: Re-enabled primary workspace '\(decoded.hot_editable_workspaces[0].id)' so Studio never boots blank.")
            }

            if repaired {
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                let fixedBytes = try enc.encode(decoded)
                return DoctorValidationOutcome(
                    passed: true,
                    autoRepaired: true,
                    repairedData: fixedBytes,
                    metalGatePassed: true,
                    manifestABIGatePassed: true,
                    diagnostics: notes
                )
            }

            return DoctorValidationOutcome(
                passed: true,
                autoRepaired: false,
                repairedData: nil,
                metalGatePassed: true,
                manifestABIGatePassed: true,
                diagnostics: ["MODULE_MANIFEST.json ABI & identity lock verified (\(decoded.hot_editable_workspaces.count) workspaces)."]
            )
        } catch {
            return DoctorValidationOutcome(
                passed: false,
                autoRepaired: false,
                repairedData: nil,
                metalGatePassed: true,
                manifestABIGatePassed: false,
                diagnostics: ["MANIFEST CORRUPTION DETECTED: \(error.localizedDescription)"]
            )
        }
    }

    public static func runSwiftBuildSyntaxCheck(workspaceRoot: URL) -> (passed: Bool, output: String) {
        #if os(macOS)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/swift")
        proc.currentDirectoryURL = workspaceRoot
        var env = ProcessInfo.processInfo.environment
        if FileManager.default.fileExists(atPath: "/Applications/Xcode.app/Contents/Developer") {
            env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
        }
        proc.environment = env
        proc.arguments = ["build"]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            proc.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            let text = String(decoding: data, as: UTF8.self)
            return (proc.terminationStatus == 0, String(text.suffix(800)))
        } catch {
            return (false, error.localizedDescription)
        }
        #else
        return (true, "Swift build gate skipped on standalone edge target.")
        #endif
    }
}
