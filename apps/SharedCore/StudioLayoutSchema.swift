import Foundation
import SwiftUI

public enum AppLanguageMode: String, Codable, CaseIterable, Sendable {
    case enLTR = "EN_LTR"
    case arRTL = "AR_RTL"

    public var displayBadge: String {
        switch self {
        case .enLTR: return "EN · LTR"
        case .arRTL: return "عربي · RTL"
        }
    }

    public var isArabic: Bool { self == .arRTL }
}

/// Calibrated physical optics and RK4 spring parameters bound directly to Metal 3 shaders.
public struct OpticalUniformsConfig: Codable, Equatable, Sendable {
    public var ior: Double
    public var fresnelPower: Double
    public var chromaticDispersion: Double
    public var kawaseBlurDepth: Double
    public var tsvGlowIntensity: Double
    public var opticalGrain: Double
    public var squircleExponent: Double
    public var rk4Stiffness: Double
    public var rk4Damping: Double

    public static let factoryDefault = OpticalUniformsConfig(
        ior: 1.48,
        fresnelPower: 3.40,
        chromaticDispersion: 0.014,
        kawaseBlurDepth: 1.00,
        tsvGlowIntensity: 0.88,
        opticalGrain: 0.032,
        squircleExponent: 4.40,
        rk4Stiffness: 290.0,
        rk4Damping: 26.0
    )

    public init(
        ior: Double = 1.48,
        fresnelPower: Double = 3.40,
        chromaticDispersion: Double = 0.014,
        kawaseBlurDepth: Double = 1.00,
        tsvGlowIntensity: Double = 0.88,
        opticalGrain: Double = 0.032,
        squircleExponent: Double = 4.40,
        rk4Stiffness: Double = 290.0,
        rk4Damping: Double = 26.0
    ) {
        self.ior = ior
        self.fresnelPower = fresnelPower
        self.chromaticDispersion = chromaticDispersion
        self.kawaseBlurDepth = kawaseBlurDepth
        self.tsvGlowIntensity = tsvGlowIntensity
        self.opticalGrain = opticalGrain
        self.squircleExponent = squircleExponent
        self.rk4Stiffness = rk4Stiffness
        self.rk4Damping = rk4Damping
    }

    public func clampedToSafeEnvelope() -> OpticalUniformsConfig {
        OpticalUniformsConfig(
            ior: min(2.42, max(1.05, ior)),
            fresnelPower: min(8.0, max(1.0, fresnelPower)),
            chromaticDispersion: min(0.06, max(0.0, chromaticDispersion)),
            kawaseBlurDepth: min(3.0, max(0.1, kawaseBlurDepth)),
            tsvGlowIntensity: min(2.0, max(0.1, tsvGlowIntensity)),
            opticalGrain: min(0.12, max(0.0, opticalGrain)),
            squircleExponent: min(8.0, max(2.5, squircleExponent)),
            rk4Stiffness: min(650.0, max(80.0, rk4Stiffness)),
            rk4Damping: min(80.0, max(8.0, rk4Damping))
        )
    }
}

public struct StudioLayoutSnapshot: Codable, Equatable, Sendable {
    public var schemaVersion: String
    public var platformIdentity: String
    public var languageMode: AppLanguageMode
    public var activeWorkspaceID: String
    public var secondarySplitWorkspaceID: String?
    public var showFloatingTelemetryLoupe: Bool
    public var showDesktopFloatingWidgets: Bool
    public var selectedDesktopWidgetID: String
    public var selectedWidgetPreviewSize: String
    public var opticalUniforms: OpticalUniformsConfig

    public static let factoryDefault = StudioLayoutSnapshot(
        schemaVersion: "1.0.0",
        platformIdentity: "RHENIUM v1.0",
        languageMode: .enLTR,
        activeWorkspaceID: "ws.project_factory",
        secondarySplitWorkspaceID: nil,
        showFloatingTelemetryLoupe: true,
        showDesktopFloatingWidgets: false,
        selectedDesktopWidgetID: "widget.silicon_memory",
        selectedWidgetPreviewSize: "Medium",
        opticalUniforms: .factoryDefault
    )
}

/// Manages live optical uniforms, bilingual LTR/RTL state, split workspaces, undo history, and JSON profile persistence.
@MainActor
public final class StudioLayoutController: ObservableObject {
    public static let shared = StudioLayoutController()

    @Published public var state: StudioLayoutSnapshot
    @Published public var showCommandPalette: Bool = false
    @Published public private(set) var undoStack: [StudioLayoutSnapshot] = []
    @Published public private(set) var lastSavedProfilePath: String = ""

    private let workspaceRoot: URL

    public init(workspaceRoot: URL = RheniumWorkspaceLocator.resolveRootURL()) {
        self.workspaceRoot = workspaceRoot
        let profileURL = workspaceRoot
            .appendingPathComponent("_quarantine", isDirectory: true)
            .appendingPathComponent("profiles", isDirectory: true)
            .appendingPathComponent("StudioLayoutSchema.json")

        if let data = try? Data(contentsOf: profileURL),
           let decoded = try? JSONDecoder().decode(StudioLayoutSnapshot.self, from: data) {
            var sanitized = decoded
            sanitized.opticalUniforms = decoded.opticalUniforms.clampedToSafeEnvelope()
            self.state = sanitized
            self.lastSavedProfilePath = profileURL.path
        } else {
            self.state = .factoryDefault
        }
    }

    public func mutate(_ block: (inout StudioLayoutSnapshot) -> Void) {
        if undoStack.count >= 32 {
            undoStack.removeFirst()
        }
        undoStack.append(state)
        block(&state)
        state.opticalUniforms = state.opticalUniforms.clampedToSafeEnvelope()
    }

    public func toggleLanguage() {
        mutate { s in
            s.languageMode = (s.languageMode == .enLTR) ? .arRTL : .enLTR
        }
    }

    public func undoLastChange() {
        guard let previous = undoStack.popLast() else { return }
        state = previous
    }

    public func resetToFactoryDefaults() {
        mutate { s in
            s = .factoryDefault
        }
        _ = try? saveProfile()
    }

    @discardableResult
    public func saveProfile(to customURL: URL? = nil) throws -> URL {
        let targetURL = customURL ?? workspaceRoot
            .appendingPathComponent("_quarantine", isDirectory: true)
            .appendingPathComponent("profiles", isDirectory: true)
            .appendingPathComponent("StudioLayoutSchema.json")
        try FileManager.default.createDirectory(
            at: targetURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(state)
        try data.write(to: targetURL, options: .atomic)
        lastSavedProfilePath = targetURL.path
        return targetURL
    }

    public func loadProfile(from url: URL) throws {
        let data = try Data(contentsOf: url)
        var decoded = try JSONDecoder().decode(StudioLayoutSnapshot.self, from: data)
        decoded.opticalUniforms = decoded.opticalUniforms.clampedToSafeEnvelope()
        mutate { s in
            s = decoded
        }
        lastSavedProfilePath = url.path
    }

    public func localized(_ en: String, _ ar: String) -> String {
        state.languageMode.isArabic ? ar : en
    }
}

/// Resolves the canonical RHENIUM/ workspace directory reliably whether launched from CLI, SwiftPM tests, or .app bundle.
public enum RheniumWorkspaceLocator {
    public static func resolveRootURL() -> URL {
        let fm = FileManager.default
        if let envRoot = ProcessInfo.processInfo.environment["RHENIUM_WORKSPACE_ROOT"],
           fm.fileExists(atPath: (envRoot as NSString).appendingPathComponent("MODULE_MANIFEST.json")) {
            return URL(fileURLWithPath: envRoot, isDirectory: true)
        }

        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        if fm.fileExists(atPath: cwd.appendingPathComponent("MODULE_MANIFEST.json").path) {
            return cwd
        }

        // Walk upward from compile-time source path (#filePath -> apps/SharedCore/StudioLayoutSchema.swift -> RHENIUM/)
        let compileFileURL = URL(fileURLWithPath: #filePath)
        let candidateFromSource = compileFileURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        if fm.fileExists(atPath: candidateFromSource.appendingPathComponent("MODULE_MANIFEST.json").path) {
            return candidateFromSource
        }

        // Walk upward from Bundle.main (e.g. RHENIUM/build/RHENIUM Studio.app -> RHENIUM/)
        var probe = Bundle.main.bundleURL
        for _ in 0..<5 {
            probe = probe.deletingLastPathComponent()
            if fm.fileExists(atPath: probe.appendingPathComponent("MODULE_MANIFEST.json").path) {
                return probe
            }
        }

        return candidateFromSource
    }
}
