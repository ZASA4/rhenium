import Foundation
import CryptoKit

public struct ImmutableCoreDescriptor: Codable, Identifiable, Equatable, Sendable {
    public var id: String
    public var name: String
    public var path: String
    public var mutability: String
    public var description: String
}

public struct LineageTrustBridgeDescriptor: Codable, Identifiable, Equatable, Sendable {
    public var id: String { codename }
    public var codename: String
    public var subsystem: String
    public var role: String
    public var target_workspace: String
}

public struct ShaderModuleDescriptor: Codable, Identifiable, Equatable, Sendable {
    public var id: String
    public var name: String
    public var path: String
    public var entry_points: [String]
    public var bound_views: [String]
}

public struct SpatialWorkspaceDescriptor: Codable, Identifiable, Equatable, Sendable {
    public var id: String
    public var order: Int
    public var title_en: String
    public var title_ar: String
    public var symbol: String
    public var accent_hex: String
    public var source_path: String
    public var enabled: Bool
    public var pinned_in_dock: Bool
    public var custom_notes: String?

    public init(
        id: String,
        order: Int,
        title_en: String,
        title_ar: String,
        symbol: String,
        accent_hex: String,
        source_path: String,
        enabled: Bool = true,
        pinned_in_dock: Bool = true,
        custom_notes: String? = nil
    ) {
        self.id = id
        self.order = order
        self.title_en = title_en
        self.title_ar = title_ar
        self.symbol = symbol
        self.accent_hex = accent_hex
        self.source_path = source_path
        self.enabled = enabled
        self.pinned_in_dock = pinned_in_dock
        self.custom_notes = custom_notes
    }

    public func title(for mode: AppLanguageMode) -> String {
        mode.isArabic ? title_ar : title_en
    }
}

public struct WidgetModuleDescriptor: Codable, Identifiable, Equatable, Sendable {
    public var id: String
    public var title_en: String
    public var title_ar: String
    public var source_path: String

    public func title(for mode: AppLanguageMode) -> String {
        mode.isArabic ? title_ar : title_en
    }
}

public struct RheniumModuleManifest: Codable, Equatable, Sendable {
    public var schema_version: String
    public var platform_identity: String
    public var strict_single_workspace: Bool
    public var immutable_core_kernel: [ImmutableCoreDescriptor]
    public var lineage_trust_bridges: [LineageTrustBridgeDescriptor]
    public var hot_editable_shaders: [ShaderModuleDescriptor]
    public var hot_editable_workspaces: [SpatialWorkspaceDescriptor]
    public var hot_editable_widgets: [WidgetModuleDescriptor]
}

/// Hot-pluggable registry enforcing separation between the Immutable Core Kernel and Hot-Editable Workspaces/Shaders/Widgets.
@MainActor
public final class SpatialPluginRegistry: ObservableObject {
    public static let shared = SpatialPluginRegistry()

    @Published public private(set) var manifest: RheniumModuleManifest
    @Published public private(set) var manifestSHA256: String = ""

    public let workspaceRoot: URL
    public var manifestURL: URL { workspaceRoot.appendingPathComponent("MODULE_MANIFEST.json") }

    public init(workspaceRoot: URL = RheniumWorkspaceLocator.resolveRootURL()) {
        self.workspaceRoot = workspaceRoot
        let loaded = Self.loadFromDiskOrFallback(root: workspaceRoot)
        self.manifest = loaded.0
        self.manifestSHA256 = loaded.1
    }

    public var activeDockWorkspaces: [SpatialWorkspaceDescriptor] {
        manifest.hot_editable_workspaces
            .filter { $0.enabled && $0.pinned_in_dock }
            .sorted { $0.order < $1.order }
    }

    public var enabledWorkspaces: [SpatialWorkspaceDescriptor] {
        manifest.hot_editable_workspaces
            .filter(\.enabled)
            .sorted { $0.order < $1.order }
    }

    public var allWorkspacesSorted: [SpatialWorkspaceDescriptor] {
        manifest.hot_editable_workspaces.sorted { $0.order < $1.order }
    }

    public func isImmutableCorePath(_ relativePath: String) -> Bool {
        let cleaned = relativePath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        return manifest.immutable_core_kernel.contains { $0.path == cleaned }
    }

    public func reloadFromDisk() throws {
        let data = try Data(contentsOf: manifestURL)
        let decoded = try JSONDecoder().decode(RheniumModuleManifest.self, from: data)
        guard decoded.platform_identity == "RHENIUM v1.0", !decoded.hot_editable_workspaces.isEmpty else {
            throw NSError(domain: "SpatialPluginRegistry", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Invalid MODULE_MANIFEST.json identity or empty workspace list."
            ])
        }
        self.manifest = decoded
        self.manifestSHA256 = Self.sha256Hex(of: data)
    }

    public func toggleWorkspaceEnabled(id: String) {
        guard let idx = manifest.hot_editable_workspaces.firstIndex(where: { $0.id == id }) else { return }
        // Never allow disabling the last remaining enabled workspace.
        if manifest.hot_editable_workspaces[idx].enabled && enabledWorkspaces.count <= 1 {
            return
        }
        manifest.hot_editable_workspaces[idx].enabled.toggle()
    }

    public func toggleDockPinned(id: String) {
        guard let idx = manifest.hot_editable_workspaces.firstIndex(where: { $0.id == id }) else { return }
        if manifest.hot_editable_workspaces[idx].pinned_in_dock && activeDockWorkspaces.count <= 1 {
            return
        }
        manifest.hot_editable_workspaces[idx].pinned_in_dock.toggle()
    }

    public func moveWorkspace(id: String, delta: Int) {
        var sorted = allWorkspacesSorted
        guard let currentIndex = sorted.firstIndex(where: { $0.id == id }) else { return }
        let targetIndex = max(0, min(sorted.count - 1, currentIndex + delta))
        guard targetIndex != currentIndex else { return }
        let item = sorted.remove(at: currentIndex)
        sorted.insert(item, at: targetIndex)
        for i in sorted.indices {
            sorted[i].order = i + 1
        }
        manifest.hot_editable_workspaces = sorted
    }

    @discardableResult
    public func registerCustomWorkspace(
        titleEN: String,
        titleAR: String,
        symbol: String = "sparkles.rectangle.stack.fill",
        accentHex: String = "#38BDF8",
        notes: String = "Custom hot-plugged RHENIUM v1.0 workspace module"
    ) -> SpatialWorkspaceDescriptor {
        let slug = titleEN
            .lowercased()
            .replacingOccurrences(of: " ", with: "_")
            .filter { $0.isLetter || $0.isNumber || $0 == "_" }
        let uniqueID = "ws.custom.\(slug.isEmpty ? "panel" : slug)_\(Int(Date().timeIntervalSince1970) % 10000)"
        let nextOrder = (manifest.hot_editable_workspaces.map(\.order).max() ?? 12) + 1
        let descriptor = SpatialWorkspaceDescriptor(
            id: uniqueID,
            order: nextOrder,
            title_en: titleEN,
            title_ar: titleAR.isEmpty ? titleEN : titleAR,
            symbol: symbol,
            accent_hex: accentHex,
            source_path: "apps/MacStudio/Workspaces/Custom/\(uniqueID).json",
            enabled: true,
            pinned_in_dock: true,
            custom_notes: notes
        )
        manifest.hot_editable_workspaces.append(descriptor)
        return descriptor
    }

    /// Safely quarantines a workspace entry into _quarantine/ without ever deleting built-in core source files.
    @discardableResult
    public func quarantineRemoveWorkspace(id: String) throws -> URL? {
        guard let idx = manifest.hot_editable_workspaces.firstIndex(where: { $0.id == id }) else {
            return nil
        }
        guard manifest.hot_editable_workspaces.count > 1 else { return nil }
        let removed = manifest.hot_editable_workspaces.remove(at: idx)

        let quarantineDir = workspaceRoot
            .appendingPathComponent("_quarantine", isDirectory: true)
            .appendingPathComponent("removed_workspaces", isDirectory: true)
        try FileManager.default.createDirectory(at: quarantineDir, withIntermediateDirectories: true)
        let archiveURL = quarantineDir.appendingPathComponent("\(removed.id)_\(Int(Date().timeIntervalSince1970)).json")
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(removed).write(to: archiveURL, options: .atomic)
        return archiveURL
    }

    public func serializedManifestData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(manifest)
    }

    nonisolated private static func loadFromDiskOrFallback(root: URL) -> (RheniumModuleManifest, String) {
        let url = root.appendingPathComponent("MODULE_MANIFEST.json")
        if let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode(RheniumModuleManifest.self, from: data) {
            return (decoded, sha256Hex(of: data))
        }
        let fallback = RheniumModuleManifest(
            schema_version: "1.0.0",
            platform_identity: "RHENIUM v1.0",
            strict_single_workspace: true,
            immutable_core_kernel: [],
            lineage_trust_bridges: [],
            hot_editable_shaders: [],
            hot_editable_workspaces: [
                SpatialWorkspaceDescriptor(
                    id: "ws.project_factory",
                    order: 1,
                    title_en: "Project Factory & Debate",
                    title_ar: "مصنع المشاريع والمناظرة",
                    symbol: "cpu.fill",
                    accent_hex: "#76B900",
                    source_path: "apps/MacStudio/Workspaces/ProjectFactoryAndDebateView.swift"
                )
            ],
            hot_editable_widgets: []
        )
        let data = (try? JSONEncoder().encode(fallback)) ?? Data()
        return (fallback, sha256Hex(of: data))
    }

    nonisolated public static func sha256Hex(of data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
