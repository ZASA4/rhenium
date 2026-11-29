import SwiftUI
import SharedCore

/// `Cmd+K` Spatial Command Palette searching all 12 workspaces, 16 engineering sectors, self-heal drills, and 5x replica actions.
public struct SpatialCommandPalette: View {
    @ObservedObject private var registry = SpatialPluginRegistry.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @ObservedObject private var selfEdit = LiveSelfEditEngine.shared
    @ObservedObject private var vault = ReplicaVaultController.shared

    public var onToggleDesktopWidgets: () -> Void
    @State private var query: String = ""

    public init(onToggleDesktopWidgets: @escaping () -> Void) {
        self.onToggleDesktopWidgets = onToggleDesktopWidgets
    }

    public var body: some View {
        ZStack {
            Color.black.opacity(0.68)
                .ignoresSafeArea()
                .onTapGesture {
                    layout.showCommandPalette = false
                }

            LiquidGlassSlab(outerRadius: 24, padding: 18, accentHex: "#38BDF8", elevationDepth: 1.8) {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 10) {
                        Image(systemName: "magnifyingglass")
                            .foregroundStyle(RheniumPalette.cryoCyan)
                        TextField(
                            layout.localized("Jump to workspace, forensic lab, shader, or run Chaos Self-Heal…", "انتقل إلى مساحة عمل أو مختبر جنائي أو نفذ فحص الشفاء الذاتي…"),
                            text: $query
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(RheniumPalette.textPrimary)

                        Button("ESC") {
                            layout.showCommandPalette = false
                        }
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(RheniumPalette.titaniumElev2)
                        .foregroundStyle(RheniumPalette.textSecondary)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .buttonStyle(.plain)
                    }
                    .padding(10)
                    .background(RheniumPalette.titaniumElev1)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                    ScrollView {
                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(filteredWorkspaces) { ws in
                                Button {
                                    layout.mutate { $0.activeWorkspaceID = ws.id }
                                    layout.showCommandPalette = false
                                } label: {
                                    HStack {
                                        Image(systemName: ws.symbol)
                                            .foregroundStyle(RheniumPalette.color(fromHex: ws.accent_hex))
                                            .frame(width: 22)
                                        Text(ws.title(for: layout.state.languageMode))
                                            .font(.system(size: 12.5, weight: .semibold))
                                            .foregroundStyle(RheniumPalette.textPrimary)
                                        Spacer()
                                        Text(ws.id)
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundStyle(RheniumPalette.textMuted)
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 8)
                                    .background(RheniumPalette.titaniumElev2.opacity(0.65))
                                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                }
                                .buttonStyle(.plain)
                            }

                            Divider().overlay(Color.white.opacity(0.1))

                            paletteActionRow(
                                icon: "pip.enter",
                                title: layout.localized("Toggle Floating Desktop Liquid-Glass Widgets", "تشغيل/إيقاف ودجت سطح المكتب العائمة"),
                                badge: "NSPanel",
                                accent: RheniumPalette.emerald
                            ) {
                                onToggleDesktopWidgets()
                                layout.showCommandPalette = false
                            }

                            paletteActionRow(
                                icon: "bolt.heart.fill",
                                title: layout.localized("Execute Live 4-Stage Self-Heal Chaos Drill", "تنفيذ اختبار الفوضى والشفاء الذاتي المباشر"),
                                badge: "AutoHealDoctor",
                                accent: RheniumPalette.thermalAmber
                            ) {
                                _ = selfEdit.runLiveChaosSelfHealDrill()
                                layout.mutate { $0.activeWorkspaceID = "ws.self_edit_replicas" }
                                layout.showCommandPalette = false
                            }

                            paletteActionRow(
                                icon: "externaldrive.fill.badge.checkmark",
                                title: layout.localized("Verify All 5 Local APFS Replicas vs GOLDEN_MASTER", "التحقق من النسخ الخمس مقابل النسخة الذهبية"),
                                badge: "APFS CoW",
                                accent: RheniumPalette.cryoCyan
                            ) {
                                vault.refreshVaultStatus()
                                layout.mutate { $0.activeWorkspaceID = "ws.self_edit_replicas" }
                                layout.showCommandPalette = false
                            }
                        }
                    }
                    .frame(maxHeight: 330)
                }
            }
            .frame(width: 640, height: 440)
        }
    }

    private var filteredWorkspaces: [SpatialWorkspaceDescriptor] {
        let all = registry.enabledWorkspaces
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return all }
        return all.filter {
            $0.title_en.lowercased().contains(q)
            || $0.title_ar.contains(q)
            || $0.id.lowercased().contains(q)
        }
    }

    private func paletteActionRow(icon: String, title: String, badge: String, accent: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                Image(systemName: icon)
                    .foregroundStyle(accent)
                    .frame(width: 22)
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(RheniumPalette.textPrimary)
                Spacer()
                Text(badge)
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(accent)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(RheniumPalette.titaniumElev2.opacity(0.65))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        }
        .buttonStyle(.plain)
    }
}
