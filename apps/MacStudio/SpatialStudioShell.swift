import SwiftUI
import SharedCore
import RhenOpticalCompositor
import RheniumWidgets

/// Frameless OLED Obsidian Spatial Shell routing all 12 built-in workspaces + hot-plugged custom modules,
/// Split-Workspace dual panes, Floating Desktop Liquid-Glass Widgets (`NSPanel`), PiP Telemetry Loupe, and `EN <-> AR` mirroring.
public struct SpatialStudioShell: View {
    @ObservedObject private var layout = StudioLayoutController.shared
    @ObservedObject private var registry = SpatialPluginRegistry.shared
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared

    public init() {}

    public var body: some View {
        ZStack {
            RheniumPalette.obsidianVoid.ignoresSafeArea()

            FramelessObsidianWindowConfigurator {
                layout.showCommandPalette.toggle()
            }
            .frame(width: 0, height: 0)

            VStack(spacing: 10) {
                DynamicOpticalCapsule(
                    onToggleDesktopWidgets: toggleDesktopFloatingWidgets,
                    onToggleSplitPane: toggleSecondarySplitWorkspace
                )

                // Main Spatial Canvas (Single Workspace or Side-by-Side Dockable Split View)
                HStack(spacing: 12) {
                    workspaceSurface(for: layout.state.activeWorkspaceID)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if let splitID = layout.state.secondarySplitWorkspaceID {
                        workspaceSurface(for: splitID)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                MorphingSpatialDock()
            }
            .padding(.horizontal, 12)
            .padding(.top, 8)
            .padding(.bottom, 10)

            // Picture-in-Picture Floating Telemetry Loupe
            if layout.state.showFloatingTelemetryLoupe {
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        FloatingTelemetryLoupe()
                            .padding(.trailing, 24)
                            .padding(.bottom, 76)
                    }
                }
            }

            // Cmd+K Spatial Command Palette Overlay
            if layout.showCommandPalette {
                SpatialCommandPalette(onToggleDesktopWidgets: toggleDesktopFloatingWidgets)
            }
        }
        .environment(\.layoutDirection, layout.state.languageMode.isArabic ? .rightToLeft : .leftToRight)
        .preferredColorScheme(.dark)
        .onAppear {
            _ = MetalContextSingleton.shared
            telemetry.startLiveSampling(interval: 0.25)
        }
    }

    @ViewBuilder
    public func workspaceSurface(for workspaceID: String) -> some View {
        switch workspaceID {
        case "ws.project_factory":
            ProjectFactoryAndDebateView()
        case "ws.silicon_3d_hud":
            Silicon3DStackHUDView()
        case "ws.model_forge":
            ModelForgeAndCartridgesView()
        case "ws.agent_autopsy":
            AgentAutopsyView()
        case "ws.diff_lab":
            ModelDiffLabView()
        case "ws.prompt_compiler":
            PromptCompilerView()
        case "ws.data_shadow":
            DataShadowView()
        case "ws.repo_xray":
            RepoXRayView()
        case "ws.governance_6teams":
            GovernanceAnd6TeamsView()
        case "ws.live_ui_editor":
            LiveUIAndWidgetEditorView(onToggleDesktopWidgets: toggleDesktopFloatingWidgets)
        case "ws.self_edit_replicas":
            SelfEditAnd5xReplicaForgeView()
        case "ws.zero_ai_verifier":
            ZeroAIVerifierView()
        default:
            customWorkspaceSurface(for: workspaceID)
        }
    }

    private func customWorkspaceSurface(for id: String) -> some View {
        let desc = registry.manifest.hot_editable_workspaces.first { $0.id == id }
        return LiquidGlassSlab(outerRadius: 20, padding: 18, accentHex: desc?.accent_hex ?? "#38BDF8", elevationDepth: 1.2) {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Label(desc?.title(for: layout.state.languageMode) ?? id, systemImage: desc?.symbol ?? "sparkles.rectangle.stack.fill")
                        .font(.system(size: 14, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                    Spacer()
                    CryptographicSealBadge(label: "HOT-PLUGGED RUNTIME MODULE", style: .verifiedEmerald)
                    Button("SAFE QUARANTINE REMOVE") {
                        _ = try? registry.quarantineRemoveWorkspace(id: id)
                        layout.mutate { $0.activeWorkspaceID = "ws.self_edit_replicas" }
                    }
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(RheniumPalette.alertCrimson.opacity(0.22))
                    .foregroundStyle(RheniumPalette.alertCrimson)
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .buttonStyle(.plain)
                }
                Text(desc?.custom_notes ?? "Custom workspace dynamically registered through SpatialPluginRegistry.")
                    .font(.system(size: 12))
                    .foregroundStyle(RheniumPalette.textSecondary)
                MetalOscilloscopeView(
                    seriesA: telemetry.memoryPressureHistory,
                    seriesB: telemetry.tsvPulseHistory,
                    mode: .dualPhosphorWaveforms
                )
                .frame(height: 180)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                Spacer()
            }
        }
    }

    private func toggleDesktopFloatingWidgets() {
        DesktopFloatingWidgetController.shared.toggleFloatingPanel {
            RheniumDesktopFloatingWidgetRackView()
        }
    }

    private func toggleSecondarySplitWorkspace() {
        layout.mutate { s in
            if s.secondarySplitWorkspaceID != nil {
                s.secondarySplitWorkspaceID = nil
            } else {
                s.secondarySplitWorkspaceID = (s.activeWorkspaceID == "ws.silicon_3d_hud") ? "ws.repo_xray" : "ws.silicon_3d_hud"
            }
        }
        RK4MotionEngine.triggerAlignmentDetentHaptic()
    }
}
