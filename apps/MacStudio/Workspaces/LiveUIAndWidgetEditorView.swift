import SwiftUI
import SharedCore
import RhenOpticalCompositor
import RheniumWidgets
import RheniumEdgePro
import RheniumPocket

/// Workspace 10 (LIVE EDIT STUDIO #1): Real-time Metal 3 Optical Uniforms Tuner, Dock Workspace Customizer,
/// 1-Click Floating Desktop Widgets Launcher, Live WidgetKit Small/Medium/Large Previews, and Standalone Edge Target Previews.
public struct LiveUIAndWidgetEditorView: View {
    @ObservedObject private var layout = StudioLayoutController.shared
    @ObservedObject private var registry = SpatialPluginRegistry.shared
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var floatingDesktop = DesktopFloatingWidgetController.shared

    public var onToggleDesktopWidgets: () -> Void
    @State private var previewWidgetID: String = "widget.silicon_memory"
    @State private var previewSize: RheniumWidgetPreviewSize = .medium
    @State private var showEdgeTargetsSheet: Bool = false
    @State private var statusBanner: String = "All 6 Metal 3 shaders pixel-bound & live."

    public init(onToggleDesktopWidgets: @escaping () -> Void) {
        self.onToggleDesktopWidgets = onToggleDesktopWidgets
    }

    public var body: some View {
        HStack(spacing: 12) {
            // Left Column: Real-Time Metal 3 Optical Uniforms & RK4 Physics Calibration
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.2) {
                VStack(alignment: .leading, spacing: 9) {
                    HStack {
                        Label(
                            layout.localized("LIVE METAL 3 OPTICAL & RK4 PHYSICS CALIBRATOR", "معاير البصريات الزجاجية وفيزياء الزنبرك المباشر"),
                            systemImage: "slider.horizontal.below.square.and.square.filled"
                        )
                        .font(.system(size: 11, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                        Spacer()
                        CryptographicSealBadge(label: "6/6 SHADERS LIVE", style: .verifiedEmerald)
                    }

                    uniformSlider("Snell Refraction IOR", value: Binding(
                        get: { layout.state.opticalUniforms.ior },
                        set: { v in layout.mutate { $0.opticalUniforms.ior = v } }
                    ), range: 1.08...2.20, format: "%.2f")

                    uniformSlider("Schlick-Fresnel Rim Power", value: Binding(
                        get: { layout.state.opticalUniforms.fresnelPower },
                        set: { v in layout.mutate { $0.opticalUniforms.fresnelPower = v } }
                    ), range: 1.2...6.8, format: "%.2f")

                    uniformSlider("RGB Bevel Chromatic Dispersion", value: Binding(
                        get: { layout.state.opticalUniforms.chromaticDispersion },
                        set: { v in layout.mutate { $0.opticalUniforms.chromaticDispersion = v } }
                    ), range: 0.0...0.045, format: "%.3f")

                    uniformSlider("Dual-Kawase Z-Elevation Blur", value: Binding(
                        get: { layout.state.opticalUniforms.kawaseBlurDepth },
                        set: { v in layout.mutate { $0.opticalUniforms.kawaseBlurDepth = v } }
                    ), range: 0.2...2.6, format: "%.2f")

                    uniformSlider("3D Chiplet TSV Glow Intensity", value: Binding(
                        get: { layout.state.opticalUniforms.tsvGlowIntensity },
                        set: { v in layout.mutate { $0.opticalUniforms.tsvGlowIntensity = v } }
                    ), range: 0.2...1.8, format: "%.2f")

                    uniformSlider("Anisotropic Optical Grain", value: Binding(
                        get: { layout.state.opticalUniforms.opticalGrain },
                        set: { v in layout.mutate { $0.opticalUniforms.opticalGrain = v } }
                    ), range: 0.0...0.09, format: "%.3f")

                    uniformSlider("RK4 Spring Stiffness (k)", value: Binding(
                        get: { layout.state.opticalUniforms.rk4Stiffness },
                        set: { v in layout.mutate { $0.opticalUniforms.rk4Stiffness = v } }
                    ), range: 120...520, format: "%.0f")

                    uniformSlider("RK4 Spring Damping (c)", value: Binding(
                        get: { layout.state.opticalUniforms.rk4Damping },
                        set: { v in layout.mutate { $0.opticalUniforms.rk4Damping = v } }
                    ), range: 12...60, format: "%.0f")

                    HStack(spacing: 8) {
                        Button {
                            if let url = try? layout.saveProfile() {
                                statusBanner = "Saved profile -> \(url.lastPathComponent)"
                            }
                        } label: {
                            Text("SAVE JSON PROFILE")
                                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)

                        Button {
                            layout.undoLastChange()
                            statusBanner = "Undid last optical/layout mutation."
                        } label: {
                            Text("UNDO (\(layout.undoStack.count))")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.titaniumElev2)
                                .foregroundStyle(RheniumPalette.textPrimary)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)

                        Button {
                            layout.resetToFactoryDefaults()
                            statusBanner = "Restored factory IOR=1.48 optical defaults."
                        } label: {
                            Text("FACTORY RESET")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.thermalAmber.opacity(0.22))
                                .foregroundStyle(RheniumPalette.thermalAmber)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    Text(statusBanner)
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                    Spacer()
                }
            }
            .frame(width: 455)

            // Center/Right Column: Dock Workspace Reorder + Floating Desktop & WidgetKit Studio
            VStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text(layout.localized("DESKTOP FLOATING LIQUID WIDGETS & WIDGETKIT PREVIEW", "ودجت سطح المكتب العائمة ومعاينة الأحجام"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.emerald)
                            Spacer()

                            Button(action: onToggleDesktopWidgets) {
                                HStack(spacing: 5) {
                                    Image(systemName: "pip.enter")
                                    Text(floatingDesktop.isFloatingVisible ? "HIDE DESKTOP WIDGETS" : "LAUNCH FLOATING DESKTOP WIDGETS")
                                }
                                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                            }
                            .buttonStyle(.plain)

                            Button {
                                showEdgeTargetsSheet.toggle()
                            } label: {
                                Text("EDGE-PRO & POCKET")
                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 6)
                                    .background(RheniumPalette.titaniumElev2)
                                    .foregroundStyle(RheniumPalette.cryoCyan)
                                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }

                        HStack(spacing: 8) {
                            ForEach(registry.manifest.hot_editable_widgets) { w in
                                Button {
                                    previewWidgetID = w.id
                                } label: {
                                    Text(w.title(for: layout.state.languageMode))
                                        .font(.system(size: 10, weight: .bold))
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 5)
                                        .background(previewWidgetID == w.id ? RheniumPalette.cryoCyan : RheniumPalette.titaniumElev2)
                                        .foregroundStyle(previewWidgetID == w.id ? Color.black : RheniumPalette.textPrimary)
                                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                }
                                .buttonStyle(.plain)
                            }
                            Spacer()
                            ForEach(RheniumWidgetPreviewSize.allCases, id: \.rawValue) { sz in
                                Button {
                                    previewSize = sz
                                } label: {
                                    Text(sz.rawValue.uppercased())
                                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background(previewSize == sz ? RheniumPalette.emerald : RheniumPalette.titaniumElev2)
                                        .foregroundStyle(previewSize == sz ? Color.black : RheniumPalette.textSecondary)
                                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                }
                                .buttonStyle(.plain)
                            }
                        }

                        HStack {
                            Spacer()
                            Group {
                                switch previewWidgetID {
                                case "widget.silicon_memory":
                                    SiliconMemoryLensCardView(snapshot: telemetry.latest, previewSize: previewSize)
                                case "widget.data_shadow_shield":
                                    DataShadowShieldCardView(previewSize: previewSize)
                                case "widget.trust_doctor_pulse":
                                    TrustAndDoctorPulseCardView(previewSize: previewSize)
                                default:
                                    QuickCartridgeSwitchCardView(previewSize: previewSize)
                                }
                            }
                            .frame(width: previewSize.frameSize.width, height: min(215, previewSize.frameSize.height))
                            Spacer()
                        }
                    }
                }

                // Live Dock Workspace Pin / Reorder / Split Assignment
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.0) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(layout.localized("HOT-PLUGGABLE DOCK & SPLIT WORKSPACE TOPOLOGY", "إعادة ترتيب وتخصيص مساحات العمل في الشريط المغناطيسي"))
                            .font(.system(size: 10.5, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.cryoCyan)

                        ScrollView {
                            VStack(spacing: 5) {
                                ForEach(registry.allWorkspacesSorted) { ws in
                                    HStack(spacing: 8) {
                                        Image(systemName: ws.symbol)
                                            .foregroundStyle(RheniumPalette.color(fromHex: ws.accent_hex))
                                            .frame(width: 18)
                                        Text("\(ws.order). \(ws.title(for: layout.state.languageMode))")
                                            .font(.system(size: 10.5, weight: .semibold))
                                            .foregroundStyle(RheniumPalette.textPrimary)
                                        Spacer()
                                        Button("↑") { registry.moveWorkspace(id: ws.id, delta: -1) }
                                            .buttonStyle(.plain)
                                            .foregroundStyle(RheniumPalette.cryoCyan)
                                        Button("↓") { registry.moveWorkspace(id: ws.id, delta: 1) }
                                            .buttonStyle(.plain)
                                            .foregroundStyle(RheniumPalette.cryoCyan)
                                        Button(ws.pinned_in_dock ? "DOCKED" : "UNPINNED") {
                                            registry.toggleDockPinned(id: ws.id)
                                        }
                                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 3)
                                        .background(ws.pinned_in_dock ? RheniumPalette.emerald.opacity(0.22) : RheniumPalette.titaniumElev2)
                                        .foregroundStyle(ws.pinned_in_dock ? RheniumPalette.emerald : RheniumPalette.textMuted)
                                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                        .buttonStyle(.plain)

                                        Button("SPLIT RIGHT") {
                                            layout.mutate { $0.secondarySplitWorkspaceID = ws.id }
                                        }
                                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 3)
                                        .background(RheniumPalette.cryoCyan.opacity(0.20))
                                        .foregroundStyle(RheniumPalette.cryoCyan)
                                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                        .buttonStyle(.plain)
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 5)
                                    .background(RheniumPalette.titaniumElev1.opacity(0.80))
                                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                }
                            }
                        }
                    }
                }
            }
        }
        .sheet(isPresented: $showEdgeTargetsSheet) {
            HStack(spacing: 12) {
                EdgeProSpatialShellView()
                PocketSpatialShellView()
                    .frame(width: 380)
            }
            .frame(width: 1120, height: 660)
        }
    }

    private func uniformSlider(_ label: String, value: Binding<Double>, range: ClosedRange<Double>, format: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(RheniumPalette.textPrimary)
                Spacer()
                Text(String(format: format, value.wrappedValue))
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(RheniumPalette.cryoCyan)
                    .monospacedDigit()
            }
            Slider(value: value, in: range)
                .tint(RheniumPalette.cryoCyan)
        }
    }
}
