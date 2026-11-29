import SwiftUI
import WidgetKit
import SharedCore
import RhenOpticalCompositor

#if RHENIUM_WIDGET_EXTENSION_MAIN
@main
#endif
public struct RheniumWidgetBundle: WidgetBundle {
    public init() {}

    public var body: some Widget {
        SiliconMemoryLensWidget()
        DataShadowShieldWidget()
        TrustAndDoctorPulseWidget()
        QuickCartridgeSwitchWidget()
    }
}

/// Interactive Liquid-Glass Widget Rack rendered both inside `DesktopFloatingWidgetController` (`NSPanel` on the macOS desktop)
/// and inside `LiveUIAndWidgetEditorView` for Small/Medium/Large live inspection.
public struct RheniumDesktopFloatingWidgetRackView: View {
    @ObservedObject private var telemetry = SiliconTelemetryEngine.shared
    @ObservedObject private var layout = StudioLayoutController.shared
    @State private var selectedWidgetID: String = "widget.silicon_memory"

    public init() {}

    public var body: some View {
        LiquidGlassSlab(outerRadius: 24, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.6) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Circle().fill(RheniumPalette.emerald).frame(width: 7, height: 7)
                    Text("RHENIUM v1.0 · DESKTOP LIQUID WIDGETS")
                        .font(.system(size: 10.5, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.textPrimary)
                    Spacer()
                    Button {
                        DesktopFloatingWidgetController.shared.hideFloatingPanel()
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundStyle(RheniumPalette.textSecondary)
                    }
                    .buttonStyle(.plain)
                }

                HStack(spacing: 6) {
                    widgetTab("widget.silicon_memory", "UM Lens")
                    widgetTab("widget.data_shadow_shield", "Shadow")
                    widgetTab("widget.trust_doctor_pulse", "Doctor")
                    widgetTab("widget.quick_cartridge_switch", "Carts")
                }

                Group {
                    switch selectedWidgetID {
                    case "widget.silicon_memory":
                        SiliconMemoryLensCardView(snapshot: telemetry.latest, previewSize: .medium)
                            .frame(height: 162)
                    case "widget.data_shadow_shield":
                        DataShadowShieldCardView(previewSize: .medium)
                            .frame(height: 162)
                    case "widget.trust_doctor_pulse":
                        TrustAndDoctorPulseCardView(previewSize: .medium)
                            .frame(height: 162)
                    default:
                        QuickCartridgeSwitchCardView(previewSize: .medium)
                            .frame(height: 162)
                    }
                }

                TrustAndDoctorPulseCardView(previewSize: .medium)
                    .frame(height: 132)

                Text(layout.localized("Drag anywhere on glass to reposition on your macOS desktop.", "اسحب من أي مكان على الزجاج لتحريك الودجت على سطح المكتب."))
                    .font(.system(size: 9.5))
                    .foregroundStyle(RheniumPalette.textMuted)
            }
        }
        .frame(width: 396, height: 452)
    }

    private func widgetTab(_ id: String, _ label: String) -> some View {
        let active = (selectedWidgetID == id)
        return Button {
            selectedWidgetID = id
        } label: {
            Text(label)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 5)
                .background(active ? RheniumPalette.cryoCyan : RheniumPalette.titaniumElev2)
                .foregroundStyle(active ? Color.black : RheniumPalette.textSecondary)
                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
        .buttonStyle(.plain)
    }
}
