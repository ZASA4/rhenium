import SwiftUI
import SharedCore
import RhenOpticalCompositor

/// Workspace 11 (LIVE EDIT STUDIO #2): In-App Manual + Automatic Source/Shader/Manifest Self-Editor,
/// Live `AutoHealDoctor` Chaos Drill & Quarantine Log, and Sovereign 5x APFS CoW Replica Vault Controller.
public struct SelfEditAnd5xReplicaForgeView: View {
    @ObservedObject private var registry = SpatialPluginRegistry.shared
    @ObservedObject private var selfEdit = LiveSelfEditEngine.shared
    @ObservedObject private var vault = ReplicaVaultController.shared
    @ObservedObject private var layout = StudioLayoutController.shared

    @State private var selectedEditablePath: String = "apps/RhenOpticalCompositor/Shaders/LiquidGlassPixelEffect.metal"
    @State private var editorBuffer: String = ""
    @State private var newWorkspaceTitleEN: String = "Quantum Telemetry Sandbox"
    @State private var newWorkspaceTitleAR: String = "صندوق القياس الكمي"
    @State private var lastOperationMessage: String = "Transactional Checkpoint Sandbox Ready."

    private let editableQuickTargets: [String] = [
        "apps/RhenOpticalCompositor/Shaders/LiquidGlassPixelEffect.metal",
        "apps/RhenOpticalCompositor/Shaders/DualKawaseBlur.metal",
        "apps/RhenOpticalCompositor/Shaders/ChipletStack3D.metal",
        "MODULE_MANIFEST.json",
        "rhen_core/include/rhen/rhen_c_api.h"
    ]

    public init() {}

    public var body: some View {
        HStack(spacing: 12) {
            // Left Column: Live Manual + Automatic Code/Shader/Manifest Self-Editor & Chaos Drill
            LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#76B900", elevationDepth: 1.1) {
                VStack(alignment: .leading, spacing: 9) {
                    HStack {
                        Label(
                            layout.localized("LIVE SOURCE / METAL SHADER / MANIFEST SELF-EDIT SANDBOX", "محرر التعديل الذاتي اليدوي والتلقائي المحمي"),
                            systemImage: "wrench.and.screwdriver.fill"
                        )
                        .font(.system(size: 11, weight: .black, design: .monospaced))
                        .foregroundStyle(RheniumPalette.emerald)
                        Spacer()
                        CryptographicSealBadge(
                            label: registry.isImmutableCorePath(selectedEditablePath) ? "RING-0 LOCKED" : "RING-1 HOT-EDITABLE",
                            style: registry.isImmutableCorePath(selectedEditablePath) ? .alertCrimson : .verifiedEmerald
                        )
                    }

                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(editableQuickTargets, id: \.self) { path in
                                let active = (selectedEditablePath == path)
                                Button {
                                    selectedEditablePath = path
                                    loadSelectedFile()
                                } label: {
                                    Text((path as NSString).lastPathComponent)
                                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 5)
                                        .background(active ? RheniumPalette.emerald : RheniumPalette.titaniumElev2)
                                        .foregroundStyle(active ? Color.black : RheniumPalette.textPrimary)
                                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }

                    TextEditor(text: $editorBuffer)
                        .font(.system(size: 11, design: .monospaced))
                        .scrollContentBackground(.hidden)
                        .foregroundStyle(RheniumPalette.textPrimary)
                        .padding(8)
                        .background(RheniumPalette.titaniumElev1)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                    HStack(spacing: 8) {
                        Button {
                            let ev = selfEdit.applyTransactionalEdit(
                                relativePath: selectedEditablePath,
                                proposedContent: editorBuffer,
                                mode: "MANUAL_EDIT"
                            )
                            lastOperationMessage = "[\(ev.status)] \(ev.diagnostics.first ?? "")"
                            loadSelectedFile()
                        } label: {
                            Text("COMMIT TRANSACTIONAL EDIT")
                                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.emerald)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)

                        Button {
                            let res = selfEdit.runLiveChaosSelfHealDrill()
                            lastOperationMessage = res.allPassed
                                ? "CHAOS SELF-HEAL DRILL PASS (4/4: Ring-0 Shield + Manifest Quarantine + v1.0 Auto-Repair + Metal Shader Rollback)!"
                                : "Chaos Drill reported warning."
                            loadSelectedFile()
                        } label: {
                            Text("RUN 4-STAGE AUTO-HEAL CHAOS DRILL")
                                .font(.system(size: 9.5, weight: .black, design: .monospaced))
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.thermalAmber)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    // Hot-Plug New Workspace Generator
                    HStack(spacing: 8) {
                        TextField("New Workspace Title (EN)", text: $newWorkspaceTitleEN)
                            .textFieldStyle(.plain)
                            .font(.system(size: 10.5, design: .monospaced))
                            .padding(6)
                            .background(RheniumPalette.titaniumElev1)
                            .foregroundStyle(RheniumPalette.textPrimary)
                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))

                        Button {
                            let added = registry.registerCustomWorkspace(titleEN: newWorkspaceTitleEN, titleAR: newWorkspaceTitleAR)
                            if let data = try? registry.serializedManifestData() {
                                _ = selfEdit.applyTransactionalEdit(
                                    relativePath: "MODULE_MANIFEST.json",
                                    proposedContent: String(decoding: data, as: UTF8.self),
                                    mode: "MANUAL_EDIT"
                                )
                            }
                            lastOperationMessage = "Hot-plugged workspace '\(added.title_en)' into Spatial Dock."
                        } label: {
                            Text("+ HOT-PLUG WORKSPACE")
                                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(RheniumPalette.cryoCyan)
                                .foregroundStyle(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }

                    Text(lastOperationMessage)
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(RheniumPalette.cryoCyan)
                        .lineLimit(2)
                }
            }

            // Right Column: 5x APFS Local Replica Vault + AutoHealDoctor Audit Log
            VStack(spacing: 12) {
                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#38BDF8", elevationDepth: 1.1) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(layout.localized("5X APFS CoW SOVEREIGN REPLICA VAULT", "خزنة النسخ الخمس المحلية المستقلة (APFS CoW)"))
                                .font(.system(size: 11, weight: .black, design: .monospaced))
                                .foregroundStyle(RheniumPalette.cryoCyan)
                            Spacer()
                            Button {
                                _ = vault.runVaultScriptCommand("sync")
                            } label: {
                                Text("CREATE / SYNC 5X")
                                    .font(.system(size: 9, weight: .black, design: .monospaced))
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 5)
                                    .background(RheniumPalette.emerald)
                                    .foregroundStyle(Color.black)
                                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                            }
                            .buttonStyle(.plain)

                            Button {
                                vault.refreshVaultStatus()
                            } label: {
                                Text("VERIFY SHA-256")
                                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 5)
                                    .background(RheniumPalette.titaniumElev2)
                                    .foregroundStyle(RheniumPalette.cryoCyan)
                                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                            }
                            .buttonStyle(.plain)
                        }

                        ForEach(vault.slots) { slot in
                            HStack(spacing: 8) {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 5) {
                                        Text(slot.folderName)
                                            .font(.system(size: 10, weight: .black, design: .monospaced))
                                            .foregroundStyle(slot.isImmutableGoldenMaster ? RheniumPalette.emerald : RheniumPalette.textPrimary)
                                        if slot.isReadOnlyLocked {
                                            CryptographicSealBadge(label: "RO LOCKED", symbol: "lock.fill", style: .verifiedEmerald)
                                        }
                                    }
                                    Text("\(slot.fileCount) files · SHA256 \(slot.manifestSHA256.prefix(16))… · Diff: \(slot.driftedFiles.count)")
                                        .font(.system(size: 8.5, design: .monospaced))
                                        .foregroundStyle(RheniumPalette.textSecondary)
                                }
                                Spacer()
                                Button("RESTORE") {
                                    _ = vault.restoreFileFromReplica(slotFolderName: slot.folderName, relativePath: selectedEditablePath)
                                    loadSelectedFile()
                                }
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 4)
                                .background(RheniumPalette.titaniumElev2)
                                .foregroundStyle(RheniumPalette.emerald)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .buttonStyle(.plain)

                                Button("FINDER") {
                                    vault.revealSlotInFinder(slot.folderName)
                                }
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 4)
                                .background(RheniumPalette.titaniumElev2)
                                .foregroundStyle(RheniumPalette.cryoCyan)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .buttonStyle(.plain)
                            }
                            .padding(7)
                            .background(RheniumPalette.titaniumElev1.opacity(0.84))
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                    }
                }

                LiquidGlassSlab(outerRadius: 20, padding: 14, accentHex: "#F59E0B", elevationDepth: 1.0) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(layout.localized("AUTOHEALDOCTOR TRANSACTION & QUARANTINE LOG", "سجل معاملات الطبيب الذاتي والحجر الآمن"))
                            .font(.system(size: 10.5, weight: .black, design: .monospaced))
                            .foregroundStyle(RheniumPalette.thermalAmber)

                        ScrollView {
                            VStack(alignment: .leading, spacing: 5) {
                                if selfEdit.auditLog.isEmpty {
                                    Text("No transactions recorded yet — click 'RUN 4-STAGE AUTO-HEAL CHAOS DRILL' to verify live quarantine & rollback.")
                                        .font(.system(size: 9.5))
                                        .foregroundStyle(RheniumPalette.textSecondary)
                                } else {
                                    ForEach(selfEdit.auditLog.prefix(8)) { ev in
                                        VStack(alignment: .leading, spacing: 2) {
                                            HStack {
                                                Text(ev.targetPath)
                                                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                                                    .foregroundStyle(RheniumPalette.textPrimary)
                                                    .lineLimit(1)
                                                Spacer()
                                                Text(ev.status)
                                                    .font(.system(size: 8.5, weight: .black, design: .monospaced))
                                                    .foregroundStyle(ev.status == "COMMITTED" || ev.status == "AUTO_REPAIRED" ? RheniumPalette.emerald : RheniumPalette.thermalAmber)
                                            }
                                            Text(ev.diagnostics.last ?? "")
                                                .font(.system(size: 8.5, design: .monospaced))
                                                .foregroundStyle(RheniumPalette.textSecondary)
                                                .lineLimit(2)
                                        }
                                        .padding(6)
                                        .background(RheniumPalette.titaniumElev1.opacity(0.8))
                                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                    }
                                }
                            }
                        }
                    }
                }
                .frame(height: 185)
            }
            .frame(width: 525)
        }
        .onAppear {
            loadSelectedFile()
            vault.refreshVaultStatus()
        }
    }

    private func loadSelectedFile() {
        editorBuffer = (try? selfEdit.readEditableFile(relativePath: selectedEditablePath)) ?? ""
    }
}
