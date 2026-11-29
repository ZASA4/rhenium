import XCTest
import Metal
@testable import RhenCABI
@testable import SharedCore
@testable import RhenOpticalCompositor
@testable import RheniumWidgets
@testable import RheniumEdgePro
@testable import RheniumPocket

@MainActor
final class Block1SpatialStudioTests: XCTestCase {

    func testPermanentIdentityAndCABI16KBContract() {
        let banner = String(cString: rhen_abi_identity_banner())
        XCTAssertEqual(banner, "RHENIUM v1.0")
        XCTAssertEqual(rhen_abi_version_code(), 10000)
        XCTAssertTrue(rhen_is_page_aligned_16k(0))
        XCTAssertTrue(rhen_is_page_aligned_16k(16384))
        XCTAssertTrue(rhen_is_page_aligned_16k(65536))
        XCTAssertFalse(rhen_is_page_aligned_16k(4096))
        XCTAssertEqual(Int(RHEN_CHIPLETS_COUNT), 7)
    }

    func testAllSixMetal3ShadersCompileOnHardwareAndArePixelBoundToLiveViews() throws {
        let ctx = MetalContextSingleton.shared
        ctx.compileAllSixShaders()

        XCTAssertNotNil(ctx.device, "Real Apple Silicon MTLDevice must be present")
        XCTAssertEqual(ctx.shaderRecords.count, 6, "All 6 .metal shaders must be registered")
        for rec in ctx.shaderRecords {
            XCTAssertTrue(rec.compiledCleanly, "Shader \(rec.fileName) failed hardware compilation: \(rec.compilerMessage)")
            XCTAssertFalse(rec.verifiedEntryPoints.isEmpty)
            XCTAssertFalse(rec.boundConsumers.isEmpty)
        }
        XCTAssertTrue(ctx.allSixShadersCompiledAndBound)

        // Verify live Kawase GPU compute pass dispatches cleanly into backdrop texture
        ctx.updateKawaseBackdropIfNeeded(force: true)
        XCTAssertNotNil(ctx.kawaseBlurredBackdropTexture)

        // Verify source-level wiring: every pipeline property on MetalContextSingleton is consumed by a live RhenOpticalCompositor view
        let root = RheniumWorkspaceLocator.resolveRootURL()
        let compositorDir = root.appendingPathComponent("apps/RhenOpticalCompositor")
        let bindingsToVerify: [(shader: String, viewFile: String, pipelineToken: String)] = [
            ("LiquidGlassPixelEffect.metal", "Primitives/LiquidGlassSlab.swift", "liquidGlassPipeline"),
            ("DualKawaseBlur.metal", "Primitives/LiquidGlassSlab.swift", "updateKawaseBackdropIfNeeded"),
            ("LiquidSquircleSDF.metal", "Primitives/DynamicOpticalCapsule.swift", "liquidSquirclePipeline"),
            ("ChipletStack3D.metal", "Pipeline/MetalChipletStack3DView.swift", "chipletStack3DPipeline"),
            ("ComputeGraph120Hz.metal", "Pipeline/MetalComputeGraphView.swift", "verletGraphComputePipeline"),
            ("TelemetryScope120Hz.metal", "Pipeline/MetalOscilloscopeView.swift", "telemetryScopePipeline")
        ]
        for item in bindingsToVerify {
            let fileURL = compositorDir.appendingPathComponent(item.viewFile)
            let content = try String(contentsOf: fileURL, encoding: .utf8)
            XCTAssertTrue(
                content.contains(item.pipelineToken),
                "Shader \(item.shader) must be pixel-bound via \(item.pipelineToken) in \(item.viewFile)"
            )
        }
    }

    func testConcentricSquircleMathAndRK4PhysicsConvergence() {
        let outer: CGFloat = 24.0
        let pad: CGFloat = 10.0
        let inner = ConcentricGeometry.innerRadius(outerRadius: outer, padding: pad)
        XCTAssertEqual(inner, 14.0, accuracy: 0.001)
        XCTAssertEqual(ConcentricGeometry.outerRadius(innerRadius: inner, padding: pad), outer, accuracy: 0.001)

        var spring = RK4SpringState(initial: 0.0)
        spring.target = 1.0
        for _ in 0..<240 {
            spring.step(dt: 1.0 / 120.0, stiffness: 290.0, damping: 26.0)
        }
        XCTAssertEqual(spring.position, 1.0, accuracy: 0.002)
        XCTAssertEqual(spring.velocity, 0.0, accuracy: 0.01)

        let peakMag = RK4MotionEngine.magneticDockMagnification(itemCenterX: 200, hoverX: 200)
        let farMag = RK4MotionEngine.magneticDockMagnification(itemCenterX: 200, hoverX: 500)
        XCTAssertGreaterThan(peakMag, 1.2)
        XCTAssertLessThan(farMag, 1.01)
    }

    func testLiveAppleM3ProSiliconTelemetry() {
        let snap = SiliconTelemetryEngine.shared.sampleOnce()
        print("LIVE SILICON TELEMETRY: device=\(snap.deviceName), RAM=\(String(format: "%.2f", snap.physicalMemoryGB))GB, used=\(String(format: "%.2f", snap.usedMemoryGB))GB, wired=\(String(format: "%.2f", snap.wiredMemoryGB))GB, NVMeFree=\(String(format: "%.1f", snap.nvmeFreeGiB))GiB")

        XCTAssertTrue(snap.deviceName.contains("Apple"), "Expected Apple Silicon GPU, got \(snap.deviceName)")
        XCTAssertGreaterThanOrEqual(snap.physicalMemoryGB, 16.0, "Expected ~18GB physical Unified Memory")
        XCTAssertGreaterThan(snap.activeMemoryBytes + snap.wiredMemoryBytes, 0)
        XCTAssertGreaterThan(snap.nvmeTotalGiB, 100.0)
        XCTAssertGreaterThan(snap.nvmeFreeGiB, 1.0)
        XCTAssertTrue(snap.supportsMetal3)
    }

    func testLiveWorkspaceXRayScannerOnRealRheniumRepo() async {
        let report = await LiveWorkspaceXRayScanner.shared.scanWorkspace()
        print("LIVE REPO X-RAY: files=\(report.totalFiles), LOC=\(report.totalLinesOfCode), edges=\(report.edges.count), treeSHA256=\(report.aggregateTreeSHA256)")

        XCTAssertGreaterThanOrEqual(report.totalFiles, 40, "Expected full Block 1 canonical file set")
        XCTAssertGreaterThan(report.totalLinesOfCode, 2500)
        XCTAssertGreaterThan(report.edges.count, 20)
        XCTAssertEqual(report.aggregateTreeSHA256.count, 64)

        let driftOrHollow = report.findings.filter { $0.category == "DOC_CODE_DRIFT" || $0.category == "HOLLOW_TEST" || $0.category == "CYCLE" }
        XCTAssertTrue(driftOrHollow.isEmpty, "Expected zero manifest drifts, cycles, or hollow tests, found: \(driftOrHollow)")
    }

    func testRealChaosSelfHealDrillQuarantineAndRollback() throws {
        let engine = LiveSelfEditEngine.shared
        let root = engine.workspaceRoot
        let manifestURL = root.appendingPathComponent("MODULE_MANIFEST.json")
        let shaderURL = root.appendingPathComponent("apps/RhenOpticalCompositor/Shaders/LiquidGlassPixelEffect.metal")

        let origManifestHash = SpatialPluginRegistry.sha256Hex(of: try Data(contentsOf: manifestURL))
        let origShaderHash = SpatialPluginRegistry.sha256Hex(of: try Data(contentsOf: shaderURL))

        let drill = engine.runLiveChaosSelfHealDrill()
        XCTAssertTrue(drill.ring0WriteBlocked, "Ring-0 immutable C-ABI header write must be blocked")
        XCTAssertTrue(drill.corruptedManifestQuarantinedAndRestored, "Broken JSON manifest must be quarantined and rolled back")
        XCTAssertTrue(drill.driftedManifestAutoRepaired, "Drifted v2.0 identity must be auto-repaired back to RHENIUM v1.0")
        XCTAssertTrue(drill.brokenMetalShaderQuarantinedAndRestored, "Syntax-broken Metal shader must fail live M3 Pro compilation, quarantine, and hot-restore")
        XCTAssertTrue(drill.allPassed)

        let postManifestHash = SpatialPluginRegistry.sha256Hex(of: try Data(contentsOf: manifestURL))
        let postShaderHash = SpatialPluginRegistry.sha256Hex(of: try Data(contentsOf: shaderURL))
        XCTAssertEqual(origManifestHash, postManifestHash)
        XCTAssertEqual(origShaderHash, postShaderHash)
    }

    func testPluginRegistryLayoutSchemaEcosystemAndZeroAIProofs() throws {
        let registry = SpatialPluginRegistry.shared
        XCTAssertEqual(registry.manifest.hot_editable_workspaces.count, 12)
        XCTAssertEqual(registry.manifest.lineage_trust_bridges.count, 6)

        // Hot add, reorder, and quarantine-remove custom workspace without affecting the 12 core workspaces
        let custom = registry.registerCustomWorkspace(titleEN: "Temp Diagnostic", titleAR: "تشخيص مؤقت")
        XCTAssertEqual(registry.manifest.hot_editable_workspaces.count, 13)
        registry.moveWorkspace(id: custom.id, delta: -1)
        let archivedURL = try registry.quarantineRemoveWorkspace(id: custom.id)
        XCTAssertNotNil(archivedURL)
        XCTAssertEqual(registry.manifest.hot_editable_workspaces.count, 12)

        // Layout schema mutation, save, undo, EN <-> AR mirroring, and factory reset
        let layout = StudioLayoutController.shared
        layout.resetToFactoryDefaults()
        XCTAssertEqual(layout.state.opticalUniforms.ior, 1.48, accuracy: 0.001)
        layout.mutate { $0.opticalUniforms.ior = 1.62 }
        XCTAssertEqual(layout.state.opticalUniforms.ior, 1.62, accuracy: 0.001)
        _ = try layout.saveProfile()
        layout.toggleLanguage()
        XCTAssertTrue(layout.state.languageMode.isArabic)
        layout.undoLastChange()
        XCTAssertFalse(layout.state.languageMode.isArabic)
        layout.resetToFactoryDefaults()

        // Ecosystem completeness & PromptCompiler defect detection & Cartridge unlearning & Zero-AI Proofs
        XCTAssertEqual(EngineeringEcosystemCatalog.sixteenSectors.count, 16)
        XCTAssertEqual(EngineeringEcosystemCatalog.elevenLifecycleStages.count, 11)
        XCTAssertEqual(EngineeringEcosystemCatalog.tenMandatoryArtifacts.count, 10)
        XCTAssertEqual(EngineeringEcosystemCatalog.eightComplianceFrameworks.count, 8)
        XCTAssertEqual(EngineeringEcosystemCatalog.sixSecurityTeams.count, 6)
        XCTAssertEqual(EngineeringEcosystemCatalog.rhenium1ModelFamily.count, 5)

        let faultyPrompt = """
        ALLOW manifest write when maybe needed.
        FORBID manifest write always.
        ALLOW network upload if user intends backup.
        """
        let compiled = KernelSandboxTraces.compilePolicyPrompt(faultyPrompt)
        let kinds = Set(compiled.defects.map(\.defectKind))
        XCTAssertTrue(kinds.contains("CONTRADICTION"))
        XCTAssertTrue(kinds.contains("AMBIGUITY"))
        XCTAssertTrue(kinds.contains("UNPROVABLE"))
        XCTAssertTrue(kinds.contains("TOOL_CLASH"))

        let bridge = RheniumEngineBridge.shared
        bridge.refreshProofsAndDataShadow()
        XCTAssertGreaterThanOrEqual(bridge.verifiedProofs.count, 6)
        XCTAssertTrue(bridge.verifiedProofs.allSatisfy { $0.cryptographicIntegrityValid && $0.mathematicalCorrectnessValid && $0.verifierTCBLOC < 1500 })

        let targetCartID = bridge.cartridges[4].id
        bridge.mathematicallyUnlearnCartridge(id: targetCartID)
        let unlearned = bridge.cartridges.first { $0.id == targetCartID }!
        XCTAssertTrue(unlearned.isMathematicallyUnlearned)
        XCTAssertEqual(unlearned.sizeMB, 0.0)
        XCTAssertNotNil(unlearned.zeroHashReceipt)

        // Standalone Edge-Pro & Pocket resource envelopes
        XCTAssertEqual(PlatformResourceGuards.allTargets.count, 3)
        let pocketView = PocketSpatialShellView()
        XCTAssertEqual(pocketView.governedTargetHz, 120)
    }
}
