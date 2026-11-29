import Foundation
import CryptoKit
import RhenCABI

public struct EngineeringSectorItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let index: Int
    public let nameEN: String
    public let nameAR: String
    public let defaultCartridgeID: String
    public let formalInvariants: [String]
    public let symbol: String
}

public struct AutonomousStageItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let stageNumber: Int
    public let nameEN: String
    public let nameAR: String
    public let gateOwner: String
    public let deliverableCode: String
    public var status: String          // "VERIFIED", "ACTIVE", "GATED"
}

public struct MandatoryArtifactItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let code: String
    public let titleEN: String
    public let titleAR: String
    public var completionPercent: Int
    public var verificationSeal: String
    public var generatedSummary: String
}

public struct ComplianceFrameworkItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let standardCode: String
    public let titleEN: String
    public let titleAR: String
    public let controlsVerified: Int
    public let totalControls: Int
    public let lineageAnchor: String
    public let status: String
}

public struct SecurityExerciseTeamItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let teamNameEN: String
    public let teamNameAR: String
    public let accentHex: String
    public let mandate: String
    public let activeDrill: String
    public let passRate: Double
}

public struct RheniumModelMember: Identifiable, Equatable, Sendable {
    public let id: String
    public let variantName: String
    public let baseArchitecture: String
    public let activeParams: String
    public let bitPlaneFootprintGB: Double
    public let targetDevices: String
    public let roleSummary: String
}

public struct RheniumCartridgeItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let title: String
    public let sector: String
    public var sizeMB: Double
    public var weightsSHA256: String
    public var isMounted: Bool
    public var isMathematicallyUnlearned: Bool
    public var zeroHashReceipt: String?
}

public struct CrystallizedSkillItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let wasmSHA256: String
    public let expertsActivated: Int    // Strictly 0 (Zero-Expert Bypass)
    public let deterministicLatencyUs: Double
    public let contractSignature: String
}

public enum EngineeringEcosystemCatalog {

    public static let sixteenSectors: [EngineeringSectorItem] = [
        .init(id: "sec.01", index: 1, nameEN: "Systems & OS Kernels", nameAR: "أنظمة التشغيل والنوى", defaultCartridgeID: "cart.sys_kernel", formalInvariants: ["16KB Page Alignment", "Lock-Free Ring Safety", "Zero Use-After-Free"], symbol: "cpu"),
        .init(id: "sec.02", index: 2, nameEN: "GPU Shaders & Spatial Graphics", nameAR: "مظللات الرسوميات والحوسبة المكانية", defaultCartridgeID: "cart.metal_optics", formalInvariants: ["Fixed-Tree FP Determinism", "Bounded Threadgroup Memory", "120Hz Frame Budget"], symbol: "cube.transparent"),
        .init(id: "sec.03", index: 3, nameEN: "On-Device AI & Bit-Plane Compilers", nameAR: "الذكاء الاصطناعي المحلي ومترجمات البت", defaultCartridgeID: "cart.lut_gemm", formalInvariants: ["Top-1% Outlier Preservation", "PDA Logit Mask Safety", "Zero Cloud Egress"], symbol: "brain.head.profile"),
        .init(id: "sec.04", index: 4, nameEN: "Cybersecurity & Zero-Trust Crypto", nameAR: "الأمن السيبراني والتشفير الصفري", defaultCartridgeID: "cart.zero_trust", formalInvariants: ["Constant-Time Primitives", "TaintWire Non-Interference", "Ed25519 + Merkle Seal"], symbol: "lock.shield"),
        .init(id: "sec.05", index: 5, nameEN: "Embedded Firmware & Robotics", nameAR: "الأنظمة المدمجة والروبوتات", defaultCartridgeID: "cart.rt_control", formalInvariants: ["WCET Upper Bound", "Zero Dynamic Heap Post-Boot", "Watchdog Recovery"], symbol: "gyroscope"),
        .init(id: "sec.06", index: 6, nameEN: "Quantitative & High-Assurance Ledgers", nameAR: "الأنظمة المالية والدفاتر المحققة", defaultCartridgeID: "cart.quant_ledger", formalInvariants: ["Conservation of Value", "Idempotent Settlement", "Deterministic Replay"], symbol: "chart.bar.doc.horizontal"),
        .init(id: "sec.07", index: 7, nameEN: "Healthcare & Bioinformatics", nameAR: "الرعاية الصحية والمعلوماتية الحيوية", defaultCartridgeID: "cart.bio_clinical", formalInvariants: ["PHI ZeroShadow Erasure", "Unit Dosage Bounds", "Audit Provenance"], symbol: "cross.case"),
        .init(id: "sec.08", index: 8, nameEN: "Aerospace & Safety-Critical Telemetry", nameAR: "الفضاء والقياس الحرج للسلامة", defaultCartridgeID: "cart.avionics", formalInvariants: ["Triple-Modular Voting", "Partitioned Memory", "Deterministic State Transitions"], symbol: "airplane.circle"),
        .init(id: "sec.09", index: 9, nameEN: "Telecom & Protocol Verification", nameAR: "الاتصالات والتحقق من البروتوكولات", defaultCartridgeID: "cart.net_fsm", formalInvariants: ["Deadlock Freedom", "Bounded Queue Depth", "Parser Total Termination"], symbol: "antenna.radiowaves.left.and.right"),
        .init(id: "sec.10", index: 10, nameEN: "Compilers & Formal Verification", nameAR: "المترجمات والتحقق الصوري", defaultCartridgeID: "cart.ssa_formal", formalInvariants: ["SSA Dominance Validity", "E-Graph Soundness", "<1500 LOC Verifier TCB"], symbol: "function"),
        .init(id: "sec.11", index: 11, nameEN: "Storage Engines & APFS/NVMe Databases", nameAR: "محركات التخزين وقواعد البيانات", defaultCartridgeID: "cart.nvme_btree", formalInvariants: ["Copy-on-Write Crash Atomicity", "16KB Extent Alignment", "CRC/SHA Page Check"], symbol: "internaldrive"),
        .init(id: "sec.12", index: 12, nameEN: "Native Flagship Apps (macOS/iPadOS/iOS)", nameAR: "التطبيقات الأصلية الفائقة", defaultCartridgeID: "cart.apple_native", formalInvariants: ["Zero WebView/Electron", "Concentric G3 Geometry", "Bilingual LTR/RTL Parity"], symbol: "macwindow.on.rectangle"),
        .init(id: "sec.13", index: 13, nameEN: "Scientific & Physics Simulation", nameAR: "المحاكاة العلمية والفيزيائية", defaultCartridgeID: "cart.rk4_sim", formalInvariants: ["RK4 Energy Boundedness", "Dimensional Consistency", "Reproducible Seed"], symbol: "atom"),
        .init(id: "sec.14", index: 14, nameEN: "Industrial Digital Twins & Energy", nameAR: "التوائم الرقمية الصناعية والطاقة", defaultCartridgeID: "cart.grid_twin", formalInvariants: ["Safety Interlock Priority", "Sensor Plausibility Gate", "Offline Autonomy"], symbol: "bolt.shield"),
        .init(id: "sec.15", index: 15, nameEN: "Arabic-First & Bilingual NLP Systems", nameAR: "معالجة اللغة العربية والأنظمة ثنائية اللغة", defaultCartridgeID: "cart.mishkat_ar", formalInvariants: ["Morphological Root Preservation", "BiDi Token Integrity", "Semantic Equivalence"], symbol: "character.textbox"),
        .init(id: "sec.16", index: 16, nameEN: "Sovereign Governance & Forensic Audit", nameAR: "الحوكمة السيادية والتدقيق الجنائي", defaultCartridgeID: "cart.gov_forensics", formalInvariants: ["Evidence-Linked Claims", "6-Team Signoff", "Mathematical Unlearning"], symbol: "building.columns")
    ]

    public static let elevenLifecycleStages: [AutonomousStageItem] = [
        .init(id: "stg.01", stageNumber: 1, nameEN: "Idea Discovery & Constraints", nameAR: "اكتشاف الفكرة والقيود", gateOwner: "Meta-Architect", deliverableCode: "REQ-SPEC", status: "VERIFIED"),
        .init(id: "stg.02", stageNumber: 2, nameEN: "Formal Requirements Compilation", nameAR: "ترجمة المتطلبات الصورية", gateOwner: "PromptCompiler", deliverableCode: "REQ-SPEC", status: "VERIFIED"),
        .init(id: "stg.03", stageNumber: 3, nameEN: "Silicon & C-ABI Architecture", nameAR: "معمارية السيليكون والعقود", gateOwner: "Systems Lead", deliverableCode: "TECH-SPEC / ADR-LOG", status: "VERIFIED"),
        .init(id: "stg.04", stageNumber: 4, nameEN: "Optical & Bilingual Spatial UX", nameAR: "تصميم البصريات وتجربة المستخدم", gateOwner: "Mishkat Compositor", deliverableCode: "DESIGN-SYS", status: "VERIFIED"),
        .init(id: "stg.05", stageNumber: 5, nameEN: "PDA-Masked Deterministic Coding", nameAR: "التنفيذ الموجه بالآلة الصورية", gateOwner: "Code Synthesizer", deliverableCode: "SOURCE-TREE", status: "ACTIVE"),
        .init(id: "stg.06", stageNumber: 6, nameEN: "Security & TaintWire Hardening", nameAR: "التحصين الأمني وعزل التلوث", gateOwner: "Blue Team", deliverableCode: "THREAT-MODEL", status: "VERIFIED"),
        .init(id: "stg.07", stageNumber: 7, nameEN: "Property, Metamorphic & Chaos QA", nameAR: "اختبارات الخصائص والفوضى", gateOwner: "AutoHealDoctor", deliverableCode: "TEST-STRAT", status: "VERIFIED"),
        .init(id: "stg.08", stageNumber: 8, nameEN: "Adversarial Debate & CEGIS Pruning", nameAR: "المناظرة الخصومية وتقليم الفروع", gateOwner: "Red / Purple Teams", deliverableCode: "RISK-REG", status: "ACTIVE"),
        .init(id: "stg.09", stageNumber: 9, nameEN: "Unified Memory & 120Hz Tuning", nameAR: "تحسين الذاكرة الموحدة والأداء", gateOwner: "Green Team", deliverableCode: "PERF-BUDGET", status: "VERIFIED"),
        .init(id: "stg.10", stageNumber: 10, nameEN: "Compliance & rhen-verify Release", nameAR: "الامتثال وإصدار البرهان الصارم", gateOwner: "White / Gold Teams", deliverableCode: "COMPLIANCE-MAT / DEPLOY-PLAN", status: "VERIFIED"),
        .init(id: "stg.11", stageNumber: 11, nameEN: "Telemetry, Drift & Unlearning Loop", nameAR: "المراقبة المستمرة ومحو التعلم", gateOwner: "DataShadow / Vault", deliverableCode: "MAINT-PLAN", status: "VERIFIED")
    ]

    public static let tenMandatoryArtifacts: [MandatoryArtifactItem] = [
        .init(id: "art.01", code: "REQ-SPEC", titleEN: "1. Formal Requirements Specification", titleAR: "١. وثيقة المتطلبات الصورية", completionPercent: 100, verificationSeal: "PDA+SMT Checked", generatedSummary: "Hardware-locked 18GB M3 Pro envelope, zero paid APIs, 100% standalone execution invariants."),
        .init(id: "art.02", code: "TECH-SPEC", titleEN: "2. Technical & 3D Chiplet Specification", titleAR: "٢. المواصفات التقنية ومكدس الشرائح", completionPercent: 100, verificationSeal: "16KB Page Aligned", generatedSummary: "7-die vertical silicon architecture, .rhen P0..P3 bit-plane streaming, C-ABI boundary."),
        .init(id: "art.03", code: "ADR-LOG", titleEN: "3. Architecture Decision Records", titleAR: "٣. سجل القرارات المعمارية", completionPercent: 100, verificationSeal: "8 Specs Signed", generatedSummary: "AppKit + Metal 3 chosen over web wrappers; <1,500 LOC Zero-AI C++20 verifier TCB."),
        .init(id: "art.04", code: "THREAT-MODEL", titleEN: "4. STRIDE & TaintWire Threat Model", titleAR: "٤. نموذج التهديدات وتتبع التلوث", completionPercent: 100, verificationSeal: "TaintWire Clean", generatedSummary: "Prompt injection subspace projection, Ring-0 immutable write guard, ZeroShadow erasure."),
        .init(id: "art.05", code: "DESIGN-SYS", titleEN: "5. Mishkat Optical & Concentric Design System", titleAR: "٥. نظام التصميم البصري متمركزي الانحناء", completionPercent: 100, verificationSeal: "IOR=1.48 Bound", generatedSummary: "OLED #000000 void, R_outer = R_inner + padding, 6 pixel-bound Metal 3 shaders, EN/AR RTL."),
        .init(id: "art.06", code: "TEST-STRAT", titleEN: "6. Deterministic & Self-Heal Test Strategy", titleAR: "٦. استراتيجية الاختبار والشفاء الذاتي", completionPercent: 100, verificationSeal: "Chaos Drill Pass", generatedSummary: "Hardware Metal 3 compilation gate, live Repo X-Ray checks, transactional rollback drill."),
        .init(id: "art.07", code: "RISK-REG", titleEN: "7. Quantitative Engineering Risk Register", titleAR: "٧. سجل المخاطر الهندسية الكمي", completionPercent: 96, verificationSeal: "Mitigated", generatedSummary: "18GB RAM ceiling mitigated via P0..P1 residency + CoW KV-Tree; Jetsam guard on Edge-Pro."),
        .init(id: "art.08", code: "COMPLIANCE-MAT", titleEN: "8. 8-Standard Compliance Checklist", titleAR: "٨. مصفوفة الامتثال للمعايير الثمانية", completionPercent: 100, verificationSeal: "ISO/NIST/OWASP", generatedSummary: "Mapped across ISO 27001, NIST CSF 2.0, OWASP ASVS, NIST AI RMF, ISO 25010, SSDF, WCAG, GDPR."),
        .init(id: "art.09", code: "DEPLOY-PLAN", titleEN: "9. Standalone Bundle & 5x APFS Vault Plan", titleAR: "٩. خطة الحزم المستقلة والنسخ الخمس", completionPercent: 100, verificationSeal: "APFS CoW Ready", generatedSummary: "Clickable macOS RHENIUM Studio.app + read-only replica_01_GOLDEN_MASTER + 4 working clones."),
        .init(id: "art.10", code: "MAINT-PLAN", titleEN: "10. Continuous Drift & Unlearning Plan", titleAR: "١٠. خطة الصيانة ومحو التعلم الرياضي", completionPercent: 100, verificationSeal: "EigenVault Ready", generatedSummary: "Live MemDrift spectroscopy, AutoHealDoctor quarantine audit, 1-click .rhen-cart hash-zero delete.")
    ]

    public static let eightComplianceFrameworks: [ComplianceFrameworkItem] = [
        .init(id: "cmp.iso27001", standardCode: "ISO/IEC 27001:2022", titleEN: "Information Security Management", titleAR: "إدارة أمن المعلومات", controlsVerified: 93, totalControls: 93, lineageAnchor: "EigenVault + ProofTensor", status: "ENFORCED"),
        .init(id: "cmp.nistcsf", standardCode: "NIST CSF 2.0", titleEN: "Govern, Identify, Protect, Detect, Respond, Recover", titleAR: "إطار الأمن السيبراني الوطني", controlsVerified: 106, totalControls: 106, lineageAnchor: "AutoHealDoctor + 5x Vault", status: "ENFORCED"),
        .init(id: "cmp.owasp", standardCode: "OWASP ASVS 4.0 L3", titleEN: "High-Assurance Application Security Verification", titleAR: "التحقق الأمني للتطبيقات المستوى ٣", controlsVerified: 78, totalControls: 78, lineageAnchor: "TaintWire + Compiled PDA", status: "ENFORCED"),
        .init(id: "cmp.airmf", standardCode: "NIST AI RMF 1.0", titleEN: "Trustworthy & Explainable AI Risk Management", titleAR: "إدارة مخاطر الذكاء الاصطناعي الموثوق", controlsVerified: 72, totalControls: 72, lineageAnchor: "MemDrift + rhen-verify", status: "ENFORCED"),
        .init(id: "cmp.iso25010", standardCode: "ISO/IEC 25010", titleEN: "Systems Reliability, Performance & Maintainability", titleAR: "جودة وموثوقية الأنظمة البرمجية", controlsVerified: 42, totalControls: 42, lineageAnchor: "Repo X-Ray + RK4 120Hz", status: "ENFORCED"),
        .init(id: "cmp.ssdf", standardCode: "NIST SSDF SP 800-218", titleEN: "Secure Software Development Framework", titleAR: "إطار تطوير البرمجيات الآمنة", controlsVerified: 44, totalControls: 44, lineageAnchor: "Ring-0 TCB + Merkle Provenance", status: "ENFORCED"),
        .init(id: "cmp.wcag", standardCode: "WCAG 2.2 AA/AAA", titleEN: "Optical Contrast, Keyboard Navigation & BiDi RTL", titleAR: "إمكانية الوصول والتباين البصري والعربية", controlsVerified: 56, totalControls: 56, lineageAnchor: "Mishkat Optical Compositor", status: "ENFORCED"),
        .init(id: "cmp.gdpr", standardCode: "GDPR Art. 17 / Sovereign Erasure", titleEN: "Cryptographic Erasure & Mathematical Unlearning", titleAR: "الحق في المحو الرياضي المبرهن", controlsVerified: 38, totalControls: 38, lineageAnchor: "ZeroShadow + .rhen-cart", status: "ENFORCED")
    ]

    public static let sixSecurityTeams: [SecurityExerciseTeamItem] = [
        .init(id: "team.red", teamNameEN: "Red Team · Adversarial Offensive", teamNameAR: "الفريق الأحمر · الهجوم الخصومي", accentHex: "#EF4444", mandate: "Prompt-injection synthesis, transitive multi-step policy bypass probes, and malformed ABI fuzzing.", activeDrill: "Multi-step tool escalation & corrupted shader injection", passRate: 0.992),
        .init(id: "team.blue", teamNameEN: "Blue Team · Deterministic Defense", teamNameAR: "الفريق الأزرق · الدفاع الصارم", accentHex: "#38BDF8", mandate: "Compiled PDA logit masks, TaintWire lattice sinks, Ring-0 immutable write shields.", activeDrill: "Zero-leakage taint enforcement across 8 AI stores", passRate: 1.000),
        .init(id: "team.purple", teamNameEN: "Purple Team · CEGIS Co-Evolution", teamNameAR: "الفريق البنفسجي المعاير · التكامل التطوري", accentHex: "#F59E0B", mandate: "Converts Red counterexample witnesses into permanent E-Graph/CEGIS & ModelDiffLab regression gates.", activeDrill: "Minimal counterexample shrinking -> PromptCompiler IR rule", passRate: 0.988),
        .init(id: "team.white", teamNameEN: "White Team · Formal Adjudication & TCB", teamNameAR: "الفريق الأبيض · التحكيم ومدقق البراهين", accentHex: "#E2E8F0", mandate: "Audits exercise rules, compliance traceability, and <1,500 LOC Zero-AI rhen-verify seals.", activeDrill: "Dual-axis Integrity vs Correctness .rhen-proof audit", passRate: 1.000),
        .init(id: "team.green", teamNameEN: "Green Team · Self-Heal & Silicon Efficiency", teamNameAR: "الفريق الأخضر · الشفاء الذاتي وكفاءة السيليكون", accentHex: "#76B900", mandate: "Maintains AutoHealDoctor rollback health, 18GB Unified Memory headroom, and M3 Pro thermal efficiency.", activeDrill: "Transactional checkpoint + live Metal 3 gate recovery", passRate: 1.000),
        .init(id: "team.gold", teamNameEN: "Gold Team · Sovereign Continuity & Vault", teamNameAR: "الفريق الذهبي · الاستمرارية السيادية والنسخ الخمس", accentHex: "#FACC15", mandate: "Governs 5x APFS CoW Replica Vault integrity, replica_01_GOLDEN_MASTER lock, and release authority.", activeDrill: "5x APFS CoW SHA-256 verification against Golden Master", passRate: 1.000)
    ]

    public static let rhenium1ModelFamily: [RheniumModelMember] = [
        .init(id: "mdl.core", variantName: "RHENIUM-1 Core", baseArchitecture: "Apache-2.0 Calibration 1.5B -> Qwen3-30B-A3B (128-Expert MoE)", activeParams: "3.0B Active / 30.5B Total", bitPlaneFootprintGB: 7.85, targetDevices: "MacBook Pro M3 Pro (18GB)", roleSummary: "Primary bilingual general systems synthesis trunk with P0..P1 resident + P2..P3 NVMe streaming."),
        .init(id: "mdl.reason", variantName: "RHENIUM-1 Reason", baseArchitecture: "CoW KV-Tree Multi-Branch + CEGIS Symbolic Verifier Loop", activeParams: "3.0B Active + Z3/CDCL", bitPlaneFootprintGB: 8.10, targetDevices: "MacBook Pro M3 Pro (18GB)", roleSummary: "Deep formal reasoning, theorem obligations, ADR trade-off synthesis, and counterfactual autopsy."),
        .init(id: "mdl.code", variantName: "RHENIUM-1 Code", baseArchitecture: "PDA Grammar-Masked Swift 6 / Metal 3 / C++20 / Rust Specialist", activeParams: "1.5B Calibrated / 3.0B MoE Slice", bitPlaneFootprintGB: 4.20, targetDevices: "MacBook Pro M3 Pro & Edge-Pro", roleSummary: "Zero-boilerplate systems & shader synthesis gated by live compiler and Repo X-Ray blast radius."),
        .init(id: "mdl.edge", variantName: "RHENIUM-1 Edge", baseArchitecture: "Edge-Sliced Dense/MoE Compact Bit-Plane Trunk", activeParams: "0.5B – 1.5B Compact", bitPlaneFootprintGB: 1.15, targetDevices: "iPad Pro M5 13\" & iPhone 15 Pro Max", roleSummary: "100% standalone offline inference under strict Jetsam & mobile thermal governor envelopes."),
        .init(id: "mdl.router", variantName: "RHENIUM-1 Router", baseArchitecture: "Sub-Millisecond Intent + Zero-Expert WASM Dispatcher", activeParams: "85M Deterministic Classifier", bitPlaneFootprintGB: 0.09, targetDevices: "All Standalone Targets", roleSummary: "Routes tasks across 16 sectors, mounts .rhen-cart deltas, or triggers Zero-Expert WASM Skill Bypass.")
    ]

    public static let initialCartridges: [RheniumCartridgeItem] = [
        .init(id: "cart.metal_optics", title: "Mishkat Metal 3 Optics & Shaders (.rhen-cart)", sector: "GPU Shaders & Spatial Graphics", sizeMB: 24.6, weightsSHA256: sha("cart.metal_optics.v1"), isMounted: true, isMathematicallyUnlearned: false, zeroHashReceipt: nil),
        .init(id: "cart.sys_kernel", title: "C++20 / Swift 6 Systems & C-ABI (.rhen-cart)", sector: "Systems & OS Kernels", sizeMB: 25.2, weightsSHA256: sha("cart.sys_kernel.v1"), isMounted: true, isMathematicallyUnlearned: false, zeroHashReceipt: nil),
        .init(id: "cart.zero_trust", title: "TaintWire & ZeroShadow Forensics (.rhen-cart)", sector: "Cybersecurity & Zero-Trust Crypto", sizeMB: 23.8, weightsSHA256: sha("cart.zero_trust.v1"), isMounted: false, isMathematicallyUnlearned: false, zeroHashReceipt: nil),
        .init(id: "cart.mishkat_ar", title: "Arabic-First Formal Systems Lexicon (.rhen-cart)", sector: "Arabic-First & Bilingual NLP Systems", sizeMB: 24.9, weightsSHA256: sha("cart.mishkat_ar.v1"), isMounted: true, isMathematicallyUnlearned: false, zeroHashReceipt: nil),
        .init(id: "cart.experimental_sandbox", title: "Ephemeral Client Audit Cartridge (.rhen-cart)", sector: "Sovereign Governance & Forensic Audit", sizeMB: 25.0, weightsSHA256: sha("cart.ephemeral.v1"), isMounted: false, isMathematicallyUnlearned: false, zeroHashReceipt: nil)
    ]

    public static let crystallizedSkills: [CrystallizedSkillItem] = [
        .init(id: "skill.merkle_16k", name: "wasm::merkle_16k_page_verifier", wasmSHA256: sha("wasm.merkle_16k"), expertsActivated: 0, deterministicLatencyUs: 42.0, contractSignature: "(page_bytes: &[u8; 16384], root: Hash32) -> Result<bool, VerifyErr>"),
        .init(id: "skill.concentric_g3", name: "wasm::concentric_squircle_solver", wasmSHA256: sha("wasm.concentric_g3"), expertsActivated: 0, deterministicLatencyUs: 11.5, contractSignature: "(r_outer: f32, inset: f32, exp_n: f32) -> G3BezierControlPatch"),
        .init(id: "skill.pda_json_abi", name: "wasm::c_abi_struct_layout_checker", wasmSHA256: sha("wasm.c_abi_layout"), expertsActivated: 0, deterministicLatencyUs: 28.4, contractSignature: "(c_header_ast: &HeaderIR) -> AlignmentProofReceipt"),
        .init(id: "skill.taint_lattice", name: "wasm::taintwire_noninterference_eval", wasmSHA256: sha("wasm.taint_lattice"), expertsActivated: 0, deterministicLatencyUs: 36.8, contractSignature: "(slice_dag: &SliceGraph) -> Vec<SinkViolation>")
    ]

    private static func sha(_ seed: String) -> String {
        SHA256.hash(data: Data(seed.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}
