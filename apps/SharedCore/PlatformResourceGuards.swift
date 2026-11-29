import Foundation

public struct StandaloneDeviceBudget: Identifiable, Equatable, Sendable {
    public let id: String
    public let productTitle: String
    public let hardwareTarget: String
    public let unifiedMemoryGB: Double
    public let jetsamCeilingGB: Double
    public let residentBitPlaneBudgetGB: Double
    public let kvTreeMaxPages16KB: Int
    public let maxRenderHz: Int
    public let governorPolicy: String
}

/// Enforces 100% standalone single-device memory, Jetsam, and thermal budgets across Mac Studio, iPad Pro M5, and iPhone 15 Pro Max.
public enum PlatformResourceGuards {
    public static let studioMacM3Pro = StandaloneDeviceBudget(
        id: "target.mac_m3_pro",
        productTitle: "RHENIUM v1.0 Studio",
        hardwareTarget: "MacBook Pro · Apple M3 Pro (18GB UM / 1TB NVMe)",
        unifiedMemoryGB: 18.0,
        jetsamCeilingGB: 14.2,
        residentBitPlaneBudgetGB: 8.2,
        kvTreeMaxPages16KB: 131_072, // 2.0 GB CoW KV-Tree ceiling
        maxRenderHz: 120,
        governorPolicy: "P0..P1 Wired/Active + Double-Buffered MTLIOCommandQueue P2..P3 NVMe Stream"
    )

    public static let edgeProiPadM5 = StandaloneDeviceBudget(
        id: "target.ipad_m5_edge_pro",
        productTitle: "RHENIUM v1.0 Edge-Pro",
        hardwareTarget: "iPad Pro M5 13-inch (256GB · Standalone)",
        unifiedMemoryGB: 16.0,
        jetsamCeilingGB: 10.5,
        residentBitPlaneBudgetGB: 4.4,
        kvTreeMaxPages16KB: 65_536,
        maxRenderHz: 120,
        governorPolicy: "os_proc_available_memory() Proactive Jetsam Guard (<80% envelope) + Zero Tethered Cables"
    )

    public static let pocketiPhone15ProMax = StandaloneDeviceBudget(
        id: "target.iphone_15pm_pocket",
        productTitle: "RHENIUM v1.0 Pocket",
        hardwareTarget: "iPhone 15 Pro Max (256GB · Standalone)",
        unifiedMemoryGB: 8.0,
        jetsamCeilingGB: 4.6,
        residentBitPlaneBudgetGB: 1.25,
        kvTreeMaxPages16KB: 16_384,
        maxRenderHz: 120,
        governorPolicy: "Thermal Governor (120Hz -> 60Hz on .serious) + Zero-Expert WASM Skill Priority"
    )

    public static let allTargets: [StandaloneDeviceBudget] = [
        studioMacM3Pro, edgeProiPadM5, pocketiPhone15ProMax
    ]
}
