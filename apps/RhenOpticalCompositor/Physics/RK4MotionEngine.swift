import Foundation
#if os(macOS)
import AppKit
#endif

/// 4th-Order Runge-Kutta (RK4) spring-damper solver with velocity inheritance,
/// magnetic dock magnification field, and tactile NSHapticFeedbackManager detents.
public struct RK4SpringState: Sendable, Equatable {
    public var position: Double
    public var velocity: Double
    public var target: Double

    public init(initial: Double = 0.0) {
        self.position = initial
        self.velocity = 0.0
        self.target = initial
    }

    public mutating func step(dt: Double, stiffness: Double = 290.0, damping: Double = 26.0) {
        let clampedDt = min(max(dt, 0.0005), 0.033)
        func accel(_ x: Double, _ v: Double) -> Double {
            -stiffness * (x - target) - damping * v
        }

        let x0 = position
        let v0 = velocity

        let k1x = v0
        let k1v = accel(x0, v0)

        let k2x = v0 + 0.5 * clampedDt * k1v
        let k2v = accel(x0 + 0.5 * clampedDt * k1x, v0 + 0.5 * clampedDt * k1v)

        let k3x = v0 + 0.5 * clampedDt * k2v
        let k3v = accel(x0 + 0.5 * clampedDt * k2x, v0 + 0.5 * clampedDt * k2v)

        let k4x = v0 + clampedDt * k3v
        let k4v = accel(x0 + clampedDt * k3x, v0 + clampedDt * k3v)

        position = x0 + (clampedDt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        velocity = v0 + (clampedDt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        if abs(position - target) < 0.0002 && abs(velocity) < 0.001 {
            position = target
            velocity = 0.0
        }
    }
}

public enum RK4MotionEngine {
    /// Gaussian magnetic dock magnification scale for icon at `itemCenterX` given cursor `hoverX`.
    public static func magneticDockMagnification(
        itemCenterX: CGFloat,
        hoverX: CGFloat?,
        sigma: CGFloat = 68.0,
        maxBoost: CGFloat = 0.28
    ) -> CGFloat {
        guard let hx = hoverX else { return 1.0 }
        let d = (itemCenterX - hx) / max(12.0, sigma)
        let bell = exp(-0.5 * d * d)
        return 1.0 + maxBoost * bell
    }

    @MainActor
    public static func triggerAlignmentDetentHaptic() {
        #if os(macOS)
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
        #endif
    }

    @MainActor
    public static func triggerLevelChangeHaptic() {
        #if os(macOS)
        NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .default)
        #endif
    }
}
