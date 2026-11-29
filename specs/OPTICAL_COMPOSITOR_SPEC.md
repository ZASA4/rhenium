# RHENIUM v1.0 — Pixel-Bound `RhenOpticalCompositor` (`AppKit` + `Metal 3`) Specification

## 1. Visual & Architectural Mandate
`RhenOpticalCompositor` (`Die 6`) eliminates stock macOS sidebars (`NavigationSplitView`), generic SwiftUI `List`/`Form`/`GroupBox` containers, plain `.ultraThinMaterial` rectangles, web wrappers, and cliché purple gradients. Every surface is grounded in physical optics, machined obsidian geometry, and 120Hz GPU telemetry.

## 2. Calibrated Obsidian & Telemetry Chromatic System
- **Void Substrate:** Pure OLED Obsidian `#000000` (`RGB 0, 0, 0`).
- **Machined Titanium Elevation Planes:** `#07090D` (Elevation 1) and `#0E1218` (Elevation 2) with `0.5pt` top-edge specular catchlights (`rgba(255, 255, 255, 0.22)` fading laterally).
- **Precision Instrument Accents:**
  - Compute Emerald: `#76B900` (Nominal silicon, verified proofs, active LUT-GEMM)
  - Cryo Cyan: `#38BDF8` (Optical refraction, Unified Memory residency, KV-Tree pages)
  - Thermal Amber: `#F59E0B` (Epistemic uncertainty spikes, drift warnings, pending gates)
  - Alert Crimson: `#EF4444` (Policy contradictions, taint leaks, quarantined faults)

## 3. Concentric Squircle Law (`ConcentricGeometry.swift`)
All nested containers obey exact concentric curvature so inner and outer bezels share a common center of curvature:
$$R_{\text{outer}} = R_{\text{inner}} + P_{\text{inset}}, \qquad R_{\text{inner}} = \max\bigl(R_{\text{min}},\, R_{\text{outer}} - P_{\text{inset}}\bigr)$$
rendered with continuous curvature (`RoundedRectangle(cornerRadius:style: .continuous)` on SwiftUI clip masks and G3 $L^p$ superellipse signed distance fields $|x|^n + |y|^n = r^n$, $n \approx 4.4$, inside Metal fragment shaders).

## 4. Six Pixel-Bound `Metal 3` Shaders (100% Live in UI)
Every `.metal` file in `apps/RhenOpticalCompositor/Shaders/` is compiled on the live `Apple M3 Pro` `MTLDevice` and bound directly to visible UI views:

1. **`LiquidGlassPixelEffect.metal` -> `LiquidGlassSlab` & `DesktopFloatingWidgetPanel`:**
   - Computes curved bevel surface normals $\mathbf{N}(u,v)$ along the concentric squircle perimeter.
   - Applies 3D **Snell's Law refraction** ($\eta_1 / \eta_2 = 1.0 / \text{IOR}$, default $\text{IOR} = 1.48$ crown borosilicate glass) against the live Dual-Kawase backdrop texture.
   - Separates R/G/B refraction offsets by Cauchy dispersion ($\Delta \eta_{\text{RGB}}$) along curved bevels.
   - Computes **Schlick-Fresnel rim reflectance** modulated by live normalized cursor coordinates & cursor velocity, plus micro-anisotropic optical grain.
2. **`DualKawaseBlur.metal` -> Live Backdrop Pyramid in `MetalContextSingleton` & `LiquidGlassSlab`:**
   - Synthesizes the live dynamic spatial telemetry field texture and executes multi-pass GPU Dual-Kawase downsample + upsample kernels parameterized by slab Z-elevation.
3. **`LiquidSquircleSDF.metal` -> `DynamicOpticalCapsule` & `MorphingSpatialDock`:**
   - Evaluates smooth-minimum polynomial coalescence ($\text{smin}_k(d_A, d_B)$) between adjacent G3 superellipse capsules and active hover indicators so pills merge and separate like surface-tension liquid mercury.
4. **`ChipletStack3D.metal` -> `MetalChipletStack3DView` (`Silicon3DStackHUDView`):**
   - Ray-marches / projects all **7 vertically stacked 3D silicon chiplets** (`Die 0` .. `Die 6`) with trackpad 3D orbit/pitch, click-to-inspect die selection, and animated Through-Silicon Via (`TSV`) vertical light pulses driven by live M3 Pro RAM pressure & GPU load.
5. **`ComputeGraph120Hz.metal` -> `MetalComputeGraphView` (`RepoXRayView`, `AgentAutopsyView`, `DataShadowView`, `ProjectFactoryAndDebateView`):**
   - Runs a GPU compute Verlet force-directed integration pass (`verletGraphStepKernel`) + instanced anti-aliased cubic Bezier splines carrying animated signal-pulse packets + glowing node glyphs with pan, zoom, click-selection, and blast-radius dimming.
6. **`TelemetryScope120Hz.metal` -> `MetalOscilloscopeView` (`Silicon3DStackHUDView`, `ModelDiffLabView`, `FloatingTelemetryLoupe`):**
   - Renders sub-pixel anti-aliased multi-channel phosphor waveforms, persistence glow, calibrated reticle grids, dual-distribution activation drift spectrograms, and Unified Memory residency bars.

## 5. `RK4MotionEngine.swift`, Frameless `NSWindow`, Floating `NSPanel` Widgets & Bilingual Parity
- **4th-Order Runge-Kutta (`RK4`) Spring-Damper Solver:** Integrates $\ddot{x} = -k(x - x_{\text{target}}) - c\dot{x}$ accurately across variable frame intervals with velocity inheritance and `NSHapticFeedbackManager` alignment detents.
- **Frameless Obsidian Host (`FramelessObsidianWindow`):** Borderless full-bleed AppKit `NSWindow` with custom titlebar hit-testing, traffic-light integration, split-workspace docking, and `Cmd+K` `SpatialCommandPalette`.
- **Floating Desktop Liquid-Glass Widgets (`DesktopFloatingWidgetPanel`):** Non-activating floating `NSPanel` (`NSWindow.Level.floating`, `canJoinAllSpaces`) placing live interactive Liquid-Glass widgets directly onto the macOS desktop alongside native `WidgetKit` (`apps/Widgets/`).
- **First-Class `EN (LTR) <-> AR (RTL)` Spatial Typography:** Instant runtime layout-direction mirroring (`\.layoutDirection`) pairing crisp `SF Pro`, `SF Arabic`, and `.monospacedDigit()` `SF Mono` telemetry counters.
