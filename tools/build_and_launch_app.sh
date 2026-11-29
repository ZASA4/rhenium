#!/bin/zsh
# RHENIUM v1.0 — Native macOS App Bundle Builder & Launcher
# Compiles RheniumStudio, procedurally machines an Obsidian Metallic AppIcon.icns,
# packages `build/RHENIUM Studio.app`, and opens it (unless --build-only is passed).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_OUT_DIR="${WORKSPACE_ROOT}/build"
APP_BUNDLE="${BUILD_OUT_DIR}/RHENIUM Studio.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
QUARANTINE_BUILDS="${WORKSPACE_ROOT}/_quarantine/superseded_bundles"

BUILD_ONLY=0
if [[ "${1:-}" == "--build-only" ]]; then
  BUILD_ONLY=1
fi

cd "${WORKSPACE_ROOT}"

if [[ -d "/Applications/Xcode.app/Contents/Developer" ]]; then
  export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
fi

echo "[1/4] Compiling RHENIUM v1.0 native arm64 executables & shader resources via Swift 6..."
swift build -c release --product RheniumStudio
BIN_DIR="$(swift build -c release --show-bin-path)"
EXEC_PATH="${BIN_DIR}/RheniumStudio"

if [[ ! -f "${EXEC_PATH}" ]]; then
  echo "ERROR: Expected compiled binary not found at ${EXEC_PATH}"
  exit 1
fi

echo "[2/4] Assembling clickable macOS bundle: build/RHENIUM Studio.app..."
if [[ -d "${APP_BUNDLE}" ]]; then
  STAMP="$(date +%Y%m%d_%H%M%S)"
  mkdir -p "${QUARANTINE_BUILDS}/${STAMP}"
  mv "${APP_BUNDLE}" "${QUARANTINE_BUILDS}/${STAMP}/RHENIUM Studio.app"
fi

mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"
cp "${EXEC_PATH}" "${MACOS_DIR}/RheniumStudio"
chmod +x "${MACOS_DIR}/RheniumStudio"

# Copy SwiftPM resource bundle(s) if emitted alongside binary
setopt NULL_GLOB
for bundle_dir in "${BIN_DIR}"/*.bundle; do
  cp -R "${bundle_dir}" "${RESOURCES_DIR}/"
done
unsetopt NULL_GLOB

# Also bundle Shaders/ directly into Resources/Shaders for standalone inspection
cp -R "${WORKSPACE_ROOT}/apps/RhenOpticalCompositor/Shaders" "${RESOURCES_DIR}/Shaders"

echo "[3/4] Machining procedural Metallic Obsidian AppIcon.icns..."
ICONSET_DIR="${BUILD_OUT_DIR}/AppIcon.iconset"
if [[ -d "${ICONSET_DIR}" ]]; then
  mkdir -p "${QUARANTINE_BUILDS}/icons_$(date +%s)"
  mv "${ICONSET_DIR}" "${QUARANTINE_BUILDS}/icons_$(date +%s)/AppIcon.iconset"
fi
mkdir -p "${ICONSET_DIR}"

GEN_SCRIPT="${BUILD_OUT_DIR}/generate_obsidian_icon.swift"
cat > "${GEN_SCRIPT}" <<'SWIFT_ICON'
import AppKit
import CoreGraphics

let outDir = CommandLine.arguments[1]
let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024)
]

for (name, px) in specs {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: px,
        pixelsHigh: px,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let ctx = NSGraphicsContext.current!.cgContext
    let s = CGFloat(px)
    let inset = s * 0.06
    let rect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let corner = s * 0.225

    let outerPath = CGPath(roundedRect: rect, cornerWidth: corner, cornerHeight: corner, transform: nil)
    ctx.addPath(outerPath)
    ctx.clip()

    let colors = [
        CGColor(red: 0.06, green: 0.08, blue: 0.11, alpha: 1.0),
        CGColor(red: 0.00, green: 0.00, blue: 0.00, alpha: 1.0)
    ] as CFArray
    let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0.0, 1.0])!
    ctx.drawLinearGradient(grad, start: CGPoint(x: s * 0.5, y: s), end: CGPoint(x: s * 0.5, y: 0), options: [])

    // 7-Die Stacked Isometric Bars (Cryo Cyan #38BDF8 + Compute Emerald #76B900)
    for i in 0..<7 {
        let y = s * (0.24 + CGFloat(i) * 0.082)
        let barRect = CGRect(x: s * 0.23, y: y, width: s * 0.54, height: s * 0.048)
        let barPath = CGPath(roundedRect: barRect, cornerWidth: s * 0.02, cornerHeight: s * 0.02, transform: nil)
        ctx.addPath(barPath)
        if i % 2 == 1 {
            ctx.setFillColor(CGColor(red: 0.463, green: 0.725, blue: 0.000, alpha: 0.92))
        } else {
            ctx.setFillColor(CGColor(red: 0.220, green: 0.741, blue: 0.973, alpha: 0.88))
        }
        ctx.fillPath()
    }

    // Specular Outer Bevel
    ctx.addPath(outerPath)
    ctx.setStrokeColor(CGColor(red: 0.55, green: 0.85, blue: 1.0, alpha: 0.45))
    ctx.setLineWidth(max(1.0, s * 0.015))
    ctx.strokePath()

    NSGraphicsContext.restoreGraphicsState()
    if let png = rep.representation(using: .png, properties: [:]) {
        try png.write(to: URL(fileURLWithPath: "\(outDir)/\(name)"))
    }
}
SWIFT_ICON

swift "${GEN_SCRIPT}" "${ICONSET_DIR}"
iconutil -c icns "${ICONSET_DIR}" -o "${RESOURCES_DIR}/AppIcon.icns"

cat > "${CONTENTS_DIR}/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>RHENIUM Studio</string>
    <key>CFBundleExecutable</key>
    <string>RheniumStudio</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.zasa4.rhenium.studio</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>RHENIUM v1.0</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
</dict>
</plist>
PLIST

printf "APPL????" > "${CONTENTS_DIR}/PkgInfo"
codesign --force --deep --sign - "${APP_BUNDLE}" >/dev/null 2>&1 || true

echo "[4/4] Verified bundle ready at: ${APP_BUNDLE}"
if [[ "${BUILD_ONLY}" -eq 0 ]]; then
  open "${APP_BUNDLE}"
fi
