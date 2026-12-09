#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="Rhenium.app"
BUILD_APP="$ROOT_DIR/build/$APP_NAME"
ICONSET_DIR="$ROOT_DIR/build/Rhenium.iconset"
SRC_PNG="$ROOT_DIR/assets/badge-pqc-verified.png"

rm -rf "$BUILD_APP" "$ICONSET_DIR"
mkdir -p "$BUILD_APP/Contents/MacOS" "$BUILD_APP/Contents/Resources" "$ICONSET_DIR"

echo "=== [1/4] Generating AppIcon.icns from $SRC_PNG ==="
for sz in 16 32 128 256 512; do
  sips -z "$sz" "$sz" "$SRC_PNG" --out "$ICONSET_DIR/icon_${sz}x${sz}.png" >/dev/null
  dbl=$((sz * 2))
  sips -z "$dbl" "$dbl" "$SRC_PNG" --out "$ICONSET_DIR/icon_${sz}x${sz}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET_DIR" -o "$BUILD_APP/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET_DIR"

echo "=== [2/4] Compiling native Swift AppKit + WKWebView binary ==="
swiftc -O "$ROOT_DIR/desktop/RheniumApp.swift" \
  -framework Cocoa -framework WebKit -framework Security \
  -o "$BUILD_APP/Contents/MacOS/Rhenium"

echo "=== [3/4] Writing Info.plist ==="
cat > "$BUILD_APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Rhenium</string>
  <key>CFBundleDisplayName</key><string>RHENIUM v1.0</string>
  <key>CFBundleIdentifier</key><string>io.rhenium.desktop.v1</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleExecutable</key><string>Rhenium</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>RheniumWorkspacePath</key><string>$ROOT_DIR</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key><true/>
  </dict>
</dict>
</plist>
EOF

echo "=== [4/4] Installing to /Applications/Rhenium.app ==="
rm -rf "/Applications/$APP_NAME"
cp -R "$BUILD_APP" "/Applications/$APP_NAME"
ls -ld "/Applications/$APP_NAME"
