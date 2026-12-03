#!/bin/zsh
# RHENIUM v1.0 — Build minimal native AppKit + WKWebView wrapper into build/RHENIUM Studio.app
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_BUNDLE="${WORKSPACE_ROOT}/build/RHENIUM Studio.app"
MACOS_DIR="${APP_BUNDLE}/Contents/MacOS"
BIN_PATH="${MACOS_DIR}/RheniumStudio"
PLIST_PATH="${APP_BUNDLE}/Contents/Info.plist"

mkdir -p "${MACOS_DIR}"

swiftc -O \
  -framework AppKit \
  -framework WebKit \
  -framework LocalAuthentication \
  -framework Security \
  -framework CryptoKit \
  "${SCRIPT_DIR}/RheniumStudioShell.swift" \
  -o "${BIN_PATH}"

if [[ -f "${SCRIPT_DIR}/RheniumSecureEnclave.swift" ]]; then
  swiftc -O \
    -framework Foundation \
    -framework LocalAuthentication \
    -framework Security \
    -framework CryptoKit \
    "${SCRIPT_DIR}/RheniumSecureEnclave.swift" \
    -o "${WORKSPACE_ROOT}/build/rhen-enclave-helper"
  cp -f "${WORKSPACE_ROOT}/build/rhen-enclave-helper" "${MACOS_DIR}/rhen-enclave-helper"
fi

cat > "${PLIST_PATH}" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>RheniumStudio</string>
  <key>CFBundleIdentifier</key>
  <string>com.rhenium.studio</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>RHENIUM Studio</string>
  <key>CFBundleDisplayName</key>
  <string>RHENIUM v1.0</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1.0</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
PLIST

echo "Built native shell: ${APP_BUNDLE}"
