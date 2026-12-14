import Cocoa
import Security
import UniformTypeIdentifiers
import WebKit

final class RheniumAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKScriptMessageHandler {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var backendProcess: Process?
    private let port: Int = 8420
    private let nativeBridgeName: NSString = "rheniumNative"
    private let saveFileActionLiteral: StaticString = "save_file"
    private lazy var sessionToken: String = RheniumAppDelegate.generateToken()

    private static func generateToken() -> String {
        var bytes = [UInt8](repeating: 0, count: 32)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        return Data(bytes).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    private func resolveWorkspaceRoot() -> String {
        if let plistPath = Bundle.main.object(forInfoDictionaryKey: "RheniumWorkspacePath") as? String,
           FileManager.default.fileExists(atPath: plistPath) {
            return plistPath
        }
        if let envPath = ProcessInfo.processInfo.environment["RHENIUM_ROOT"],
           FileManager.default.fileExists(atPath: envPath) {
            return envPath
        }
        return FileManager.default.currentDirectoryPath
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.appearance = NSAppearance(named: .darkAqua)
        buildMainMenu()

        let rect = NSRect(x: 0, y: 0, width: 1280, height: 820)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "RHENIUM"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.backgroundColor = NSColor(calibratedRed: 0.055, green: 0.055, blue: 0.067, alpha: 1.0)
        window.center()

        let cfg = WKWebViewConfiguration()
        cfg.userContentController.add(self, name: nativeBridgeName as String)
        let scriptSrc = "window.__RHENIUM_TOKEN__ = \"\(sessionToken)\";"
        let userScript = WKUserScript(source: scriptSrc, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        cfg.userContentController.addUserScript(userScript)

        webView = WKWebView(frame: rect, configuration: cfg)
        webView.uiDelegate = self
        webView.setValue(false, forKey: "drawsBackground")
        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        startBackendAndLoad()
    }

    private func startBackendAndLoad() {
        let root = resolveWorkspaceRoot()
        let venvPy = (root as NSString).appendingPathComponent("backend/.venv/bin/python")
        let pyExec = FileManager.default.isExecutableFile(atPath: venvPy) ? venvPy : "/usr/bin/python3"

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pyExec)
        proc.arguments = ["-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "\(port)"]
        proc.currentDirectoryURL = URL(fileURLWithPath: root)

        var env = ProcessInfo.processInfo.environment
        let existingPath = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + existingPath
        env["RHENIUM_TOKEN"] = sessionToken
        env["RHENIUM_PORT"] = "\(port)"
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env

        do {
            try proc.run()
            backendProcess = proc
        } catch {
            showAlert("Failed to launch RHENIUM backend: \(error.localizedDescription)")
            return
        }

        waitForHealthAndLoad(attemptsRemaining: 120)
    }

    private func waitForHealthAndLoad(attemptsRemaining: Int) {
        guard let healthUrl = URL(string: "http://127.0.0.1:\(port)/api/health") else { return }
        var req = URLRequest(url: healthUrl)
        req.timeoutInterval = 0.5
        req.setValue(sessionToken, forHTTPHeaderField: "X-Rhenium-Token")
        URLSession.shared.dataTask(with: req) { [weak self] _, resp, _ in
            guard let self = self else { return }
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                DispatchQueue.main.async {
                    if let target = URL(string: "http://127.0.0.1:\(self.port)/") {
                        self.webView.load(URLRequest(url: target))
                    }
                }
                return
            }
            if attemptsRemaining > 0 {
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) {
                    self.waitForHealthAndLoad(attemptsRemaining: attemptsRemaining - 1)
                }
            } else {
                DispatchQueue.main.async {
                    self.showAlert("RHENIUM backend did not become healthy in time.")
                }
            }
        }.resume()
    }

    private func showAlert(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "RHENIUM v1.0"
        alert.informativeText = message
        alert.runModal()
    }

    @objc private func reloadCockpit(_ sender: Any?) {
        webView.reload()
    }

    private func buildMainMenu() {
        let mainMenu = NSMenu()
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(NSMenuItem(title: "Reload", action: #selector(reloadCockpit(_:)), keyEquivalent: "r"))
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(NSMenuItem(title: "Quit RHENIUM", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        appItem.submenu = appMenu

        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(NSMenuItem(title: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x"))
        editMenu.addItem(NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"))
        editMenu.addItem(NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v"))
        editMenu.addItem(NSMenuItem(title: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"))
        editItem.submenu = editMenu
        NSApp.mainMenu = mainMenu
    }

    private func appSupportRheniumRoot() -> URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSupport.appendingPathComponent("Rhenium", isDirectory: true)
    }

    private func stagingDirectoryURL() -> URL {
        let dir = appSupportRheniumRoot().appendingPathComponent("staging", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func resolveManagedSourceURL(_ rawPath: String) -> URL? {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed.contains("\0") || trimmed.contains("..") {
            return nil
        }
        let rootURL = appSupportRheniumRoot().resolvingSymlinksInPath()
        let rootPath = rootURL.path
        let candidate: URL
        if trimmed.hasPrefix("/") {
            candidate = URL(fileURLWithPath: trimmed).resolvingSymlinksInPath()
        } else {
            candidate = rootURL.appendingPathComponent(trimmed).resolvingSymlinksInPath()
        }
        let candPath = candidate.path
        guard candPath.hasPrefix(rootPath + "/"),
              FileManager.default.fileExists(atPath: candPath) else {
            return nil
        }
        return candidate
    }

    private func openNativeSavePanel(sourcePath: String, suggestedName: String) {
        guard let srcURL = resolveManagedSourceURL(sourcePath) else {
            let errJS = "window.dispatchEvent(new CustomEvent('rhenium:file-saved', { detail: { ok: false, error: 'Invalid managed source path.' } }));"
            DispatchQueue.main.async { self.webView.evaluateJavaScript(errJS, completionHandler: nil) }
            return
        }
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            let panel = NSSavePanel()
            panel.canCreateDirectories = true
            panel.nameFieldStringValue = suggestedName.isEmpty ? srcURL.lastPathComponent : suggestedName
            panel.beginSheetModal(for: self.window) { response in
                guard response == .OK, let destURL = panel.url else { return }
                var payload: [String: Any] = ["ok": false, "dest_path": destURL.path]
                do {
                    if FileManager.default.fileExists(atPath: destURL.path) {
                        try FileManager.default.removeItem(at: destURL)
                    }
                    try FileManager.default.copyItem(at: srcURL, to: destURL)
                    payload = ["ok": true, "dest_path": destURL.path, "filename": destURL.lastPathComponent]
                } catch {
                    payload = ["ok": false, "error": error.localizedDescription]
                }
                if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
                   let jsonStr = String(data: data, encoding: .utf8) {
                    let js = "window.dispatchEvent(new CustomEvent('rhenium:file-saved', { detail: \(jsonStr) }));"
                    self.webView.evaluateJavaScript(js, completionHandler: nil)
                }
            }
        }
    }

    private func sanitizeFilename(_ name: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        let cleaned = name.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" }
        let out = String(cleaned).trimmingCharacters(in: CharacterSet(charactersIn: "."))
        return out.isEmpty ? "file" : String(out.prefix(100))
    }

    private func stagePickedURLs(_ urls: [URL]) -> [[String: Any]] {
        let stageDir = stagingDirectoryURL()
        var staged: [[String: Any]] = []
        for url in urls {
            let safeName = sanitizeFilename(url.lastPathComponent)
            let stagedId = "\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))_\(safeName)"
            let dest = stageDir.appendingPathComponent(stagedId)
            do {
                try FileManager.default.copyItem(at: url, to: dest)
                let attrs = try FileManager.default.attributesOfItem(atPath: dest.path)
                let sizeBytes = (attrs[.size] as? NSNumber)?.int64Value ?? 0
                let uti = UTType(filenameExtension: url.pathExtension)
                let mime = uti?.preferredMIMEType ?? "application/octet-stream"
                staged.append([
                    "staged_id": stagedId,
                    "filename": url.lastPathComponent,
                    "size_bytes": sizeBytes,
                    "mime_type": mime,
                ])
            } catch {
                continue
            }
        }
        return staged
    }

    private func openNativeFilePicker(multiple: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            let panel = NSOpenPanel()
            panel.canChooseFiles = true
            panel.canChooseDirectories = false
            panel.allowsMultipleSelection = multiple
            panel.resolvesAliases = true
            panel.beginSheetModal(for: self.window) { response in
                guard response == .OK, !panel.urls.isEmpty else { return }
                let staged = self.stagePickedURLs(panel.urls)
                guard !staged.isEmpty,
                      let data = try? JSONSerialization.data(withJSONObject: staged, options: []),
                      let jsonStr = String(data: data, encoding: .utf8) else { return }
                let js = "window.dispatchEvent(new CustomEvent('rhenium:files-staged', { detail: \(jsonStr) }));"
                self.webView.evaluateJavaScript(js, completionHandler: nil)
            }
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == (nativeBridgeName as String),
              let body = message.body as? [String: Any],
              let action = body["action"] as? String else { return }
        if action == "pick_files" {
            let multiple = (body["multiple"] as? Bool) ?? true
            openNativeFilePicker(multiple: multiple)
        } else if action == "\(saveFileActionLiteral)", let sourcePath = body["source_path"] as? String {
            let suggestedName = (body["suggested_name"] as? String) ?? ""
            openNativeSavePanel(sourcePath: sourcePath, suggestedName: suggestedName)
        }
    }

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.beginSheetModal(for: window) { response in
            completionHandler(response == .OK ? panel.urls : nil)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let proc = backendProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
    }
}

let app = NSApplication.shared
let delegate = RheniumAppDelegate()
app.delegate = delegate
app.run()
