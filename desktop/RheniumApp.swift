import Cocoa
import Security
import WebKit

final class RheniumAppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var backendProcess: Process?
    private let port: Int = 8420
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
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "RHENIUM v1.0"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(calibratedRed: 0.024, green: 0.035, blue: 0.059, alpha: 1.0)
        window.center()

        let cfg = WKWebViewConfiguration()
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
        proc.arguments = ["-m", "rhenium_stack.cockpit_server", "--host", "127.0.0.1", "--port", "\(port)"]
        proc.currentDirectoryURL = URL(fileURLWithPath: root)

        var env = ProcessInfo.processInfo.environment
        env["RHENIUM_COCKPIT_TOKEN"] = sessionToken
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
        guard let healthUrl = URL(string: "http://127.0.0.1:\(port)/health") else { return }
        var req = URLRequest(url: healthUrl)
        req.timeoutInterval = 0.5
        URLSession.shared.dataTask(with: req) { [weak self] _, resp, _ in
            guard let self = self else { return }
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                DispatchQueue.main.async {
                    if let target = URL(string: "http://127.0.0.1:\(self.port)/#token=\(self.sessionToken)") {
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
        appMenu.addItem(NSMenuItem(title: "Reload Cockpit", action: #selector(reloadCockpit(_:)), keyEquivalent: "r"))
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
