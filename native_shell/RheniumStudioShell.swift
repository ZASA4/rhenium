import AppKit
import Foundation
import WebKit

final class QuickAskPanel: NSPanel, NSTextFieldDelegate {
    private let inputField = NSTextField()
    private let onSubmit: (String) -> Void

    init(onSubmit: @escaping (String) -> Void) {
        self.onSubmit = onSubmit
        let rect = NSRect(x: 0, y: 0, width: 560, height: 64)
        super.init(
            contentRect: rect,
            styleMask: [.titled, .nonactivatingPanel, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        self.titleVisibility = .hidden
        self.titlebarAppearsTransparent = true
        self.isFloatingPanel = true
        self.level = .floating
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        self.isMovableByWindowBackground = true
        self.backgroundColor = .clear
        self.isOpaque = false
        self.hasShadow = true

        let visual = NSVisualEffectView(frame: rect)
        visual.material = .hudWindow
        visual.state = .active
        visual.wantsLayer = true
        visual.layer?.cornerRadius = 16
        visual.layer?.masksToBounds = true
        visual.autoresizingMask = [.width, .height]

        let badge = NSTextField(labelWithString: "Re")
        badge.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        badge.alignment = .center
        badge.textColor = .white
        badge.wantsLayer = true
        badge.layer?.backgroundColor = NSColor(calibratedRed: 0.06, green: 0.07, blue: 0.08, alpha: 1.0).cgColor
        badge.layer?.cornerRadius = 7
        badge.frame = NSRect(x: 16, y: 18, width: 28, height: 28)

        inputField.placeholderString = "Ask RHENIUM v1.0 anything… (Enter to send, Esc to close)"
        inputField.isBordered = false
        inputField.drawsBackground = false
        inputField.focusRingType = .none
        inputField.font = NSFont.systemFont(ofSize: 15, weight: .regular)
        inputField.frame = NSRect(x: 56, y: 19, width: 488, height: 26)
        inputField.delegate = self

        visual.addSubview(badge)
        visual.addSubview(inputField)
        self.contentView = visual
    }

    override var canBecomeKey: Bool { true }

    func showCentered() {
        if let screen = NSScreen.main {
            let f = screen.visibleFrame
            let x = f.midX - frame.width / 2
            let y = f.midY + f.height * 0.14
            setFrameOrigin(NSPoint(x: x, y: y))
        } else {
            center()
        }
        inputField.stringValue = ""
        makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        makeFirstResponder(inputField)
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.insertNewline(_:)) {
            let text = inputField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            orderOut(nil)
            if !text.isEmpty {
                onSubmit(text)
            }
            return true
        }
        if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
            orderOut(nil)
            return true
        }
        return false
    }
}

final class RheniumAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var statusItem: NSStatusItem!
    private var quickPanel: QuickAskPanel!
    private var globalMonitor: Any?
    private var localMonitor: Any?

    private let targetURL: URL
    private let sessionToken: String

    override init() {
        let env = ProcessInfo.processInfo.environment
        let raw = env["RHENIUM_URL"] ?? "http://127.0.0.1:8765"
        self.targetURL = URL(string: raw) ?? URL(string: "http://127.0.0.1:8765")!
        self.sessionToken = env["RHENIUM_SESSION_TOKEN"] ?? env["RHENIUM_TOKEN"] ?? ""
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let config = WKWebViewConfiguration()
        config.mediaTypesRequiringUserActionForPlayback = []

        // Initial fallback before window layout; refined immediately via standardWindowButton(.closeButton)
        let isRTL = NSApp.userInterfaceLayoutDirection == .rightToLeft
        let tlLeft = isRTL ? "0px" : "92px"
        let tlRight = isRTL ? "92px" : "0px"
        let tokenJSON = Self.jsonEscape(sessionToken)

        let bootstrapJS = """
        window.__RHENIUM_NATIVE_SHELL__ = true;
        window.__RHENIUM_TOKEN__ = \(tokenJSON);
        document.documentElement.dataset.nativeShell = 'true';
        document.documentElement.dataset.macosFullscreen = 'false';
        document.documentElement.style.setProperty('--macos-tl-left', '\(tlLeft)');
        document.documentElement.style.setProperty('--macos-tl-right', '\(tlRight)');
        """
        let shellScript = WKUserScript(
            source: bootstrapJS,
            injectionTime: .atDocumentStart,
            forMainFrameOnly: true
        )
        config.userContentController.addUserScript(shellScript)

        webView = WKWebView(frame: .zero, configuration: config)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = false
        webView.setValue(false, forKey: "drawsBackground")

        let frame = NSRect(x: 0, y: 0, width: 1440, height: 900)
        window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.delegate = self
        window.title = "RHENIUM v1.0"
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.isMovableByWindowBackground = true
        window.backgroundColor = NSColor.white
        window.minSize = NSSize(width: 1080, height: 700)
        window.contentView = webView
        window.center()
        window.makeKeyAndOrderFront(nil)
        syncTrafficLightInsets()

        quickPanel = QuickAskPanel { [weak self] prompt in
            self?.dispatchQuickAsk(prompt)
        }

        setupMenu()
        setupStatusBar()
        setupQuickAskHotkey()
        loadWithRetry(attempts: 12)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func computeTrafficLightInsets() -> (left: String, right: String, fullScreen: Bool) {
        guard let window = self.window else {
            let isRTL = NSApp.userInterfaceLayoutDirection == .rightToLeft
            return (isRTL ? "0px" : "92px", isRTL ? "92px" : "0px", false)
        }
        if window.styleMask.contains(.fullScreen) {
            return ("0px", "0px", true)
        }
        let winWidth = max(window.frame.width, 1.0)
        if let closeBtn = window.standardWindowButton(.closeButton) {
            let rectInWindow = closeBtn.convert(closeBtn.bounds, to: nil)
            if rectInWindow.width > 0 && winWidth > 120 {
                if rectInWindow.midX > winWidth * 0.5 {
                    return ("0px", "92px", false)
                } else {
                    return ("92px", "0px", false)
                }
            }
        }
        let isRTL = window.windowTitlebarLayoutDirection == .rightToLeft
            || NSApp.userInterfaceLayoutDirection == .rightToLeft
        return (isRTL ? "0px" : "92px", isRTL ? "92px" : "0px", false)
    }

    private func syncTrafficLightInsets() {
        guard webView != nil else { return }
        let insets = computeTrafficLightInsets()
        let fsFlag = insets.fullScreen ? "true" : "false"
        let js = """
        document.documentElement.dataset.macosFullscreen = '\(fsFlag)';
        document.documentElement.style.setProperty('--macos-tl-left', '\(insets.left)');
        document.documentElement.style.setProperty('--macos-tl-right', '\(insets.right)');
        """
        webView.evaluateJavaScript(js, completionHandler: nil)
    }

    func windowDidBecomeKey(_ notification: Notification) {
        syncTrafficLightInsets()
    }

    func windowDidResize(_ notification: Notification) {
        syncTrafficLightInsets()
    }

    func windowDidEnterFullScreen(_ notification: Notification) {
        syncTrafficLightInsets()
    }

    func windowDidExitFullScreen(_ notification: Notification) {
        syncTrafficLightInsets()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        syncTrafficLightInsets()
    }

    private static func jsonEscape(_ value: String) -> String {
        if let data = try? JSONEncoder().encode(value),
           let str = String(data: data, encoding: .utf8) {
            return str
        }
        return "\"\""
    }

    private func dispatchQuickAsk(_ prompt: String) {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        let js = "window.__rheniumQuickAsk && window.__rheniumQuickAsk(\(Self.jsonEscape(prompt)));"
        webView.evaluateJavaScript(js, completionHandler: nil)
    }

    private func setupStatusBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            btn.title = "Re"
            btn.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
            btn.toolTip = "RHENIUM v1.0"
        }
        let menu = NSMenu()
        let quickItem = NSMenuItem(title: "Quick Ask (⌥Space)", action: #selector(toggleQuickAsk), keyEquivalent: "")
        quickItem.target = self
        menu.addItem(quickItem)

        let showItem = NSMenuItem(title: "Show RHENIUM v1.0", action: #selector(showMainWindow), keyEquivalent: "")
        showItem.target = self
        menu.addItem(showItem)

        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit RHENIUM v1.0", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        statusItem.menu = menu
    }

    private func setupQuickAskHotkey() {
        let isOptionSpace: (NSEvent) -> Bool = { event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            return flags == .option && event.keyCode == 49
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if isOptionSpace(event) {
                self?.toggleQuickAsk()
                return nil
            }
            return event
        }
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if isOptionSpace(event) {
                DispatchQueue.main.async {
                    self?.toggleQuickAsk()
                }
            }
        }
    }

    @objc private func toggleQuickAsk() {
        if quickPanel.isVisible {
            quickPanel.orderOut(nil)
        } else {
            quickPanel.showCentered()
        }
    }

    @objc private func showMainWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func loadWithRetry(attempts: Int) {
        var req = URLRequest(url: targetURL)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        webView.load(req)
        if attempts > 1 {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
                guard let self else { return }
                if self.webView.url == nil {
                    self.loadWithRetry(attempts: attempts - 1)
                }
            }
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.75) { [weak self] in
            guard let self else { return }
            self.webView.load(URLRequest(url: self.targetURL))
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, preferences: WKWebpagePreferences, decisionHandler: @escaping (WKNavigationActionPolicy, WKWebpagePreferences) -> Void) {
        if navigationAction.shouldPerformDownload {
            decisionHandler(.download, preferences)
            return
        }
        decisionHandler(.allow, preferences)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String, completionHandler: @escaping (URL?) -> Void) {
        let downloadsDir = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
        let safeName = URL(fileURLWithPath: suggestedFilename).lastPathComponent
        let dest = downloadsDir?.appendingPathComponent(safeName)
        completionHandler(dest)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    private func setupMenu() {
        let mainMenu = NSMenu()
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quick Ask", action: #selector(toggleQuickAsk), keyEquivalent: " ")
        appMenu.addItem(withTitle: "Reload RHENIUM v1.0", action: #selector(reloadPage), keyEquivalent: "r")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit RHENIUM v1.0", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu

        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu

        NSApp.mainMenu = mainMenu
    }

    @objc private func reloadPage() {
        webView.reload()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            window.makeKeyAndOrderFront(nil)
        }
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let g = globalMonitor { NSEvent.removeMonitor(g) }
        if let l = localMonitor { NSEvent.removeMonitor(l) }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = RheniumAppDelegate()
app.delegate = delegate
app.run()
