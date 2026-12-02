import { useEffect } from "react";
import { motion } from "framer-motion";
import { t } from "./i18n";
import { useStore } from "./store";
import { Sidebar } from "./components/Sidebar";
import { Header } from "./components/Header";
import { ChatStream } from "./components/ChatStream";
import { PromptComposer } from "./components/PromptComposer";
import { ContextPanel } from "./components/ContextPanel";
import { ProjectsView } from "./components/ProjectsView";
import { LibraryView } from "./components/LibraryView";
import { CustomizeView } from "./components/CustomizeView";
import { SettingsModal } from "./components/SettingsModal";
import { CommandSearch } from "./components/CommandSearch";
import { ShortcutsModal } from "./components/ShortcutsModal";

export default function App() {
  const {
    lang,
    activeNav,
    messages,
    incognitoMode,
    bootstrap,
    newChat,
    setSearchOpen,
    setShortcutsOpen,
    openSettings,
    stopStreaming,
    sendMessage,
    setActiveNav,
  } = useStore();

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  // Bridge for macOS Quick Companion NSPanel
  useEffect(() => {
    window.__rheniumQuickAsk = (prompt: string) => {
      const text = prompt.trim();
      if (!text) return;
      setActiveNav("chats");
      void sendMessage(text);
    };
    return () => {
      delete window.__rheniumQuickAsk;
    };
  }, [sendMessage, setActiveNav]);

  // Global keyboard shortcuts (⌘N, ⌘K, ⌘., ⌘/, ⌘,)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey)) return;
      const key = e.key.toLowerCase();
      if (key === "n") {
        e.preventDefault();
        newChat(false);
      } else if (key === "k") {
        e.preventDefault();
        setSearchOpen(true);
      } else if (key === ".") {
        e.preventDefault();
        stopStreaming();
      } else if (key === "/") {
        e.preventDefault();
        setShortcutsOpen(true);
      } else if (key === ",") {
        e.preventDefault();
        openSettings("general");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [newChat, setSearchOpen, setShortcutsOpen, openSettings, stopStreaming]);

  const isNewChatScreen = activeNav === "chats" && messages.length === 0;

  return (
    <div className="h-full w-full flex overflow-hidden bg-[var(--bg)] text-[var(--text)]">
      <Sidebar />

      <div className="flex-1 flex flex-col min-w-0 h-full">
        <Header />

        <div className="flex-1 flex min-h-0 overflow-hidden">
          {activeNav === "chats" && (
            <main className="flex-1 flex flex-col min-w-0 h-full">
              {isNewChatScreen ? (
                /* Serene Centered New-Chat Screen (Claude / ChatGPT craft — ZERO promo cards) */
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.2 }}
                  className="flex-1 flex flex-col items-center justify-center px-4 pb-12"
                >
                  <div className="flex flex-col items-center gap-3 mb-7">
                    <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--primary)] text-[var(--primary-fg)] text-[15px] font-semibold tracking-tight">
                      Re
                    </span>
                    <h2 className="text-[24px] font-medium tracking-tight text-[var(--text)] m-0 text-center">
                      {t(lang, "greeting")}
                    </h2>
                    {incognitoMode && (
                      <p className="text-[12.5px] text-[var(--text-muted)] m-0">
                        {t(lang, "incognitoHint")}
                      </p>
                    )}
                  </div>
                  <PromptComposer centered />
                </motion.div>
              ) : (
                <>
                  <ChatStream />
                  <div className="shrink-0 px-4 sm:px-6 pb-4 pt-2 bg-[var(--bg)]">
                    <PromptComposer />
                  </div>
                </>
              )}
            </main>
          )}

          {activeNav === "projects" && <ProjectsView />}
          {activeNav === "library" && <LibraryView />}
          {activeNav === "customize" && <CustomizeView />}

          {/* Organic contextual side panel — opens ONLY on artifact, Thought Map, or Video */}
          <ContextPanel />
        </div>
      </div>

      <SettingsModal />
      <CommandSearch />
      <ShortcutsModal />
    </div>
  );
}
