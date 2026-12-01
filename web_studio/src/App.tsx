import { AnimatePresence } from "framer-motion";
import { useEffect } from "react";
import { ChatStream } from "./components/ChatStream";
import { CommandSearch } from "./components/CommandSearch";
import { CoreBenchmarksView } from "./components/CoreBenchmarksView";
import { Header } from "./components/Header";
import { MediaVaultView } from "./components/MediaVaultView";
import { PromptDock } from "./components/PromptDock";
import { RightCanvas } from "./components/RightCanvas";
import { SelfEditMapView } from "./components/SelfEditMapView";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { SkillsMemoryView } from "./components/SkillsMemoryView";
import { useRheniumStore } from "./store";

export function App() {
  const init = useRheniumStore((s) => s.init);
  const refreshTelemetry = useRheniumStore((s) => s.refreshTelemetry);
  const mainView = useRheniumStore((s) => s.mainView);

  useEffect(() => {
    void init();
    const timer = window.setInterval(() => {
      void refreshTelemetry();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [init, refreshTelemetry]);

  return (
    <div className="h-screen w-screen flex overflow-hidden" style={{ backgroundColor: "var(--bg)", color: "var(--text)" }}>
      <Sidebar />

      <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
        <Header />

        <div className="flex-1 min-h-0 flex overflow-hidden">
          <main className="relative flex-1 min-w-0 flex flex-col overflow-hidden">
            {mainView === "chat" && (
              <>
                <ChatStream />
                <PromptDock />
              </>
            )}
            {mainView === "vault" && <MediaVaultView />}
            {mainView === "skills" && <SkillsMemoryView />}
            {mainView === "self-edit" && <SelfEditMapView />}
            {mainView === "benchmarks" && <CoreBenchmarksView />}
          </main>

          <AnimatePresence>
            <RightCanvas />
          </AnimatePresence>
        </div>
      </div>

      <SettingsModal />
      <CommandSearch />
    </div>
  );
}
export default App;
