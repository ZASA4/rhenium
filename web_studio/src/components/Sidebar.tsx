import * as Collapsible from "@radix-ui/react-collapsible";
import {
  Brain,
  CaretDown,
  ChatCircleText,
  Code,
  Cpu,
  FilmStrip,
  Flask,
  GearSix,
  GitDiff,
  Globe,
  Graph,
  MagnifyingGlass,
  Moon,
  PencilSimple,
  Plus,
  Pulse,
  PushPin,
  ShieldCheck,
  SidebarSimple,
  Sun,
  Trash,
} from "@phosphor-icons/react";
import { useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ConversationSummary, ForensicLabId, MainView } from "../types";

function groupConversations(items: ConversationSummary[]) {
  const now = Date.now() / 1000;
  const dayAgo = now - 86400;
  const weekAgo = now - 7 * 86400;
  const today: ConversationSummary[] = [];
  const last7: ConversationSummary[] = [];
  const prev: ConversationSummary[] = [];

  for (const c of items) {
    if (c.updated_at >= dayAgo) today.push(c);
    else if (c.updated_at >= weekAgo) last7.push(c);
    else prev.push(c);
  }
  return { today, last7, prev };
}

export function Sidebar() {
  const {
    lang,
    setLang,
    theme,
    setTheme,
    sidebarOpen,
    setSidebarOpen,
    mainView,
    setMainView,
    conversations,
    activeConversationId,
    newChat,
    loadConversation,
    renameConversation,
    togglePinConversation,
    deleteConversation,
    openLab,
    telemetry,
    setSettingsOpen,
    setSearchOpen,
  } = useRheniumStore();

  const copy = t(lang);
  const [labsOpen, setLabsOpen] = useState(true);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");

  if (!sidebarOpen) return null;

  const grouped = groupConversations(conversations);

  const navItems: { id: MainView; label: string; icon: typeof ChatCircleText }[] = [
    { id: "chat", label: copy.chats, icon: ChatCircleText },
    { id: "vault", label: copy.mediaVault, icon: FilmStrip },
    { id: "skills", label: copy.skillsMemory, icon: Brain },
    { id: "self-edit", label: copy.selfEditMap, icon: Graph },
    { id: "benchmarks", label: copy.coreBenchmarks, icon: Cpu },
  ];

  const labItems: { id: ForensicLabId; label: string; icon: typeof Flask }[] = [
    { id: "repo-xray", label: copy.labRepoXray, icon: Flask },
    { id: "privacy-audit", label: copy.labPrivacyAudit, icon: ShieldCheck },
    { id: "agent-autopsy", label: copy.labAgentAutopsy, icon: Pulse },
    { id: "prompt-compiler", label: copy.labPromptCompiler, icon: Code },
    { id: "model-diff", label: copy.labModelDiff, icon: GitDiff },
  ];

  const renderGroup = (label: string, items: ConversationSummary[]) => {
    if (items.length === 0) return null;
    return (
      <div className="mb-2.5">
        <div
          className="px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wider"
          style={{ color: "var(--text-muted)" }}
        >
          {label}
        </div>
        <div className="space-y-0.5">
          {items.map((c) => {
            const active = mainView === "chat" && c.id === activeConversationId;
            return (
              <div
                key={c.id}
                className="group rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-1 text-xs cursor-pointer transition-colors"
                style={{
                  backgroundColor: active ? "var(--secondary)" : "transparent",
                  color: "var(--text)",
                }}
                onClick={() => {
                  if (renamingId !== c.id) void loadConversation(c.id);
                }}
              >
                {renamingId === c.id ? (
                  <input
                    autoFocus
                    dir="auto"
                    value={renameText}
                    onChange={(e) => setRenameText(e.target.value)}
                    onBlur={() => {
                      if (renameText.trim()) void renameConversation(c.id, renameText.trim());
                      setRenamingId(null);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        if (renameText.trim()) void renameConversation(c.id, renameText.trim());
                        setRenamingId(null);
                      } else if (e.key === "Escape") {
                        setRenamingId(null);
                      }
                    }}
                    className="w-full text-xs px-1.5 py-0.5 rounded border bg-transparent outline-none"
                    style={{ borderColor: "var(--border-strong)" }}
                    onClick={(e) => e.stopPropagation()}
                  />
                ) : (
                  <div className="flex items-center gap-1.5 min-w-0 flex-1">
                    {c.pinned ? <PushPin size={11} weight="fill" className="shrink-0 opacity-70" /> : null}
                    <span dir="auto" className="truncate bidi-auto">
                      {c.title}
                    </span>
                  </div>
                )}

                <div className="hidden group-hover:flex items-center gap-0.5 shrink-0">
                  <button
                    type="button"
                    title={c.pinned ? copy.unpin : copy.pin}
                    onClick={(e) => {
                      e.stopPropagation();
                      void togglePinConversation(c.id);
                    }}
                    className="p-1 rounded hover:opacity-70"
                  >
                    <PushPin size={11} weight={c.pinned ? "fill" : "regular"} />
                  </button>
                  <button
                    type="button"
                    title={copy.rename}
                    onClick={(e) => {
                      e.stopPropagation();
                      setRenamingId(c.id);
                      setRenameText(c.title);
                    }}
                    className="p-1 rounded hover:opacity-70"
                  >
                    <PencilSimple size={11} />
                  </button>
                  <button
                    type="button"
                    title={copy.delete}
                    onClick={(e) => {
                      e.stopPropagation();
                      void deleteConversation(c.id);
                    }}
                    className="p-1 rounded hover:opacity-70"
                  >
                    <Trash size={11} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <aside
      className="w-[264px] shrink-0 h-full border-e flex flex-col select-none"
      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
    >
      {/* Top Brand + Collapse (traffic-light safe in frameless macOS shell) */}
      <div
        className="h-[52px] px-3 native-traffic-safe flex items-center justify-between border-b"
        style={{ borderColor: "var(--border-hairline)" }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <div
            className="h-6 w-6 rounded-md flex items-center justify-center text-xs font-bold tracking-tight shrink-0"
            style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
          >
            Re
          </div>
          <span className="font-semibold text-sm tracking-tight truncate">{copy.brand}</span>
        </div>
        <button
          type="button"
          onClick={() => setSidebarOpen(false)}
          className="h-7 w-7 rounded-md flex items-center justify-center hover:opacity-75 shrink-0"
          style={{ color: "var(--text-muted)" }}
        >
          <SidebarSimple size={16} />
        </button>
      </div>

      {/* Prominent + New Chat & Cmd+K Search */}
      <div className="p-2.5 space-y-2">
        <button
          type="button"
          onClick={newChat}
          className="w-full h-9 rounded-lg px-3 flex items-center justify-center gap-2 text-sm font-medium transition-opacity hover:opacity-90"
          style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
        >
          <Plus size={15} weight="bold" />
          <span>{copy.newChat}</span>
        </button>

        <button
          type="button"
          onClick={() => setSearchOpen(true)}
          className="w-full h-8 rounded-lg px-2.5 flex items-center justify-between text-xs border transition-colors"
          style={{
            backgroundColor: "var(--bg)",
            borderColor: "var(--border-hairline)",
            color: "var(--text-muted)",
          }}
        >
          <span className="flex items-center gap-1.5">
            <MagnifyingGlass size={13} />
            {copy.searchPlaceholder}
          </span>
          <kbd className="font-mono text-[10px] px-1 py-0.5 rounded" style={{ backgroundColor: "var(--secondary)" }}>
            ⌘K
          </kbd>
        </button>
      </div>

      {/* Full-Label Vertical Navigation (ZERO truncation!) */}
      <nav className="px-2 space-y-0.5 pb-2 border-b" style={{ borderColor: "var(--border-hairline)" }}>
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = mainView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setMainView(item.id)}
              className="w-full text-start px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-xs font-medium transition-colors"
              style={{
                backgroundColor: active ? "var(--secondary)" : "transparent",
                color: active ? "var(--text)" : "var(--text-muted)",
              }}
            >
              <Icon size={15} weight={active ? "fill" : "regular"} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Scrollable Chat History + Collapsible Engineering Labs */}
      <div className="flex-1 overflow-y-auto px-2 py-2">
        {conversations.length === 0 ? (
          <div className="px-3 py-4 text-center text-xs" style={{ color: "var(--text-muted)" }}>
            {copy.noChatsYet}
          </div>
        ) : (
          <>
            {renderGroup(copy.today, grouped.today)}
            {renderGroup(copy.last7Days, grouped.last7)}
            {renderGroup(copy.previousProjects, grouped.prev)}
          </>
        )}

        <Collapsible.Root
          open={labsOpen}
          onOpenChange={setLabsOpen}
          className="mt-2 pt-2 border-t"
          style={{ borderColor: "var(--border-hairline)" }}
        >
          <Collapsible.Trigger
            className="w-full px-2.5 py-1.5 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-muted)" }}
          >
            <span className="flex items-center gap-1.5">
              <Flask size={12} />
              {copy.engineeringLabs}
            </span>
            <CaretDown size={12} className={`transition-transform ${labsOpen ? "rotate-0" : "-rotate-90"}`} />
          </Collapsible.Trigger>
          <Collapsible.Content className="space-y-0.5 mt-1">
            {labItems.map((lab) => {
              const Icon = lab.icon;
              return (
                <button
                  key={lab.id}
                  type="button"
                  onClick={() => openLab(lab.id)}
                  className="w-full text-start px-2.5 py-1.5 rounded-lg flex items-center gap-2 text-xs transition-colors hover:bg-[var(--secondary)]"
                  style={{ color: "var(--text)" }}
                >
                  <Icon size={14} style={{ color: "var(--accent)" }} />
                  <span>{lab.label}</span>
                </button>
              );
            })}
          </Collapsible.Content>
        </Collapsible.Root>
      </div>

      {/* Footer */}
      <div className="p-2.5 border-t space-y-2" style={{ borderColor: "var(--border-hairline)" }}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <div
              className="h-7 w-7 rounded-full flex items-center justify-center text-[11px] font-semibold shrink-0"
              style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
            >
              ZA
            </div>
            <div className="min-w-0">
              <div className="text-xs font-medium truncate">Zaid Al-Hashimi</div>
              <div className="text-[10px] font-mono truncate" style={{ color: "var(--text-muted)" }}>
                {telemetry
                  ? `M3 Pro · ${telemetry.ram_used_gb}/${telemetry.ram_total_gb} GB`
                  : "Apple Silicon M3 Pro"}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="h-7 w-7 rounded-lg flex items-center justify-center hover:opacity-80 shrink-0"
            style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
            title={copy.settings}
          >
            <GearSix size={15} />
          </button>
        </div>

        <div className="flex items-center justify-between gap-1.5">
          <button
            type="button"
            onClick={() => setLang(lang === "en" ? "ar" : "en")}
            className="flex-1 h-7 rounded-lg text-[11px] font-medium flex items-center justify-center gap-1.5 border"
            style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)", color: "var(--text)" }}
          >
            <Globe size={13} />
            <span>{lang === "en" ? "EN / عربي" : "عربي / EN"}</span>
          </button>

          <button
            type="button"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            className="h-7 px-2.5 rounded-lg text-[11px] font-medium flex items-center gap-1 border"
            style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)", color: "var(--text)" }}
          >
            {theme === "light" ? <Moon size={13} /> : <Sun size={13} />}
            <span>{theme === "light" ? "Dark" : "Light"}</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
