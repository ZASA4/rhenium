import { useEffect, useMemo } from "react";
import {
  ChatCircleText,
  FolderSimple,
  GearSix,
  Images,
  MagnifyingGlass,
  Moon,
  Plus,
  PushPin,
  SlidersHorizontal,
  Sun,
  Trash,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";
import type { ConversationSummary, NavSection } from "../types";

function groupByDate(list: ConversationSummary[]) {
  const now = Date.now() / 1000;
  const day = 86400;
  const today: ConversationSummary[] = [];
  const week: ConversationSummary[] = [];
  const older: ConversationSummary[] = [];

  for (const c of list) {
    const age = now - c.updated_at;
    if (age < day) today.push(c);
    else if (age < day * 7) week.push(c);
    else older.push(c);
  }
  return { today, week, older };
}

export function Sidebar() {
  const {
    lang,
    theme,
    sidebarOpen,
    activeNav,
    conversations,
    activeConversationId,
    setActiveNav,
    newChat,
    selectConversation,
    deleteConversation,
    togglePinConversation,
    setSearchOpen,
    toggleTheme,
    toggleLang,
    openSettings,
    telemetry,
    refreshTelemetry,
    freeSystemRam,
  } = useStore();

  useEffect(() => {
    void refreshTelemetry();
    const id = window.setInterval(() => {
      void refreshTelemetry();
    }, 8000);
    return () => window.clearInterval(id);
  }, [refreshTelemetry]);

  const grouped = useMemo(() => groupByDate(conversations), [conversations]);

  if (!sidebarOpen) return null;

  const navItems: { id: NavSection; label: string; icon: typeof ChatCircleText }[] = [
    { id: "chats", label: t(lang, "chats"), icon: ChatCircleText },
    { id: "projects", label: t(lang, "projects"), icon: FolderSimple },
    { id: "library", label: t(lang, "library"), icon: Images },
    { id: "customize", label: t(lang, "customize"), icon: SlidersHorizontal },
  ];

  const renderGroup = (title: string, items: ConversationSummary[]) => {
    if (!items.length) return null;
    return (
      <div className="mb-4">
        <div className="px-2.5 pb-1.5 text-[11px] font-medium tracking-wide uppercase text-[var(--text-muted)]">
          {title}
        </div>
        <div className="space-y-0.5">
          {items.map((c) => {
            const active = activeNav === "chats" && activeConversationId === c.id;
            return (
              <div
                key={c.id}
                className={`group flex items-center justify-between rounded-lg px-2.5 py-1.5 text-[13.5px] transition-colors cursor-pointer ${
                  active
                    ? "bg-[var(--secondary)] text-[var(--text)] font-medium"
                    : "text-[var(--text)]/80 hover:bg-[var(--surface-subtle)]"
                }`}
                onClick={() => void selectConversation(c.id)}
              >
                <span className="truncate bidi-auto flex-1 text-start">{c.title}</span>
                <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity ms-1">
                  <button
                    type="button"
                    title={c.pinned ? t(lang, "unpin") : t(lang, "pin")}
                    onClick={(e) => {
                      e.stopPropagation();
                      void togglePinConversation(c.id);
                    }}
                    className={`p-1 rounded hover:bg-[var(--border-hairline)] ${
                      c.pinned ? "text-[var(--text)]" : "text-[var(--text-muted)]"
                    }`}
                  >
                    <PushPin size={13} weight={c.pinned ? "fill" : "regular"} />
                  </button>
                  <button
                    type="button"
                    title={t(lang, "delete")}
                    onClick={(e) => {
                      e.stopPropagation();
                      void deleteConversation(c.id);
                    }}
                    className="p-1 rounded text-[var(--text-muted)] hover:text-red-500 hover:bg-[var(--border-hairline)]"
                  >
                    <Trash size={13} />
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
    <aside className="w-[256px] shrink-0 h-full flex flex-col bg-[var(--surface-elevated)] border-e border-[var(--border-hairline)] select-none">
      {/* Top actions (respects native macOS traffic lights when inside native shell) */}
      <div className="macos-sidebar-top-safe px-3 pb-2 space-y-2">
        <div className="flex items-center justify-between px-1 pb-1">
          <div className="flex items-center gap-2">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-md bg-[var(--primary)] text-[var(--primary-fg)] text-[11px] font-semibold tracking-tight">
              Re
            </span>
            <span className="text-[13px] font-semibold tracking-tight">{t(lang, "appName")}</span>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => newChat(false)}
            className="flex-1 flex items-center justify-center gap-1.5 h-8 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[13px] font-medium hover:opacity-90 transition-opacity cursor-pointer"
          >
            <Plus size={15} weight="bold" />
            <span>{t(lang, "newChat")}</span>
          </button>
          <button
            type="button"
            onClick={() => setSearchOpen(true)}
            title={`${t(lang, "search")} (⌘K)`}
            className="h-8 w-8 flex items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)] transition-colors cursor-pointer"
          >
            <MagnifyingGlass size={15} />
          </button>
        </div>

        {/* 4 Serene Top-Level Items ONLY */}
        <nav className="pt-1 space-y-0.5" aria-label="Primary">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeNav === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveNav(item.id)}
                className={`w-full flex items-center gap-2.5 px-2.5 py-1.5 rounded-lg text-[13.5px] transition-colors cursor-pointer text-start ${
                  active
                    ? "bg-[var(--secondary)] text-[var(--text)] font-medium"
                    : "text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                }`}
              >
                <Icon size={16} weight={active ? "fill" : "regular"} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Time-grouped chat history */}
      <div className="flex-1 overflow-y-auto px-2.5 pt-2 pb-3">
        {renderGroup(t(lang, "today"), grouped.today)}
        {renderGroup(t(lang, "last7Days"), grouped.week)}
        {renderGroup(t(lang, "older"), grouped.older)}
      </div>

      {/* Compact Live Apple Silicon Telemetry HUD Card */}
      {telemetry && (
        <div className="mx-3 mb-2 px-2.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] text-[10.5px] font-mono tabular-nums text-[var(--text-muted)] space-y-1">
          <button
            type="button"
            onClick={() => openSettings("system")}
            title="Apple Silicon Telemetry & Diagnostics"
            className="w-full text-start hover:opacity-90 transition-opacity cursor-pointer space-y-0.5"
          >
            <div className="flex items-center justify-between gap-1.5 text-[var(--text)]">
              <span>
                {telemetry.app_rss_mb != null
                  ? `RSS ${Math.round(telemetry.app_rss_mb)}M`
                  : `RAM ${telemetry.ram_used_gb}/${telemetry.ram_total_gb}G`}
              </span>
              <span className="truncate">
                {telemetry.memory_pressure
                  ? telemetry.memory_pressure.charAt(0).toUpperCase() + telemetry.memory_pressure.slice(1)
                  : "Normal"}{" "}
                · {telemetry.thermal_state || "nominal"}
              </span>
            </div>
            <div className="flex items-center justify-between gap-1.5 opacity-80 truncate">
              <span className="truncate">
                {telemetry.active_metal_role
                  ? `Metal: ${telemetry.active_metal_role}`
                  : telemetry.resident_models?.[0]?.name || "Idle"}
              </span>
              {telemetry.last_tokens_per_sec ? (
                <span>{telemetry.last_tokens_per_sec} tok/s</span>
              ) : null}
            </div>
          </button>
          <div className="flex items-center justify-between gap-1.5 pt-0.5 border-t border-[var(--border-hairline)]">
            <span className="opacity-70">
              MPS {telemetry.mps_watermark_ratio != null ? `${Math.round(telemetry.mps_watermark_ratio * 100)}%` : "auto"}
            </span>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                void freeSystemRam(false);
              }}
              className="px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--text)] hover:opacity-85 cursor-pointer text-[10px] font-medium"
            >
              {lang === "ar" ? "تنظيف الرام" : "Free RAM"}
            </button>
          </div>
        </div>
      )}

      {/* Serene bottom profile row */}
      <div className="px-3 py-2.5 border-t border-[var(--border-hairline)] flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => openSettings("general")}
          className="flex items-center gap-2 min-w-0 flex-1 text-start rounded-lg px-1.5 py-1 hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
        >
          <span className="h-7 w-7 shrink-0 rounded-full bg-[var(--secondary)] border border-[var(--border-hairline)] flex items-center justify-center text-[11px] font-semibold">
            ZA
          </span>
          <span className="text-[12.5px] font-medium truncate">{t(lang, "userName")}</span>
        </button>

        <div className="flex items-center gap-0.5 shrink-0">
          <button
            type="button"
            onClick={toggleLang}
            title={t(lang, "language")}
            className="h-7 px-1.5 rounded-md text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
          >
            {lang === "en" ? "عربي" : "EN"}
          </button>
          <button
            type="button"
            onClick={toggleTheme}
            title={theme === "light" ? t(lang, "darkMode") : t(lang, "lightMode")}
            className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
          >
            {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
          </button>
          <button
            type="button"
            onClick={() => openSettings("general")}
            title={`${t(lang, "settings")} (⌘,)`}
            className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
          >
            <GearSix size={15} />
          </button>
        </div>
      </div>
    </aside>
  );
}
