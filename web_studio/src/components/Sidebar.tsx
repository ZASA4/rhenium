import * as Collapsible from "@radix-ui/react-collapsible";
import * as Switch from "@radix-ui/react-switch";
import {
  Brain,
  CaretDown,
  ChatCircleText,
  Code,
  DownloadSimple,
  FilmStrip,
  Flask,
  GearSix,
  Globe,
  Image as ImageIcon,
  MagnifyingGlass,
  Moon,
  PencilSimple,
  Play,
  Plus,
  PushPin,
  Repeat,
  ShieldWarning,
  SidebarSimple,
  Sun,
  Trash,
  GitDiff,
  Pulse,
} from "@phosphor-icons/react";
import { useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ConversationSummary, ForensicLabId } from "../types";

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
    sidebarTab,
    setSidebarTab,
    conversations,
    activeConversationId,
    newChat,
    loadConversation,
    renameConversation,
    togglePinConversation,
    deleteConversation,
    mediaVault,
    openVideoInCanvas,
    remixMedia,
    deleteMediaItem,
    skills,
    memory,
    saveSkill,
    deleteSkill,
    addMemoryEntry,
    deleteMemoryEntry,
    openLab,
    telemetry,
    setSettingsOpen,
    setSearchOpen,
  } = useRheniumStore();

  const copy = t(lang);
  const [labsOpen, setLabsOpen] = useState(true);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");

  // Skills & Memory creation form state
  const [newSkillName, setNewSkillName] = useState("");
  const [newSkillInst, setNewSkillInst] = useState("");
  const [newMemoryText, setNewMemoryText] = useState("");

  if (!sidebarOpen) return null;

  const grouped = groupConversations(conversations);

  const labItems: { id: ForensicLabId; label: string; icon: typeof Flask }[] = [
    { id: "agent-autopsy", label: copy.labAgentAutopsy, icon: Pulse },
    { id: "model-diff", label: copy.labModelDiff, icon: GitDiff },
    { id: "prompt-compiler", label: copy.labPromptCompiler, icon: Code },
    { id: "data-shadow", label: copy.labDataShadow, icon: ShieldWarning },
    { id: "repo-xray", label: copy.labRepoXray, icon: Flask },
  ];

  const renderGroup = (label: string, items: ConversationSummary[]) => {
    if (items.length === 0) return null;
    return (
      <div className="mb-3">
        <div
          className="px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wider"
          style={{ color: "var(--text-muted)" }}
        >
          {label}
        </div>
        <div className="space-y-0.5">
          {items.map((c) => {
            const active = c.id === activeConversationId;
            return (
              <div
                key={c.id}
                className="group rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-1 text-sm cursor-pointer transition-colors"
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
                    {c.pinned ? <PushPin size={12} weight="fill" className="shrink-0 opacity-70" /> : null}
                    <span className="truncate">{c.title}</span>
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
                    <PushPin size={12} weight={c.pinned ? "fill" : "regular"} />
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
                    <PencilSimple size={12} />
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
                    <Trash size={12} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  const handleExportVaultVideo = async (mediaId: string) => {
    const res = await fetch("/api/video/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ media_id: mediaId, resolution: "720p" }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.download_url) window.open(data.download_url, "_blank");
    }
  };

  return (
    <aside
      className="w-[264px] shrink-0 h-full border-e flex flex-col select-none"
      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
    >
      {/* Top Brand + Collapse */}
      <div className="h-[52px] px-3 flex items-center justify-between border-b" style={{ borderColor: "var(--border-hairline)" }}>
        <div className="flex items-center gap-2 min-w-0">
          <div
            className="h-6 w-6 rounded-md flex items-center justify-center text-xs font-bold tracking-tight"
            style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
          >
            Re
          </div>
          <span className="font-semibold text-sm tracking-tight truncate">{copy.brand}</span>
        </div>
        <button
          type="button"
          onClick={() => setSidebarOpen(false)}
          className="h-7 w-7 rounded-md flex items-center justify-center hover:opacity-75"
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

        {/* Primary Sidebar Tabs: Chats | Media Vault | Skills & Memory */}
        <div
          className="grid grid-cols-3 gap-0.5 p-0.5 rounded-lg text-[11px] font-medium"
          style={{ backgroundColor: "var(--secondary)" }}
        >
          {[
            { id: "chats" as const, label: copy.chats, icon: ChatCircleText },
            { id: "vault" as const, label: copy.mediaVault, icon: FilmStrip },
            { id: "skills" as const, label: copy.skillsTitle, icon: Brain },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = sidebarTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSidebarTab(tab.id)}
                className="py-1.5 px-1 rounded-md flex items-center justify-center gap-1 truncate transition-colors"
                style={{
                  backgroundColor: active ? "var(--bg)" : "transparent",
                  color: active ? "var(--text)" : "var(--text-muted)",
                }}
              >
                <Icon size={12} />
                <span className="truncate">{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Scrollable Content */}
      <div className="flex-1 overflow-y-auto px-2 pb-2">
        {sidebarTab === "chats" && (
          <>
            {conversations.length === 0 ? (
              <div className="px-3 py-8 text-center text-xs" style={{ color: "var(--text-muted)" }}>
                {copy.noChatsYet}
              </div>
            ) : (
              <>
                {renderGroup(copy.today, grouped.today)}
                {renderGroup(copy.last7Days, grouped.last7)}
                {renderGroup(copy.previousProjects, grouped.prev)}
              </>
            )}

            {/* Collapsible Forensic Labs */}
            <Collapsible.Root open={labsOpen} onOpenChange={setLabsOpen} className="mt-3 pt-2 border-t" style={{ borderColor: "var(--border-hairline)" }}>
              <Collapsible.Trigger className="w-full px-2.5 py-1.5 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
                <span className="flex items-center gap-1.5">
                  <Flask size={12} />
                  {copy.forensicLabs}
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
                      className="w-full text-start px-2.5 py-1.5 rounded-lg flex items-center gap-2 text-xs transition-colors hover:opacity-85"
                      style={{ color: "var(--text)" }}
                    >
                      <Icon size={14} style={{ color: "var(--accent)" }} />
                      <span className="truncate">{lab.label}</span>
                    </button>
                  );
                })}
              </Collapsible.Content>
            </Collapsible.Root>
          </>
        )}

        {sidebarTab === "vault" && (
          <div className="space-y-2.5 pt-1">
            {mediaVault.length === 0 ? (
              <div className="px-3 py-8 text-center text-xs" style={{ color: "var(--text-muted)" }}>
                {copy.noMediaYet}
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-2">
                {mediaVault.map((item) => (
                  <div
                    key={item.id}
                    className="rounded-xl border overflow-hidden"
                    style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
                  >
                    <div className="relative aspect-video bg-black flex items-center justify-center overflow-hidden">
                      {item.kind === "video" ? (
                        <video
                          src={item.url}
                          muted
                          loop
                          playsInline
                          className="w-full h-full object-cover"
                          onMouseEnter={(e) => void e.currentTarget.play()}
                          onMouseLeave={(e) => e.currentTarget.pause()}
                        />
                      ) : (
                        <img src={item.url} alt={item.prompt} className="w-full h-full object-cover" />
                      )}
                      <span className="absolute top-1.5 start-1.5 text-[10px] font-mono px-1.5 py-0.5 rounded bg-black/70 text-white flex items-center gap-1">
                        {item.kind === "video" ? <FilmStrip size={10} /> : <ImageIcon size={10} />}
                        {item.meta.aspect ?? "16:9"}
                      </span>
                    </div>
                    <div className="p-2 space-y-1.5">
                      <p className="text-xs line-clamp-2 m-0">{item.prompt}</p>
                      <div className="flex items-center gap-1 flex-wrap">
                        {item.kind === "video" && (
                          <button
                            type="button"
                            onClick={() => openVideoInCanvas(item)}
                            className="px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1"
                            style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
                          >
                            <Play size={10} weight="fill" />
                            {copy.canvas}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => remixMedia(item)}
                          className="px-2 py-1 rounded-md text-[11px] flex items-center gap-1"
                          style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
                        >
                          <Repeat size={10} />
                          {copy.remix}
                        </button>
                        {item.kind === "video" && (
                          <button
                            type="button"
                            onClick={() => void handleExportVaultVideo(item.id)}
                            className="px-2 py-1 rounded-md text-[11px] flex items-center gap-1"
                            style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
                            title={copy.exportMp4}
                          >
                            <DownloadSimple size={10} />
                            MP4
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void deleteMediaItem(item.id)}
                          className="ms-auto p-1 rounded opacity-60 hover:opacity-100"
                          title={copy.delete}
                        >
                          <Trash size={12} />
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {sidebarTab === "skills" && (
          <div className="space-y-4 pt-1">
            {/* Skills Section */}
            <div className="space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider px-1" style={{ color: "var(--text-muted)" }}>
                {copy.skillsTitle}
              </div>
              <div className="space-y-1.5 p-2 rounded-lg border" style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}>
                <input
                  value={newSkillName}
                  onChange={(e) => setNewSkillName(e.target.value)}
                  placeholder="Skill name..."
                  className="w-full text-xs px-2 py-1.5 rounded border bg-transparent outline-none"
                  style={{ borderColor: "var(--border-hairline)" }}
                />
                <textarea
                  rows={2}
                  value={newSkillInst}
                  onChange={(e) => setNewSkillInst(e.target.value)}
                  placeholder="System instruction..."
                  className="w-full text-xs px-2 py-1.5 rounded border bg-transparent outline-none resize-none"
                  style={{ borderColor: "var(--border-hairline)" }}
                />
                <button
                  type="button"
                  onClick={() => {
                    if (!newSkillName.trim() || !newSkillInst.trim()) return;
                    void saveSkill({ name: newSkillName, instruction: newSkillInst, enabled: true });
                    setNewSkillName("");
                    setNewSkillInst("");
                  }}
                  className="w-full py-1.5 rounded-md text-xs font-medium"
                  style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
                >
                  + {copy.addSkill}
                </button>
              </div>

              <div className="space-y-1.5">
                {skills.map((sk) => (
                  <div
                    key={sk.id}
                    className="p-2 rounded-lg border space-y-1"
                    style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium truncate">{sk.name}</span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <Switch.Root
                          checked={Boolean(sk.enabled)}
                          onCheckedChange={(checked) =>
                            void saveSkill({ id: sk.id, name: sk.name, instruction: sk.instruction, enabled: checked })
                          }
                          className="w-7 h-4 rounded-full relative transition-colors"
                          style={{ backgroundColor: sk.enabled ? "var(--primary)" : "var(--secondary)" }}
                        >
                          <Switch.Thumb
                            className="block w-3 h-3 rounded-full transition-transform translate-x-0.5 data-[state=checked]:translate-x-3.5"
                            style={{ backgroundColor: sk.enabled ? "var(--primary-fg)" : "var(--text-muted)" }}
                          />
                        </Switch.Root>
                        <button type="button" onClick={() => void deleteSkill(sk.id)} className="opacity-60 hover:opacity-100">
                          <Trash size={12} />
                        </button>
                      </div>
                    </div>
                    <p className="text-[11px] m-0 line-clamp-2" style={{ color: "var(--text-muted)" }}>
                      {sk.instruction}
                    </p>
                  </div>
                ))}
              </div>
            </div>

            {/* Memory Section */}
            <div className="space-y-2 pt-2 border-t" style={{ borderColor: "var(--border-hairline)" }}>
              <div className="text-[11px] font-semibold uppercase tracking-wider px-1" style={{ color: "var(--text-muted)" }}>
                {copy.memoryTitle}
              </div>
              <div className="flex gap-1.5">
                <input
                  value={newMemoryText}
                  onChange={(e) => setNewMemoryText(e.target.value)}
                  placeholder="Remember a preference..."
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && newMemoryText.trim()) {
                      void addMemoryEntry(newMemoryText);
                      setNewMemoryText("");
                    }
                  }}
                  className="flex-1 text-xs px-2 py-1.5 rounded-lg border bg-transparent outline-none"
                  style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--bg)" }}
                />
                <button
                  type="button"
                  onClick={() => {
                    if (!newMemoryText.trim()) return;
                    void addMemoryEntry(newMemoryText);
                    setNewMemoryText("");
                  }}
                  className="px-2.5 rounded-lg text-xs font-medium"
                  style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
                >
                  +
                </button>
              </div>
              <div className="space-y-1">
                {memory.map((m) => (
                  <div
                    key={m.id}
                    className="p-2 rounded-lg border flex items-start justify-between gap-2 text-xs"
                    style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
                  >
                    <span className="leading-snug">{m.content}</span>
                    <button
                      type="button"
                      onClick={() => void deleteMemoryEntry(m.id)}
                      className="opacity-60 hover:opacity-100 shrink-0"
                    >
                      <Trash size={12} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Footer: Zaid Al-Hashimi, live M3 Pro RAM pill, EN/عربي, Light/Dark, Settings */}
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
            title="Toggle Light / Dark Mode"
          >
            {theme === "light" ? <Moon size={13} /> : <Sun size={13} />}
            <span>{theme === "light" ? "Dark" : "Light"}</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
