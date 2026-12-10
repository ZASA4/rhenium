import { useCallback, useEffect, useState } from "react";
import {
  ArrowCounterClockwise,
  ArrowUp,
  Plus,
  ShieldCheck,
  Terminal,
  Trash,
  WarningCircle,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson } from "../lib/api";
import { useStore } from "../store";
import type { FoundationRule, LearnedMemoryItem, PlaybookItem, VaultSkillItem } from "../types";

export function CustomizeView() {
  const {
    lang,
    personalize,
    customizeHistory,
    customizeBusy,
    refreshPersonalize,
    sendCustomizeDirective,
    switchProfile,
    undoPersonalize,
    resetPersonalize,
  } = useStore();

  const [input, setInput] = useState("");
  const [newProfileName, setNewProfileName] = useState("");
  const [addingProfile, setAddingProfile] = useState(false);
  const [foundationRules, setFoundationRules] = useState<FoundationRule[]>([]);
  const [learnedMemories, setLearnedMemories] = useState<LearnedMemoryItem[]>([]);
  const [vaultSkills, setVaultSkills] = useState<VaultSkillItem[]>([]);
  const [playbooks, setPlaybooks] = useState<PlaybookItem[]>([]);
  const [newRuleTitle, setNewRuleTitle] = useState("");
  const [newRuleContent, setNewRuleContent] = useState("");
  const [newSkillName, setNewSkillName] = useState("");
  const [newSkillInstr, setNewSkillInstr] = useState("");

  const refreshVaultState = useCallback(async () => {
    const [fRes, lRes, sRes, pRes] = await Promise.all([
      apiJson<{ rules: FoundationRule[] }>("/api/vault/foundation").catch(() => ({ rules: [] })),
      apiJson<{ memories: LearnedMemoryItem[] }>("/api/vault/learned").catch(() => ({ memories: [] })),
      apiJson<{ skills: VaultSkillItem[] }>("/api/vault/skills").catch(() => ({ skills: [] })),
      apiJson<{ playbooks: PlaybookItem[] }>("/api/vault/playbooks").catch(() => ({ playbooks: [] })),
    ]);
    setFoundationRules(fRes.rules);
    setLearnedMemories(lRes.memories);
    setVaultSkills(sRes.skills);
    setPlaybooks(pRes.playbooks);
  }, []);

  useEffect(() => {
    void refreshPersonalize();
    void refreshVaultState();
  }, [refreshPersonalize, refreshVaultState]);

  const handleAddFoundation = async () => {
    if (!newRuleTitle.trim() || !newRuleContent.trim()) return;
    await apiJson("/api/vault/foundation", {
      method: "POST",
      body: JSON.stringify({ title: newRuleTitle.trim(), content: newRuleContent.trim(), category: "directive" }),
    }).catch(() => {});
    setNewRuleTitle("");
    setNewRuleContent("");
    await refreshVaultState();
  };

  const handleAddSkill = async () => {
    if (!newSkillName.trim() || !newSkillInstr.trim()) return;
    await apiJson("/api/vault/skills", {
      method: "POST",
      body: JSON.stringify({ name: newSkillName.trim(), instructions: newSkillInstr.trim(), triggers: newSkillName.trim() }),
    }).catch(() => {});
    setNewSkillName("");
    setNewSkillInstr("");
    await refreshVaultState();
  };

  const handleSend = async () => {
    const text = input.trim();
    if (!text || customizeBusy) return;
    setInput("");
    await sendCustomizeDirective(text);
  };

  const handleCreateProfile = async () => {
    const name = newProfileName.trim();
    if (!name) return;
    await switchProfile(name, true).catch(() => {});
    setNewProfileName("");
    setAddingProfile(false);
  };

  const prof = personalize?.profile;

  return (
    <div className="flex-1 flex min-h-0 overflow-hidden bg-[var(--bg)]">
      {/* Main Conversational /dev Personalizer */}
      <div className="flex-1 flex flex-col min-w-0">
        <div className="px-6 py-4 border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-[16px] font-semibold m-0">{t(lang, "customizeTitle")}</h2>
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--text)]">
                <ShieldCheck size={13} weight="fill" />
                <span>{t(lang, "coreSealedBadge")}</span>
              </span>
            </div>
            <p className="text-[12.5px] text-[var(--text-muted)] mt-1 mb-0">
              {t(lang, "customizeSubtitle")}
            </p>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!personalize || personalize.history_count === 0}
              onClick={() => void undoPersonalize()}
              className="h-8 px-2.5 rounded-lg border border-[var(--border-hairline)] text-[12px] inline-flex items-center gap-1 hover:bg-[var(--surface-subtle)] disabled:opacity-40 cursor-pointer"
            >
              <ArrowCounterClockwise size={13} />
              <span>{t(lang, "undo")}</span>
            </button>
            <button
              type="button"
              onClick={() => void resetPersonalize()}
              className="h-8 px-2.5 rounded-lg border border-[var(--border-hairline)] text-[12px] text-[var(--text-muted)] hover:text-red-500 hover:bg-[var(--surface-subtle)] cursor-pointer"
            >
              {t(lang, "factoryReset")}
            </button>
          </div>
        </div>

        {/* Conversation history */}
        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          {customizeHistory.length === 0 && (
            <div className="max-w-xl mx-auto pt-6 space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {[
                  "Compact layout, reading width 840px",
                  "Set high reasoning effort and indigo accent",
                  "/review: Review this code for edge cases and security: {input}",
                  'persona "Architect": think in systems; stay concise',
                ].map((example) => (
                  <button
                    key={example}
                    type="button"
                    onClick={() => void sendCustomizeDirective(example)}
                    className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] hover:bg-[var(--surface-subtle)] p-3 text-start text-[12.5px] text-[var(--text)] transition-colors cursor-pointer"
                  >
                    {example}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="max-w-2xl mx-auto space-y-3">
            {customizeHistory.map((turn) => (
              <div
                key={turn.id}
                className={`flex ${turn.role === "user" ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-[13.5px] ${
                    turn.role === "user"
                      ? "bg-[var(--secondary)] text-[var(--text)]"
                      : turn.isError
                      ? "bg-red-500/10 border border-red-500/20 text-red-600 dark:text-red-400"
                      : "bg-[var(--surface-elevated)] border border-[var(--border-hairline)] text-[var(--text)]"
                  }`}
                >
                  <div className="flex items-start gap-2">
                    {turn.isError && <WarningCircle size={16} className="shrink-0 mt-0.5" />}
                    <span className="bidi-auto">{turn.text}</span>
                  </div>
                  {turn.changes && turn.changes.length > 0 && (
                    <div className="mt-2 pt-2 border-t border-[var(--border-hairline)] space-y-1 text-[12px] font-mono">
                      {turn.changes.map((c, idx) => (
                        <div key={idx} className="flex items-center gap-2">
                          <span className="text-[var(--text-muted)]">{c.field}:</span>
                          <span>{JSON.stringify(c.after)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Directive Composer */}
        <div className="p-4 border-t border-[var(--border-hairline)]">
          <div className="max-w-2xl mx-auto flex items-center gap-2 rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] px-3 py-2">
            <span className="font-mono text-[12px] px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--text-muted)]">
              /dev
            </span>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && void handleSend()}
              placeholder={t(lang, "customizePlaceholder")}
              className="flex-1 bg-transparent text-[13.5px] focus:outline-none bidi-auto"
            />
            <button
              type="button"
              disabled={customizeBusy || !input.trim()}
              onClick={() => void handleSend()}
              className="h-8 w-8 rounded-full bg-[var(--primary)] text-[var(--primary-fg)] flex items-center justify-center disabled:opacity-40 cursor-pointer"
            >
              <ArrowUp size={15} weight="bold" />
            </button>
          </div>
        </div>
      </div>

      {/* Right inspector: Named Profiles + Active Overrides Diff + Slash Commands */}
      <aside className="w-80 shrink-0 border-s border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 overflow-y-auto space-y-5">
        {/* Named Profiles */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              {t(lang, "activeProfile")}
            </span>
            <button
              type="button"
              onClick={() => setAddingProfile(!addingProfile)}
              className="text-[11.5px] inline-flex items-center gap-0.5 text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
            >
              <Plus size={12} />
              <span>{t(lang, "newProfile")}</span>
            </button>
          </div>

          {addingProfile && (
            <div className="flex gap-1.5">
              <input
                type="text"
                value={newProfileName}
                onChange={(e) => setNewProfileName(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void handleCreateProfile()}
                placeholder="Deep Focus"
                className="flex-1 h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[12px] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void handleCreateProfile()}
                className="h-7 px-2.5 rounded-md bg-[var(--primary)] text-[var(--primary-fg)] text-[11.5px] cursor-pointer"
              >
                {t(lang, "create")}
              </button>
            </div>
          )}

          <div className="flex flex-wrap gap-1.5">
            {(personalize?.profiles ?? ["Default"]).map((name) => {
              const active = personalize?.active_profile === name;
              return (
                <button
                  key={name}
                  type="button"
                  onClick={() => void switchProfile(name, false)}
                  className={`px-2.5 py-1 rounded-lg text-[12px] font-medium transition-colors cursor-pointer ${
                    active
                      ? "bg-[var(--primary)] text-[var(--primary-fg)]"
                      : "bg-[var(--bg)] border border-[var(--border-hairline)] text-[var(--text)]"
                  }`}
                >
                  {name}
                </button>
              );
            })}
          </div>
        </div>

        {/* Live Diff Preview of Active Overrides */}
        <div className="space-y-2">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {t(lang, "activeOverrides")}
          </div>
          {personalize && personalize.diff_vs_default.length > 0 ? (
            <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] divide-y divide-[var(--border-hairline)] text-[12px]">
              {personalize.diff_vs_default.map((d) => (
                <div key={d.field} className="px-3 py-2 flex items-center justify-between gap-2">
                  <span className="font-mono text-[var(--text-muted)]">{d.field}</span>
                  <span className="font-mono text-[var(--text)] truncate max-w-[140px]">
                    {JSON.stringify(d.after)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-[12px] text-[var(--text-muted)]">{t(lang, "noOverrides")}</div>
          )}
        </div>

        {/* Custom Slash Commands */}
        <div className="space-y-2">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {t(lang, "slashCommands")}
          </div>
          {prof && prof.commands.length > 0 ? (
            <div className="space-y-1.5">
              {prof.commands.map((c) => (
                <div
                  key={c.name}
                  className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 text-[12px] flex items-start justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="font-mono font-semibold flex items-center gap-1">
                      <Terminal size={12} />
                      <span>{c.name}</span>
                    </div>
                    <div className="text-[var(--text-muted)] line-clamp-2 mt-0.5">{c.template}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void sendCustomizeDirective(`remove command ${c.name}`)}
                    className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                  >
                    <Trash size={12} />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-[12px] text-[var(--text-muted)]">{t(lang, "noCommands")}</div>
          )}
        </div>

        {/* Active Persona */}
        <div className="space-y-1">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {t(lang, "personas")}
          </div>
          <div className="text-[12.5px] font-medium">
            {prof?.active_persona ?? t(lang, "noPersona")}
          </div>
        </div>

        {/* Foundation Memory ("ذاكرة الأسس") */}
        <div className="space-y-2 pt-3 border-t border-[var(--border-hairline)]">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {lang === "ar" ? "ذاكرة الأسس" : "Foundation Memory"}
          </div>
          <div className="space-y-1.5">
            {foundationRules.map((r) => (
              <div key={r.id} className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-2 text-[12px] space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium truncate">{r.title}</span>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => void apiJson(`/api/vault/foundation/${r.id}`, { method: "PUT", body: JSON.stringify({ pinned: !r.pinned }) }).then(refreshVaultState)}
                      className="text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--secondary)] cursor-pointer"
                    >
                      {r.pinned ? (lang === "ar" ? "مثبت" : "Pinned") : (lang === "ar" ? "معطل" : "Off")}
                    </button>
                    <button
                      type="button"
                      onClick={() => void apiJson(`/api/vault/foundation/${r.id}`, { method: "DELETE" }).then(refreshVaultState)}
                      className="p-0.5 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                    >
                      <Trash size={12} />
                    </button>
                  </div>
                </div>
                <div className="text-[11px] text-[var(--text-muted)] line-clamp-2 bidi-auto">{r.content}</div>
              </div>
            ))}
          </div>
          <div className="space-y-1">
            <input
              type="text"
              value={newRuleTitle}
              onChange={(e) => setNewRuleTitle(e.target.value)}
              placeholder={lang === "ar" ? "عنوان القاعدة..." : "Rule title..."}
              className="w-full h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[11.5px] focus:outline-none"
            />
            <div className="flex gap-1">
              <input
                type="text"
                value={newRuleContent}
                onChange={(e) => setNewRuleContent(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void handleAddFoundation()}
                placeholder={lang === "ar" ? "نص الأساس..." : "Directive..."}
                className="flex-1 h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[11.5px] focus:outline-none"
              />
              <button type="button" onClick={() => void handleAddFoundation()} className="h-7 px-2 rounded-md bg-[var(--primary)] text-[var(--primary-fg)] text-[11px] cursor-pointer">
                +
              </button>
            </div>
          </div>
        </div>

        {/* Auto-Learned Memories */}
        <div className="space-y-2 pt-3 border-t border-[var(--border-hairline)]">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {lang === "ar" ? "الذاكرة المكتسبة تلقائياً" : "Auto-Learned Memories"}
          </div>
          {learnedMemories.length === 0 ? (
            <div className="text-[11.5px] text-[var(--text-muted)]">{lang === "ar" ? "لا توجد تفضيلات مكتسبة بعد." : "No learned preferences yet."}</div>
          ) : (
            <div className="space-y-1.5">
              {learnedMemories.slice(0, 6).map((m) => (
                <div key={m.id} className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-2 text-[11.5px] flex items-start justify-between gap-2">
                  <span className="line-clamp-2 bidi-auto">{m.content}</span>
                  <button
                    type="button"
                    onClick={() => void apiJson(`/api/vault/learned/${m.id}`, { method: "DELETE" }).then(refreshVaultState)}
                    className="p-0.5 text-[var(--text-muted)] hover:text-red-500 cursor-pointer shrink-0"
                  >
                    <Trash size={12} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Custom Skills ("المهارات") */}
        <div className="space-y-2 pt-3 border-t border-[var(--border-hairline)]">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {lang === "ar" ? "المهارات (Skills)" : "Custom Skills"}
          </div>
          <div className="space-y-1.5">
            {vaultSkills.map((sk) => (
              <div key={sk.id} className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-2 text-[12px] space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium truncate">{sk.name} · v{sk.version}</span>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => void apiJson(`/api/vault/skills/${sk.slug}`, { method: "PUT", body: JSON.stringify({ enabled: !sk.enabled }) }).then(refreshVaultState)}
                      className="text-[10.5px] px-1.5 py-0.5 rounded bg-[var(--secondary)] cursor-pointer"
                    >
                      {sk.enabled ? "On" : "Off"}
                    </button>
                    <button
                      type="button"
                      onClick={() => void apiJson(`/api/vault/skills/${sk.slug}`, { method: "DELETE" }).then(refreshVaultState)}
                      className="p-0.5 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                    >
                      <Trash size={12} />
                    </button>
                  </div>
                </div>
                <div className="text-[11px] text-[var(--text-muted)] line-clamp-2 bidi-auto">{sk.instructions}</div>
              </div>
            ))}
          </div>
          <div className="space-y-1">
            <input
              type="text"
              value={newSkillName}
              onChange={(e) => setNewSkillName(e.target.value)}
              placeholder={lang === "ar" ? "اسم المهارة..." : "Skill name..."}
              className="w-full h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[11.5px] focus:outline-none"
            />
            <div className="flex gap-1">
              <input
                type="text"
                value={newSkillInstr}
                onChange={(e) => setNewSkillInstr(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void handleAddSkill()}
                placeholder={lang === "ar" ? "تعليمات المهارة..." : "Skill instructions..."}
                className="flex-1 h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[11.5px] focus:outline-none"
              />
              <button type="button" onClick={() => void handleAddSkill()} className="h-7 px-2 rounded-md bg-[var(--primary)] text-[var(--primary-fg)] text-[11px] cursor-pointer">
                +
              </button>
            </div>
          </div>
        </div>

        {/* Topic Evolution Playbooks */}
        <div className="space-y-2 pt-3 border-t border-[var(--border-hairline)]">
          <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            {lang === "ar" ? "منهجيات التطور التلقائي" : "Evolution Playbooks"}
          </div>
          <div className="space-y-1.5">
            {playbooks.map((pb) => (
              <div key={pb.topic} className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-2 text-[11.5px]">
                <div className="flex items-center justify-between font-medium">
                  <span>{pb.title}</span>
                  <span className="font-mono text-[10.5px] text-[var(--text-muted)]">v{pb.version}</span>
                </div>
                <div className="text-[11px] text-[var(--text-muted)] mt-0.5 line-clamp-2">{pb.rules[pb.rules.length - 1] ?? ""}</div>
              </div>
            ))}
          </div>
        </div>
      </aside>
    </div>
  );
}
