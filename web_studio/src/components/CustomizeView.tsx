import { useEffect, useState } from "react";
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
import { useStore } from "../store";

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

  useEffect(() => {
    void refreshPersonalize();
  }, [refreshPersonalize]);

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
      </aside>
    </div>
  );
}
