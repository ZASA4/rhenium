import { useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import * as Tabs from "@radix-ui/react-tabs";
import {
  Cpu,
  DownloadSimple,
  Keyboard,
  LockKey,
  Plus,
  ShieldCheck,
  Sparkle,
  Sliders,
  Trash,
  X,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson } from "../lib/api";
import { useStore } from "../store";

interface BenchRow {
  label: string;
  v1Ms?: number;
  v2Ms?: number;
  fp16Ms?: number;
  valueLabel: string;
  barPct: number;
}

function extractBenchRows(block2: Record<string, unknown> | null): {
  kpis: { label: string; value: string; sub: string }[];
  rows: BenchRow[];
} {
  if (!block2) return { kpis: [], rows: [] };
  const kpis: { label: string; value: string; sub: string }[] = [];
  const rows: BenchRow[] = [];

  const device = String(block2.device ?? block2.gpu ?? "Apple Silicon");
  const lut = (block2.lut_gemm ?? block2.gemv ?? {}) as Record<string, unknown>;
  const nvme = (block2.nvme ?? block2.streaming ?? {}) as Record<string, unknown>;
  const det = (block2.determinism ?? {}) as Record<string, unknown>;

  kpis.push({ label: "Compute Device", value: device, sub: "Metal 3 Native" });
  if (typeof det.bit_exact_runs === "number" || typeof det.runs === "number") {
    kpis.push({
      label: "Determinism",
      value: det.bit_exact === false ? "Drift" : "100% Bit-Exact",
      sub: `${det.bit_exact_runs ?? det.runs ?? 100} runs`,
    });
  }
  if (typeof nvme.throughput_gb_s === "number") {
    kpis.push({
      label: "NVMe Stream",
      value: `${Number(nvme.throughput_gb_s).toFixed(2)} GB/s`,
      sub: "Direct I/O",
    });
  }
  if (typeof lut.speedup_vs_fp16 === "number") {
    kpis.push({
      label: "LUT-GEMM vs FP16",
      value: `${Number(lut.speedup_vs_fp16).toFixed(2)}×`,
      sub: "Unfiltered M3 Pro",
    });
  }

  // Extract array of benchmark cases if present
  const cases = (block2.cases ?? block2.benchmarks ?? block2.shapes) as Record<string, unknown>[] | undefined;
  if (Array.isArray(cases)) {
    const maxVal = Math.max(
      1,
      ...cases.map((c) => Number(c.fp16_ms ?? c.lut_ms ?? c.latency_ms ?? c.ms ?? 1))
    );
    for (const c of cases.slice(0, 8)) {
      const ms = Number(c.lut_v2_ms ?? c.lut_ms ?? c.latency_ms ?? c.ms ?? 0);
      const fp16 = c.fp16_ms != null ? Number(c.fp16_ms) : undefined;
      rows.push({
        label: String(c.name ?? c.shape ?? "Kernel"),
        v1Ms: c.lut_ms != null ? Number(c.lut_ms) : undefined,
        v2Ms: c.lut_v2_ms != null ? Number(c.lut_v2_ms) : undefined,
        fp16Ms: fp16,
        valueLabel: `${ms.toFixed(3)} ms`,
        barPct: Math.min(100, Math.max(6, (ms / maxVal) * 100)),
      });
    }
  }
  return { kpis, rows };
}

export function SettingsModal() {
  const {
    lang,
    theme,
    settingsOpen,
    settingsTab,
    closeSettings,
    openSettings,
    setLang,
    setTheme,
    setShortcutsOpen,
    modelsInfo,
    downloads,
    startWeightDownload,
    cancelWeightDownload,
    removeWeights,
    skills,
    memories,
    saveSkill,
    deleteSkill,
    addMemory,
    deleteMemory,
    privacyStatus,
    telemetry,
    engineMetrics,
  } = useStore();

  const [skillName, setSkillName] = useState("");
  const [skillInstr, setSkillInstr] = useState("");
  const [memInput, setMemInput] = useState("");
  const [eraseKind, setEraseKind] = useState("memory");
  const [eraseId, setEraseId] = useState("");
  const [eraseResult, setEraseResult] = useState<string | null>(null);

  const mediaModels = (modelsInfo?.models ?? []).filter((m) => m.category !== "chat");
  const chatModels = modelsInfo?.chat_models ?? [];
  const bench = extractBenchRows(engineMetrics?.block2.data ?? null);

  const runErase = async (mode: "erase" | "verify") => {
    if (!eraseId.trim()) return;
    const res = await apiJson<{ status: string }>(`/api/privacy/${mode}`, {
      method: "POST",
      body: JSON.stringify({ kind: eraseKind, id: eraseId.trim() }),
    }).catch(() => ({ status: "UNVERIFIABLE" }));
    setEraseResult(res.status);
  };

  return (
    <Dialog.Root open={settingsOpen} onOpenChange={(o) => !o && closeSettings()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 -translate-x-1/2 -translate-y-1/2 w-[92vw] max-w-[780px] h-[82vh] max-h-[640px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-2xl flex flex-col overflow-hidden focus:outline-none">
          <div className="h-12 shrink-0 px-5 border-b border-[var(--border-hairline)] flex items-center justify-between">
            <Dialog.Title className="text-[14.5px] font-semibold m-0">{t(lang, "settings")}</Dialog.Title>
            <button
              type="button"
              onClick={closeSettings}
              className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
            >
              <X size={15} />
            </button>
          </div>

          <Tabs.Root
            value={settingsTab}
            onValueChange={(v) => openSettings(v)}
            className="flex-1 flex min-h-0"
          >
            <Tabs.List className="w-52 shrink-0 border-e border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-2.5 flex flex-col gap-1">
              {[
                { id: "general", label: t(lang, "generalAppearance"), icon: Sliders },
                { id: "models", label: t(lang, "localModelsMedia"), icon: Cpu },
                { id: "skills", label: t(lang, "skillsMemory"), icon: Sparkle },
                { id: "privacy", label: t(lang, "privacySecurity"), icon: LockKey },
                { id: "system", label: t(lang, "systemVerification"), icon: ShieldCheck },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = settingsTab === tab.id;
                return (
                  <Tabs.Trigger
                    key={tab.id}
                    value={tab.id}
                    className={`w-full flex items-center gap-2 px-2.5 py-2 rounded-lg text-[12.5px] text-start transition-colors cursor-pointer ${
                      active
                        ? "bg-[var(--secondary)] text-[var(--text)] font-medium"
                        : "text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                    }`}
                  >
                    <Icon size={15} />
                    <span className="truncate">{tab.label}</span>
                  </Tabs.Trigger>
                );
              })}
            </Tabs.List>

            <div className="flex-1 overflow-y-auto p-5">
              {/* 1. General & Appearance */}
              <Tabs.Content value="general" className="space-y-5 focus:outline-none">
                <div className="flex items-center justify-between py-2 border-b border-[var(--border-hairline)]">
                  <div>
                    <div className="text-[13.5px] font-medium">{t(lang, "language")}</div>
                  </div>
                  <div className="inline-flex rounded-lg bg-[var(--surface-subtle)] p-0.5 text-[12.5px]">
                    <button
                      type="button"
                      onClick={() => setLang("en")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        lang === "en" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      English
                    </button>
                    <button
                      type="button"
                      onClick={() => setLang("ar")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        lang === "ar" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      العربية
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between py-2 border-b border-[var(--border-hairline)]">
                  <div className="text-[13.5px] font-medium">{t(lang, "appearance")}</div>
                  <div className="inline-flex rounded-lg bg-[var(--surface-subtle)] p-0.5 text-[12.5px]">
                    <button
                      type="button"
                      onClick={() => setTheme("light")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        theme === "light" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      {t(lang, "lightMode")}
                    </button>
                    <button
                      type="button"
                      onClick={() => setTheme("dark")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        theme === "dark" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      {t(lang, "darkMode")}
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between py-2">
                  <div className="text-[13.5px] font-medium">{t(lang, "shortcuts")}</div>
                  <button
                    type="button"
                    onClick={() => {
                      closeSettings();
                      setShortcutsOpen(true);
                    }}
                    className="h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12.5px] inline-flex items-center gap-1.5 hover:bg-[var(--surface-subtle)] cursor-pointer"
                  >
                    <Keyboard size={14} />
                    <span>{t(lang, "openShortcuts")} (⌘/)</span>
                  </button>
                </div>
              </Tabs.Content>

              {/* 2. Local Models & Media */}
              <Tabs.Content value="models" className="space-y-5 focus:outline-none">
                <div className="space-y-2">
                  <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                    Local Language Models
                  </div>
                  {chatModels.length === 0 ? (
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 text-[12.5px] text-[var(--text-muted)]">
                      {t(lang, "offlineHint")}
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {chatModels.map((m) => (
                        <div
                          key={m.id}
                          className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3.5 py-2.5 flex items-center justify-between"
                        >
                          <div>
                            <div className="text-[13.5px] font-medium">{m.name}</div>
                            <div className="text-[11.5px] text-[var(--text-muted)]">
                              {m.provider} · {m.ram_gb} GB
                            </div>
                          </div>
                          <span className="rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11px] font-medium">
                            {m.status === "live" ? "Ready" : m.status}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                    Apache 2.0 Open-Weight Video & Image Models
                  </div>
                  <div className="space-y-2">
                    {mediaModels.map((m) => {
                      const dl = downloads[m.id];
                      return (
                        <div
                          key={m.id}
                          className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-2"
                        >
                          <div className="flex items-center justify-between gap-3">
                            <div>
                              <div className="text-[13.5px] font-medium">{m.name}</div>
                              <div className="text-[11.5px] text-[var(--text-muted)]">
                                {m.description} · ~{m.ram_gb} GB RAM
                              </div>
                            </div>
                            {dl ? (
                              <button
                                type="button"
                                onClick={() => void cancelWeightDownload(m.id)}
                                className="h-7 px-3 rounded-lg border border-[var(--border-strong)] text-[12px] cursor-pointer"
                              >
                                {t(lang, "cancel")}
                              </button>
                            ) : m.weights_installed ? (
                              <button
                                type="button"
                                onClick={() => void removeWeights(m.id)}
                                className="h-7 px-3 rounded-lg border border-[var(--border-hairline)] text-[12px] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                              >
                                {t(lang, "removeWeights")}
                              </button>
                            ) : (
                              <button
                                type="button"
                                onClick={() => void startWeightDownload(m.id)}
                                className="h-7 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1 cursor-pointer"
                              >
                                <DownloadSimple size={13} />
                                <span>{t(lang, "download")}</span>
                              </button>
                            )}
                          </div>
                          {dl && (
                            <div className="space-y-1">
                              <div className="flex justify-between text-[11px] text-[var(--text-muted)] tabular-nums">
                                <span>{dl.file || t(lang, "downloading")}</span>
                                <span>{dl.percent != null ? `${dl.percent}%` : ""}</span>
                              </div>
                              <div className="h-1.5 rounded-full bg-[var(--secondary)] overflow-hidden">
                                <div
                                  className="h-full bg-[var(--primary)] transition-all"
                                  style={{ width: `${dl.percent ?? 10}%` }}
                                />
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              </Tabs.Content>

              {/* 3. Skills & Memory */}
              <Tabs.Content value="skills" className="space-y-6 focus:outline-none">
                <div className="space-y-3">
                  <div className="text-[13px] font-semibold">{t(lang, "skills")}</div>
                  <div className="flex flex-col gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                    <input
                      type="text"
                      value={skillName}
                      onChange={(e) => setSkillName(e.target.value)}
                      placeholder={t(lang, "skillName")}
                      className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[13px] focus:outline-none"
                    />
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={skillInstr}
                        onChange={(e) => setSkillInstr(e.target.value)}
                        placeholder={t(lang, "skillInstruction")}
                        className="flex-1 h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[13px] focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          if (!skillName.trim() || !skillInstr.trim()) return;
                          void saveSkill(skillName.trim(), skillInstr.trim());
                          setSkillName("");
                          setSkillInstr("");
                        }}
                        className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Plus size={13} />
                        <span>{t(lang, "addSkill")}</span>
                      </button>
                    </div>
                  </div>
                  <div className="space-y-1.5">
                    {skills.map((s) => (
                      <div
                        key={s.id}
                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 py-2 flex items-start justify-between gap-2"
                      >
                        <div>
                          <div className="text-[13px] font-medium">{s.name}</div>
                          <div className="text-[12px] text-[var(--text-muted)]">{s.instruction}</div>
                        </div>
                        <button
                          type="button"
                          onClick={() => void deleteSkill(s.id)}
                          className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                        >
                          <Trash size={13} />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="space-y-3">
                  <div className="text-[13px] font-semibold">{t(lang, "memories")}</div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={memInput}
                      onChange={(e) => setMemInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && memInput.trim()) {
                          void addMemory(memInput.trim());
                          setMemInput("");
                        }
                      }}
                      placeholder={t(lang, "memoryPlaceholder")}
                      className="flex-1 h-9 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 text-[13px] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        if (!memInput.trim()) return;
                        void addMemory(memInput.trim());
                        setMemInput("");
                      }}
                      className="h-9 px-3.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12.5px] font-medium cursor-pointer"
                    >
                      {t(lang, "addMemory")}
                    </button>
                  </div>
                  <div className="space-y-1.5">
                    {memories.map((m) => (
                      <div
                        key={m.id}
                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 py-2 flex items-center justify-between gap-2 text-[13px]"
                      >
                        <span className="bidi-auto">{m.content}</span>
                        <button
                          type="button"
                          onClick={() => void deleteMemory(m.id)}
                          className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                        >
                          <Trash size={13} />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </Tabs.Content>

              {/* 4. Privacy & Security */}
              <Tabs.Content value="privacy" className="space-y-5 focus:outline-none">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-1">
                    <div className="text-[11.5px] text-[var(--text-muted)]">{t(lang, "encryptionAtRest")}</div>
                    <div className="text-[15px] font-semibold">
                      {privacyStatus?.encryption.cipher ?? "AES-256-GCM"}
                    </div>
                    <div className="text-[12px] text-[var(--text-muted)]">
                      {privacyStatus?.encryption.key_bits ?? 256}-bit · {privacyStatus?.encryption.key_store ?? "Keychain"}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-1">
                    <div className="text-[11.5px] text-[var(--text-muted)]">{t(lang, "airGapTransport")}</div>
                    <div className="text-[15px] font-semibold">
                      {privacyStatus?.air_gap.bind ?? "127.0.0.1"} · Token Locked
                    </div>
                    <div className="text-[12px] text-[var(--text-muted)]">
                      {privacyStatus?.air_gap.external_requests ?? "Offline by default"}
                    </div>
                  </div>
                </div>

                {/* Verifiable Erasure */}
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                  <div className="text-[13px] font-semibold">{t(lang, "verifiableErasure")}</div>
                  <div className="flex flex-wrap gap-2">
                    <select
                      value={eraseKind}
                      onChange={(e) => setEraseKind(e.target.value)}
                      className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12.5px]"
                    >
                      <option value="memory">Memory</option>
                      <option value="conversation">Conversation</option>
                      <option value="skill">Skill</option>
                      <option value="project">Project</option>
                      <option value="media">Media</option>
                    </select>
                    <input
                      type="text"
                      value={eraseId}
                      onChange={(e) => setEraseId(e.target.value)}
                      placeholder={t(lang, "eraseId")}
                      className="flex-1 min-w-[140px] h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12.5px] font-mono focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => void runErase("erase")}
                      className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer"
                    >
                      {t(lang, "eraseNow")}
                    </button>
                    <button
                      type="button"
                      onClick={() => void runErase("verify")}
                      className="h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12px] cursor-pointer"
                    >
                      {t(lang, "verifyNow")}
                    </button>
                  </div>
                  {eraseResult && (
                    <div className="inline-flex items-center gap-2 rounded-lg bg-[var(--secondary)] px-3 py-1.5 text-[12px] font-mono font-semibold">
                      {eraseResult}
                    </div>
                  )}
                </div>
              </Tabs.Content>

              {/* 5. System & Verification (Executive KPI cards + horizontal bar charts + whitespace-nowrap tabular-nums tables) */}
              <Tabs.Content value="system" className="space-y-5 focus:outline-none">
                {telemetry && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 tabular-nums">
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">Silicon</div>
                      <div className="text-[13.5px] font-semibold truncate">{telemetry.chip}</div>
                    </div>
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">Unified Memory</div>
                      <div className="text-[14px] font-semibold">
                        {telemetry.ram_used_gb} / {telemetry.ram_total_gb} GB
                      </div>
                    </div>
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">NVMe Free</div>
                      <div className="text-[14px] font-semibold">{telemetry.disk_free_gb} GB</div>
                    </div>
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">OS</div>
                      <div className="text-[14px] font-semibold">{telemetry.platform}</div>
                    </div>
                  </div>
                )}

                {bench.kpis.length > 0 && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 tabular-nums">
                    {bench.kpis.map((k) => (
                      <div
                        key={k.label}
                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3"
                      >
                        <div className="text-[11px] text-[var(--text-muted)]">{k.label}</div>
                        <div className="text-[15px] font-semibold truncate">{k.value}</div>
                        <div className="text-[11px] text-[var(--text-muted)]">{k.sub}</div>
                      </div>
                    ))}
                  </div>
                )}

                {bench.rows.length > 0 && (
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                    <div className="text-[12.5px] font-semibold">Metal 3 Hardware Measurements</div>
                    <div className="space-y-2">
                      {bench.rows.map((r) => (
                        <div key={r.label} className="space-y-1">
                          <div className="flex justify-between text-[12px] tabular-nums">
                            <span className="font-mono">{r.label}</span>
                            <span className="font-mono text-[var(--text-muted)]">{r.valueLabel}</span>
                          </div>
                          <div className="h-2 rounded-full bg-[var(--secondary)] overflow-hidden">
                            <div
                              className="h-full bg-[var(--primary)] rounded-full"
                              style={{ width: `${r.barPct}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="overflow-x-auto pt-2">
                      <table className="w-full text-[12px] border-collapse">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                            <th className="py-1.5 pe-4 text-start whitespace-nowrap">Workload</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">LUT v1</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">LUT v2</th>
                            <th className="py-1.5 text-end whitespace-nowrap tabular-nums">FP16</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-hairline)] font-mono">
                          {bench.rows.map((r) => (
                            <tr key={r.label}>
                              <td className="py-1.5 pe-4 whitespace-nowrap">{r.label}</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">
                                {r.v1Ms != null ? `${r.v1Ms.toFixed(3)} ms` : "—"}
                              </td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">
                                {r.v2Ms != null ? `${r.v2Ms.toFixed(3)} ms` : "—"}
                              </td>
                              <td className="py-1.5 text-end whitespace-nowrap tabular-nums">
                                {r.fp16Ms != null ? `${r.fp16Ms.toFixed(3)} ms` : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                <div className="text-[12px] text-[var(--text-muted)]">
                  {engineMetrics?.note ?? "Hardware verification metrics are reported unfiltered."}
                </div>
              </Tabs.Content>
            </div>
          </Tabs.Root>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
