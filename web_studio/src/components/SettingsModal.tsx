import * as Dialog from "@radix-ui/react-dialog";
import * as Tabs from "@radix-ui/react-tabs";
import {
  ArrowsClockwise,
  CheckCircle,
  Cpu,
  HardDrives,
  PaintBrush,
  Stethoscope,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ReplicaSlot } from "../types";

interface DoctorReport {
  version: string;
  status: string;
  checks: { id: string; label: string; status: string; detail: string }[];
}

export function SettingsModal() {
  const {
    lang,
    setLang,
    theme,
    setTheme,
    videoPreset,
    setVideoPreset,
    uiFontSize,
    setUiFontSize,
    uiCompact,
    setUiCompact,
    settingsOpen,
    setSettingsOpen,
    models,
    ollamaOnline,
    refreshModels,
  } = useRheniumStore();

  const copy = t(lang);
  const [doctor, setDoctor] = useState<DoctorReport | null>(null);
  const [replicas, setReplicas] = useState<ReplicaSlot[]>([]);
  const [replicaOutput, setReplicaOutput] = useState("");
  const [busy, setBusy] = useState(false);

  const loadDoctor = async () => {
    const r = await fetch("/api/self-edit/doctor");
    if (r.ok) setDoctor(await r.json());
  };

  const loadReplicas = async () => {
    const r = await fetch("/api/replicas");
    if (r.ok) setReplicas((await r.json()).slots ?? []);
  };

  useEffect(() => {
    if (settingsOpen) {
      void loadDoctor();
      void loadReplicas();
    }
  }, [settingsOpen]);

  const runReplicaAction = async (action: "verify" | "sync") => {
    setBusy(true);
    setReplicaOutput("");
    try {
      const r = await fetch(`/api/replicas/${action}`, { method: "POST" });
      if (r.ok) {
        const data = await r.json();
        setReplicas(data.slots ?? []);
        setReplicaOutput(data.output ?? "");
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog.Root open={settingsOpen} onOpenChange={setSettingsOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 backdrop-blur-[2px]" />
        <Dialog.Content
          className="fixed z-50 top-1/2 start-1/2 -translate-x-1/2 -translate-y-1/2 w-[92vw] max-w-[680px] max-h-[82vh] rounded-2xl border shadow-2xl flex flex-col overflow-hidden"
          style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-strong)", color: "var(--text)" }}
        >
          <div className="px-5 py-3.5 border-b flex items-center justify-between" style={{ borderColor: "var(--border-hairline)" }}>
            <Dialog.Title className="text-sm font-semibold m-0">
              {copy.brand} — {copy.settings}
            </Dialog.Title>
            <Dialog.Close asChild>
              <button type="button" className="h-7 w-7 rounded-lg flex items-center justify-center opacity-70 hover:opacity-100">
                <X size={15} />
              </button>
            </Dialog.Close>
          </div>

          <Tabs.Root defaultValue="models" className="flex-1 flex flex-col overflow-hidden">
            <Tabs.List
              className="px-4 py-2 border-b flex items-center gap-1 overflow-x-auto"
              style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
            >
              {[
                { id: "models", label: copy.modelsTab, icon: Cpu },
                { id: "ui", label: copy.uiCustomizerTab, icon: PaintBrush },
                { id: "doctor", label: copy.doctorTab, icon: Stethoscope },
                { id: "replicas", label: copy.replicasTab, icon: HardDrives },
              ].map((tab) => {
                const Icon = tab.icon;
                return (
                  <Tabs.Trigger
                    key={tab.id}
                    value={tab.id}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 shrink-0 data-[state=active]:bg-[var(--primary)] data-[state=active]:text-[var(--primary-fg)]"
                  >
                    <Icon size={13} />
                    <span>{tab.label}</span>
                  </Tabs.Trigger>
                );
              })}
            </Tabs.List>

            <div className="flex-1 overflow-y-auto p-5 text-xs">
              {/* Models Tab */}
              <Tabs.Content value="models" className="space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-semibold text-sm">Local Model Engines</div>
                    <div style={{ color: "var(--text-muted)" }}>
                      Ollama daemon: {ollamaOnline ? "Online (127.0.0.1:11434)" : "Offline — using built-in RHENIUM-1"}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void refreshModels()}
                    className="px-2.5 py-1.5 rounded-lg flex items-center gap-1 border"
                    style={{ borderColor: "var(--border-hairline)" }}
                  >
                    <ArrowsClockwise size={13} />
                    <span>Rescan</span>
                  </button>
                </div>

                <div className="space-y-1.5">
                  {models.map((m) => (
                    <div
                      key={m.id}
                      className="p-3 rounded-xl border flex items-center justify-between gap-3"
                      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                    >
                      <div className="min-w-0">
                        <div className="font-medium text-sm">{m.name}</div>
                        <div style={{ color: "var(--text-muted)" }}>
                          {m.provider} · {m.license}
                        </div>
                      </div>
                      <span className="font-mono px-2 py-0.5 rounded-md shrink-0" style={{ backgroundColor: "var(--secondary)" }}>
                        {m.ram_gb} GB
                      </span>
                    </div>
                  ))}
                </div>
              </Tabs.Content>

              {/* UI Customizer Tab */}
              <Tabs.Content value="ui" className="space-y-4">
                <div className="grid grid-cols-2 gap-3">
                  <div className="p-3 rounded-xl border space-y-2" style={{ borderColor: "var(--border-hairline)" }}>
                    <div className="font-semibold">Workspace Theme</div>
                    <div className="flex gap-1.5">
                      {(["light", "dark"] as const).map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => setTheme(m)}
                          className="flex-1 py-1.5 rounded-lg capitalize font-medium"
                          style={{
                            backgroundColor: theme === m ? "var(--primary)" : "var(--secondary)",
                            color: theme === m ? "var(--primary-fg)" : "var(--text)",
                          }}
                        >
                          {m}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border space-y-2" style={{ borderColor: "var(--border-hairline)" }}>
                    <div className="font-semibold">Language & Direction</div>
                    <div className="flex gap-1.5">
                      <button
                        type="button"
                        onClick={() => setLang("en")}
                        className="flex-1 py-1.5 rounded-lg font-medium"
                        style={{
                          backgroundColor: lang === "en" ? "var(--primary)" : "var(--secondary)",
                          color: lang === "en" ? "var(--primary-fg)" : "var(--text)",
                        }}
                      >
                        English (LTR)
                      </button>
                      <button
                        type="button"
                        onClick={() => setLang("ar")}
                        className="flex-1 py-1.5 rounded-lg font-medium"
                        style={{
                          backgroundColor: lang === "ar" ? "var(--primary)" : "var(--secondary)",
                          color: lang === "ar" ? "var(--primary-fg)" : "var(--text)",
                        }}
                      >
                        العربية (RTL)
                      </button>
                    </div>
                  </div>
                </div>

                <div className="p-3 rounded-xl border space-y-2" style={{ borderColor: "var(--border-hairline)" }}>
                  <div className="font-semibold">Video Studio Canvas Palette</div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setVideoPreset("1")}
                      className="flex-1 py-2 px-3 rounded-lg text-start border"
                      style={{
                        backgroundColor: "#060709",
                        color: "#F2F4F7",
                        borderColor: videoPreset === "1" ? "#BBF246" : "rgba(255,255,255,0.12)",
                      }}
                    >
                      <div className="font-semibold" style={{ color: "#BBF246" }}>
                        Preset 1 — Laser Green + Silver
                      </div>
                      <div className="text-[11px] opacity-75">Default Video Studio canvas</div>
                    </button>
                    <button
                      type="button"
                      onClick={() => setVideoPreset("2")}
                      className="flex-1 py-2 px-3 rounded-lg text-start border"
                      style={{
                        backgroundColor: "#060709",
                        color: "#F2F4F7",
                        borderColor: videoPreset === "2" ? "#F59E0B" : "rgba(255,255,255,0.12)",
                      }}
                    >
                      <div className="font-semibold" style={{ color: "#F59E0B" }}>
                        Preset 2 — Laser Green + Orange
                      </div>
                      <div className="text-[11px] opacity-75">High-contrast timeline accent</div>
                    </button>
                  </div>
                </div>

                <div className="p-3 rounded-xl border space-y-2" style={{ borderColor: "var(--border-hairline)" }}>
                  <div className="flex items-center justify-between">
                    <span className="font-semibold">Typography Scale</span>
                    <span className="font-mono">{uiFontSize}px</span>
                  </div>
                  <input
                    type="range"
                    min={13}
                    max={17}
                    step={0.5}
                    value={uiFontSize}
                    onChange={(e) => setUiFontSize(Number(e.target.value))}
                    className="w-full"
                  />
                  <label className="flex items-center gap-2 pt-1 cursor-pointer">
                    <input type="checkbox" checked={uiCompact} onChange={(e) => setUiCompact(e.target.checked)} />
                    <span>Compact chat density</span>
                  </label>
                </div>
              </Tabs.Content>

              {/* Self-Edit & rhen-doctor Tab */}
              <Tabs.Content value="doctor" className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="font-semibold text-sm">rhen-doctor Local Diagnostics</div>
                  <button
                    type="button"
                    onClick={() => void loadDoctor()}
                    className="px-2.5 py-1 rounded-lg border"
                    style={{ borderColor: "var(--border-hairline)" }}
                  >
                    Re-run Doctor
                  </button>
                </div>

                {doctor?.checks.map((c) => (
                  <div
                    key={c.id}
                    className="p-3 rounded-xl border flex items-start justify-between gap-3"
                    style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                  >
                    <div>
                      <div className="font-medium">{c.label}</div>
                      <div className="mt-0.5 font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                        {c.detail}
                      </div>
                    </div>
                    {c.status === "pass" ? (
                      <CheckCircle size={18} weight="fill" className="text-emerald-500 shrink-0" />
                    ) : (
                      <WarningCircle size={18} weight="fill" className="text-amber-500 shrink-0" />
                    )}
                  </div>
                ))}
              </Tabs.Content>

              {/* 5x APFS Replica Vault Tab */}
              <Tabs.Content value="replicas" className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="font-semibold text-sm">5x APFS Copy-on-Write Replica Vault</div>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void runReplicaAction("verify")}
                      className="px-2.5 py-1 rounded-lg border disabled:opacity-50"
                      style={{ borderColor: "var(--border-hairline)" }}
                    >
                      Verify
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void runReplicaAction("sync")}
                      className="px-2.5 py-1 rounded-lg font-medium disabled:opacity-50"
                      style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
                    >
                      {busy ? "Working..." : "Sync All 5"}
                    </button>
                  </div>
                </div>

                <div className="space-y-1.5">
                  {replicas.map((slot) => (
                    <div
                      key={slot.name}
                      className="p-3 rounded-xl border flex items-center justify-between gap-2"
                      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                    >
                      <div className="min-w-0">
                        <div className="font-mono font-medium truncate">{slot.name}</div>
                        <div style={{ color: "var(--text-muted)" }}>{slot.role}</div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0 font-mono text-[11px]">
                        {slot.read_only && (
                          <span className="px-1.5 py-0.5 rounded" style={{ backgroundColor: "var(--secondary)" }}>
                            RO-LOCKED
                          </span>
                        )}
                        <span className="px-1.5 py-0.5 rounded" style={{ backgroundColor: "var(--secondary)" }}>
                          {slot.exists ? `${slot.file_count ?? 0} files` : "Missing"}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>

                {replicaOutput && (
                  <pre
                    className="p-3 rounded-xl border font-mono text-[11px] overflow-x-auto max-h-40"
                    style={{ backgroundColor: "var(--surface-subtle)", borderColor: "var(--border-hairline)" }}
                  >
                    {replicaOutput}
                  </pre>
                )}
              </Tabs.Content>
            </div>
          </Tabs.Root>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
