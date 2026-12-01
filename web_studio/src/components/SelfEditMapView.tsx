import {
  ArrowsClockwise,
  CheckCircle,
  FloppyDisk,
  HardDrives,
  LockSimple,
  ShieldCheck,
  WarningCircle,
} from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ReplicaSlot } from "../types";

interface TopologyModule {
  id: string;
  name: string;
  path: string;
  tier: "immutable_core" | "hot_editable";
  editable: boolean;
  verifier: string;
  files: number;
  loc: number;
  sample_files: string[];
}

export function SelfEditMapView() {
  const { lang } = useRheniumStore();
  const copy = t(lang);

  const [modules, setModules] = useState<TopologyModule[]>([]);
  const [replicas, setReplicas] = useState<ReplicaSlot[]>([]);
  const [selectedMod, setSelectedMod] = useState<TopologyModule | null>(null);
  const [activeFile, setActiveFile] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState("");
  const [autoHeal, setAutoHeal] = useState(true);
  const [editResult, setEditResult] = useState<Record<string, unknown> | null>(null);
  const [goldenDiff, setGoldenDiff] = useState<{ changed_count?: number; changed_files?: string[] } | null>(null);
  const [replicaBusy, setReplicaBusy] = useState(false);

  const loadTopology = async () => {
    const [tRes, dRes] = await Promise.all([fetch("/api/self-edit/topology"), fetch("/api/replicas/diff")]);
    if (tRes.ok) {
      const data = await tRes.json();
      setModules(data.modules ?? []);
      setReplicas(data.replicas ?? []);
      if (!selectedMod && data.modules?.length) setSelectedMod(data.modules[1] ?? data.modules[0]);
    }
    if (dRes.ok) setGoldenDiff(await dRes.json());
  };

  useEffect(() => {
    void loadTopology();
  }, []);

  const openFile = async (relPath: string) => {
    setEditResult(null);
    const r = await fetch(`/api/self-edit/file?path=${encodeURIComponent(relPath)}`);
    if (r.ok) {
      const data = await r.json();
      setActiveFile(data.path);
      setFileContent(data.content);
    }
  };

  const applyEdit = async () => {
    if (!activeFile) return;
    setEditResult(null);
    const r = await fetch("/api/self-edit/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        relative_path: activeFile,
        content: fileContent,
        reason: "Interactive Self-Edit Map",
        auto_heal: autoHeal,
      }),
    });
    const data = await r.json();
    setEditResult(data);
    if (data.rolled_back && activeFile) {
      // Reload restored clean file from disk
      await openFile(activeFile);
    }
    void loadTopology();
  };

  const runReplica = async (action: "verify" | "sync") => {
    setReplicaBusy(true);
    try {
      const r = await fetch(`/api/replicas/${action}`, { method: "POST" });
      if (r.ok) {
        const data = await r.json();
        setReplicas(data.slots ?? []);
      }
      await loadTopology();
    } finally {
      setReplicaBusy(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-6xl mx-auto space-y-6">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div>
            <h2 className="text-lg font-semibold m-0">{copy.selfEditMap}</h2>
            <p className="text-xs m-0 mt-0.5" style={{ color: "var(--text-muted)" }}>
              Live disk topology of RHENIUM v1.0 · Immutable Core (`rhen_core/`) separated from Hot-Editable Modules with `rhen-doctor` auto-rollback.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadTopology()}
            className="px-3 py-1.5 rounded-lg text-xs border flex items-center gap-1.5"
            style={{ borderColor: "var(--border-hairline)" }}
          >
            <ArrowsClockwise size={13} />
            <span>Rescan Disk</span>
          </button>
        </div>

        {/* Live Interactive System Topology Cards */}
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {modules.map((mod) => {
            const active = selectedMod?.id === mod.id;
            return (
              <button
                key={mod.id}
                type="button"
                onClick={() => {
                  setSelectedMod(mod);
                  setActiveFile(null);
                  setEditResult(null);
                }}
                className="p-3.5 rounded-xl border text-start transition-colors space-y-1.5"
                style={{
                  backgroundColor: active ? "var(--secondary)" : "var(--surface-elevated)",
                  borderColor: active ? "var(--primary)" : "var(--border-hairline)",
                }}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold truncate">{mod.id}</span>
                  {mod.tier === "immutable_core" ? (
                    <LockSimple size={13} className="shrink-0 opacity-70" />
                  ) : (
                    <ShieldCheck size={13} className="shrink-0 text-emerald-500" />
                  )}
                </div>
                <div className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {mod.files} files · {mod.loc.toLocaleString()} LOC
                </div>
                <div className="text-[10px] font-mono opacity-75">
                  {mod.tier === "immutable_core" ? "IMMUTABLE CORE" : `GATE: ${mod.verifier}`}
                </div>
              </button>
            );
          })}
        </div>

        {/* Safe Source & Config Editor */}
        {selectedMod && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div
              className="lg:col-span-4 rounded-2xl border p-3.5 space-y-2 max-h-[380px] overflow-y-auto"
              style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
            >
              <div className="text-xs font-semibold">{selectedMod.name}</div>
              <div className="space-y-1">
                {selectedMod.sample_files.map((fp) => (
                  <button
                    key={fp}
                    type="button"
                    onClick={() => void openFile(fp)}
                    className="w-full text-start px-2.5 py-1.5 rounded-lg font-mono text-[11px] truncate transition-colors"
                    style={{
                      backgroundColor: activeFile === fp ? "var(--primary)" : "transparent",
                      color: activeFile === fp ? "var(--primary-fg)" : "var(--text)",
                    }}
                  >
                    {fp}
                  </button>
                ))}
              </div>
            </div>

            <div
              className="lg:col-span-8 rounded-2xl border flex flex-col overflow-hidden"
              style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
            >
              <div
                className="px-3.5 py-2 border-b flex items-center justify-between gap-2 flex-wrap"
                style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
              >
                <span className="font-mono text-xs truncate">{activeFile ?? "Select a file to inspect or edit"}</span>
                {activeFile && selectedMod.editable && (
                  <div className="flex items-center gap-2">
                    <label className="flex items-center gap-1.5 text-xs cursor-pointer">
                      <input type="checkbox" checked={autoHeal} onChange={(e) => setAutoHeal(e.target.checked)} />
                      <span>rhen-doctor Auto-Heal</span>
                    </label>
                    <button
                      type="button"
                      onClick={() => void applyEdit()}
                      className="px-3 py-1 rounded-lg text-xs font-medium flex items-center gap-1.5"
                      style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
                    >
                      <FloppyDisk size={13} />
                      <span>Save & Verify</span>
                    </button>
                  </div>
                )}
              </div>

              <textarea
                rows={13}
                readOnly={!selectedMod.editable || !activeFile}
                value={fileContent}
                onChange={(e) => setFileContent(e.target.value)}
                spellCheck={false}
                className="w-full p-3.5 bg-transparent font-mono text-xs leading-relaxed outline-none resize-none"
              />

              {editResult && (
                <div
                  className="px-3.5 py-2.5 border-t text-xs flex items-start gap-2"
                  style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-subtle)" }}
                >
                  {editResult.ok ? (
                    <CheckCircle size={16} weight="fill" className="text-emerald-500 shrink-0 mt-0.5" />
                  ) : (
                    <WarningCircle size={16} weight="fill" className="text-amber-500 shrink-0 mt-0.5" />
                  )}
                  <div className="font-mono text-[11px] space-y-0.5">
                    <div>
                      {editResult.rolled_back
                        ? `AUTO-HEAL ROLLED BACK — Broken diff quarantined at ${String(editResult.quarantined_broken_diff)}`
                        : `SAVED & VERIFIED — Checkpoint: ${String(editResult.checkpoint)}`}
                    </div>
                    {Boolean(editResult.verifier_output) && (
                      <div style={{ color: "var(--text-muted)" }}>{String(editResult.verifier_output)}</div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* 5x APFS Sovereign Replica Vault */}
        <section
          className="rounded-2xl border p-4 space-y-3"
          style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
        >
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2">
              <HardDrives size={16} />
              <span className="text-sm font-semibold">5x APFS Copy-on-Write Replica Vault</span>
              {goldenDiff && (
                <span className="font-mono text-[11px] px-2 py-0.5 rounded" style={{ backgroundColor: "var(--secondary)" }}>
                  {goldenDiff.changed_count ?? 0} files differ vs Golden Master
                </span>
              )}
            </div>
            <div className="flex gap-1.5">
              <button
                type="button"
                disabled={replicaBusy}
                onClick={() => void runReplica("verify")}
                className="px-3 py-1 rounded-lg text-xs border"
                style={{ borderColor: "var(--border-hairline)" }}
              >
                Verify SHA-256
              </button>
              <button
                type="button"
                disabled={replicaBusy}
                onClick={() => void runReplica("sync")}
                className="px-3 py-1 rounded-lg text-xs font-medium"
                style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
              >
                {replicaBusy ? "Syncing..." : "Sync All 5"}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-5 gap-2">
            {replicas.map((slot) => (
              <div
                key={slot.name}
                className="p-2.5 rounded-xl border text-xs space-y-1"
                style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
              >
                <div className="font-mono text-[11px] font-semibold truncate">{slot.name.replace("replica_", "R")}</div>
                <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>{slot.role}</div>
                <div className="font-mono text-[10px] opacity-75">
                  {slot.read_only ? "RO-LOCKED · " : ""}
                  {slot.exists ? `${slot.file_count ?? 0} files` : "Missing"}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
