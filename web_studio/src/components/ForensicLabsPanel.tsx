import { Code, Flask, GitDiff, Play, Pulse, ShieldWarning } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ForensicLabId } from "../types";

export function ForensicLabsPanel() {
  const { lang, activeLab, openLab, activeConversationId } = useRheniumStore();
  const copy = t(lang);

  const [loading, setLoading] = useState(false);

  // Repo X-Ray
  const [xrayData, setXrayData] = useState<Record<string, unknown> | null>(null);
  // Prompt Compiler
  const [compilerInput, setCompilerInput] = useState(
    "Be brief and concise in one sentence.\nProvide an exhaustive, detailed analysis.\nOutput strict JSON only.\nNever output JSON."
  );
  const [compilerData, setCompilerData] = useState<Record<string, unknown> | null>(null);
  // Data Shadow
  const [shadowQuery, setShadowQuery] = useState("");
  const [shadowTarget, setShadowTarget] = useState("apps/MacStudio/RheniumStudioApp.swift");
  const [shadowData, setShadowData] = useState<Record<string, unknown> | null>(null);
  // Agent Autopsy
  const [autopsyData, setAutopsyData] = useState<Record<string, unknown> | null>(null);
  // Model Diff
  const [diffPrompt, setDiffPrompt] = useState("Compare deterministic local pipelines vs cloud inference.");
  const [diffModelA, setDiffModelA] = useState("rhenium-1-core");
  const [diffModelB, setDiffModelB] = useState("rhenium-1-reason");
  const [diffData, setDiffData] = useState<Record<string, unknown> | null>(null);

  const runActiveLab = async (lab: ForensicLabId) => {
    setLoading(true);
    try {
      if (lab === "repo-xray") {
        const r = await fetch("/api/labs/repo-xray", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subpath: "" }),
        });
        if (r.ok) setXrayData(await r.json());
      } else if (lab === "prompt-compiler") {
        const r = await fetch("/api/labs/prompt-compiler", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: compilerInput }),
        });
        if (r.ok) setCompilerData(await r.json());
      } else if (lab === "data-shadow") {
        const r = await fetch("/api/labs/data-shadow", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: shadowQuery, target_path: shadowTarget }),
        });
        if (r.ok) setShadowData(await r.json());
      } else if (lab === "agent-autopsy") {
        const r = await fetch("/api/labs/agent-autopsy", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ conversation_id: activeConversationId }),
        });
        if (r.ok) setAutopsyData(await r.json());
      } else if (lab === "model-diff") {
        const r = await fetch("/api/labs/model-diff", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: diffPrompt, model_a: diffModelA, model_b: diffModelB }),
        });
        if (r.ok) setDiffData(await r.json());
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void runActiveLab(activeLab);
  }, [activeLab]);

  const tabs: { id: ForensicLabId; label: string; icon: typeof Flask }[] = [
    { id: "repo-xray", label: copy.labRepoXray, icon: Flask },
    { id: "prompt-compiler", label: copy.labPromptCompiler, icon: Code },
    { id: "data-shadow", label: copy.labDataShadow, icon: ShieldWarning },
    { id: "agent-autopsy", label: copy.labAgentAutopsy, icon: Pulse },
    { id: "model-diff", label: copy.labModelDiff, icon: GitDiff },
  ];

  return (
    <div className="h-full flex flex-col overflow-hidden">
      {/* Lab Sub-Tabs */}
      <div
        className="px-3 py-2 border-b flex items-center gap-1 overflow-x-auto"
        style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
      >
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const active = activeLab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => openLab(tab.id)}
              className="px-2.5 py-1 rounded-lg text-xs font-medium flex items-center gap-1.5 shrink-0 transition-colors"
              style={{
                backgroundColor: active ? "var(--primary)" : "transparent",
                color: active ? "var(--primary-fg)" : "var(--text-muted)",
              }}
            >
              <Icon size={13} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* Lab Workspace */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
        {activeLab === "repo-xray" && (
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="font-semibold text-sm">Live Workspace Scan (`RHENIUM/`)</div>
              <button
                type="button"
                disabled={loading}
                onClick={() => void runActiveLab("repo-xray")}
                className="px-2.5 py-1 rounded-lg font-medium flex items-center gap-1"
                style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
              >
                <Play size={11} weight="fill" />
                {loading ? "Scanning..." : "Rescan"}
              </button>
            </div>

            {xrayData && (
              <>
                <div className="grid grid-cols-3 gap-2">
                  {[
                    { k: "Files", v: String(xrayData.total_files ?? 0) },
                    { k: "Lines of Code", v: Number(xrayData.total_loc ?? 0).toLocaleString() },
                    { k: "Size", v: `${(Number(xrayData.total_bytes ?? 0) / 1024).toFixed(1)} KB` },
                  ].map((stat) => (
                    <div
                      key={stat.k}
                      className="p-3 rounded-xl border"
                      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                    >
                      <div style={{ color: "var(--text-muted)" }}>{stat.k}</div>
                      <div className="text-base font-semibold font-mono mt-0.5">{stat.v}</div>
                    </div>
                  ))}
                </div>

                <div className="space-y-1.5">
                  <div className="font-semibold" style={{ color: "var(--text-muted)" }}>
                    Languages
                  </div>
                  {(xrayData.languages as { language: string; files: number; loc: number }[] | undefined)?.map((l) => (
                    <div
                      key={l.language}
                      className="px-3 py-1.5 rounded-lg border flex items-center justify-between"
                      style={{ borderColor: "var(--border-hairline)" }}
                    >
                      <span className="font-medium">{l.language}</span>
                      <span className="font-mono" style={{ color: "var(--text-muted)" }}>
                        {l.files} files · {l.loc.toLocaleString()} LOC
                      </span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        {activeLab === "prompt-compiler" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">Policy Contradiction & RHEN-IR Compiler</div>
            <textarea
              rows={4}
              value={compilerInput}
              onChange={(e) => setCompilerInput(e.target.value)}
              className="w-full rounded-xl border p-2.5 font-mono text-xs bg-transparent outline-none"
              style={{ borderColor: "var(--border-strong)" }}
            />
            <button
              type="button"
              onClick={() => void runActiveLab("prompt-compiler")}
              className="px-3 py-1.5 rounded-lg font-medium"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              Compile & Detect Contradictions
            </button>

            {compilerData && (
              <div className="space-y-2">
                <div className="font-mono text-xs px-2.5 py-1 rounded-lg inline-block" style={{ backgroundColor: "var(--secondary)" }}>
                  Status: {String(compilerData.status)}
                </div>
                {(compilerData.contradictions as { title: string; clause_a: string; clause_b: string; explanation: string }[] | undefined)?.map(
                  (c, idx) => (
                    <div
                      key={idx}
                      className="p-3 rounded-xl border space-y-1"
                      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-strong)" }}
                    >
                      <div className="font-semibold">{c.title}</div>
                      <div style={{ color: "var(--text-muted)" }}>{c.explanation}</div>
                      <div className="font-mono text-[11px]">
                        Conflict: “{c.clause_a}” ⇄ “{c.clause_b}”
                      </div>
                    </div>
                  )
                )}
              </div>
            )}
          </div>
        )}

        {activeLab === "data-shadow" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">Data Shadow Verifier</div>
            <div className="grid grid-cols-1 gap-2">
              <input
                value={shadowTarget}
                onChange={(e) => setShadowTarget(e.target.value)}
                placeholder="Relative workspace path to verify..."
                className="w-full px-2.5 py-2 rounded-lg border bg-transparent font-mono outline-none"
                style={{ borderColor: "var(--border-hairline)" }}
              />
              <input
                value={shadowQuery}
                onChange={(e) => setShadowQuery(e.target.value)}
                placeholder="Optional text/token sweep across RHENIUM/..."
                className="w-full px-2.5 py-2 rounded-lg border bg-transparent outline-none"
                style={{ borderColor: "var(--border-hairline)" }}
              />
            </div>
            <button
              type="button"
              onClick={() => void runActiveLab("data-shadow")}
              className="px-3 py-1.5 rounded-lg font-medium"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              Run Local Audit
            </button>

            {shadowData && (
              <div className="space-y-2">
                {(shadowData.verdicts as { target: string; verdict: string; detail: string }[] | undefined)?.map((v, i) => (
                  <div
                    key={i}
                    className="p-3 rounded-xl border space-y-1"
                    style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-medium truncate">{v.target}</span>
                      <span
                        className="font-mono text-[10px] px-2 py-0.5 rounded-full font-semibold"
                        style={{ backgroundColor: "var(--secondary)" }}
                      >
                        {v.verdict}
                      </span>
                    </div>
                    <div style={{ color: "var(--text-muted)" }}>{v.detail}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeLab === "agent-autopsy" && (
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="font-semibold text-sm">Execution Trace & Branch Autopsy</div>
              <button
                type="button"
                onClick={() => void runActiveLab("agent-autopsy")}
                className="px-2.5 py-1 rounded-lg font-medium"
                style={{ backgroundColor: "var(--secondary)" }}
              >
                Refresh
              </button>
            </div>
            {autopsyData && (
              <div className="space-y-2">
                {(autopsyData.events as { step: number; phase: string; label: string; latency_ms: number; status: string }[] | undefined)?.map(
                  (ev) => (
                    <div
                      key={ev.step}
                      className="p-2.5 rounded-xl border flex items-center justify-between gap-2"
                      style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
                    >
                      <div className="min-w-0">
                        <div className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                          #{ev.step} · {ev.phase} · {ev.status}
                        </div>
                        <div className="truncate mt-0.5">{ev.label}</div>
                      </div>
                      <span className="font-mono text-[11px] shrink-0">{ev.latency_ms}ms</span>
                    </div>
                  )
                )}
              </div>
            )}
          </div>
        )}

        {activeLab === "model-diff" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">Model Differential Lab</div>
            <textarea
              rows={2}
              value={diffPrompt}
              onChange={(e) => setDiffPrompt(e.target.value)}
              className="w-full rounded-xl border p-2.5 bg-transparent outline-none"
              style={{ borderColor: "var(--border-hairline)" }}
            />
            <div className="grid grid-cols-2 gap-2">
              <input
                value={diffModelA}
                onChange={(e) => setDiffModelA(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg border bg-transparent font-mono"
                style={{ borderColor: "var(--border-hairline)" }}
              />
              <input
                value={diffModelB}
                onChange={(e) => setDiffModelB(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg border bg-transparent font-mono"
                style={{ borderColor: "var(--border-hairline)" }}
              />
            </div>
            <button
              type="button"
              onClick={() => void runActiveLab("model-diff")}
              className="px-3 py-1.5 rounded-lg font-medium"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              Run Differential
            </button>

            {diffData && (
              <div className="space-y-2">
                <div className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                  Divergence Score: {String(diffData.divergence_score)}
                </div>
                <div className="grid grid-cols-1 gap-2">
                  {(["model_a", "model_b"] as const).map((k) => {
                    const entry = diffData[k] as { id: string; output: string; latency_ms: number } | undefined;
                    if (!entry) return null;
                    return (
                      <div
                        key={k}
                        className="p-3 rounded-xl border space-y-1"
                        style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                      >
                        <div className="flex items-center justify-between font-mono text-[11px]">
                          <strong>{entry.id}</strong>
                          <span>{entry.latency_ms}ms</span>
                        </div>
                        <pre className="whitespace-pre-wrap text-xs m-0 font-sans">{entry.output}</pre>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
