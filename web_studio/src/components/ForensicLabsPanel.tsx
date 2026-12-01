import * as Select from "@radix-ui/react-select";
import { CaretDown, Check, Play, WarningCircle } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ForensicLabId } from "../types";

export function ForensicLabsPanel() {
  const { lang, activeLab, openLab, activeConversationId, models } = useRheniumStore();
  const copy = t(lang);

  const [loading, setLoading] = useState(false);

  // Repo X-Ray
  const [customRepoRoot, setCustomRepoRoot] = useState("");
  const [xrayData, setXrayData] = useState<Record<string, unknown> | null>(null);

  // Prompt Compiler
  const [compilerInput, setCompilerInput] = useState(
    "Be brief and concise in one sentence.\nProvide an exhaustive, detailed analysis.\nOutput strict JSON only.\nNever output JSON."
  );
  const [compilerData, setCompilerData] = useState<Record<string, unknown> | null>(null);

  // Privacy Audit (clean default inputs, zero legacy paths)
  const [auditQuery, setAuditQuery] = useState("");
  const [auditTarget, setAuditTarget] = useState("");
  const [auditData, setAuditData] = useState<Record<string, unknown> | null>(null);

  // Agent Autopsy
  const [autopsyData, setAutopsyData] = useState<Record<string, unknown> | null>(null);

  // Model Diff
  const liveChatModels = models.filter((m) => m.category === "chat" && m.status === "live");
  const [diffPrompt, setDiffPrompt] = useState("Compare deterministic local pipelines vs cloud inference in 3 bullets.");
  const [diffModelA, setDiffModelA] = useState("");
  const [diffModelB, setDiffModelB] = useState("");
  const [diffData, setDiffData] = useState<Record<string, unknown> | null>(null);

  const runActiveLab = async (lab: ForensicLabId) => {
    setLoading(true);
    try {
      if (lab === "repo-xray") {
        const r = await fetch("/api/labs/repo-xray", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subpath: "", custom_root: customRepoRoot }),
        });
        if (r.ok) setXrayData(await r.json());
      } else if (lab === "prompt-compiler") {
        const r = await fetch("/api/labs/prompt-compiler", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: compilerInput }),
        });
        if (r.ok) setCompilerData(await r.json());
      } else if (lab === "privacy-audit") {
        const r = await fetch("/api/labs/privacy-audit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: auditQuery, target_path: auditTarget }),
        });
        if (r.ok) setAuditData(await r.json());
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

  const labOptions: { id: ForensicLabId; label: string }[] = [
    { id: "repo-xray", label: copy.labRepoXray },
    { id: "privacy-audit", label: copy.labPrivacyAudit },
    { id: "agent-autopsy", label: copy.labAgentAutopsy },
    { id: "prompt-compiler", label: copy.labPromptCompiler },
    { id: "model-diff", label: copy.labModelDiff },
  ];

  const graph = xrayData?.graph as { nodes: { id: string; label: string; blast_radius: number }[]; edges: { source: string; target: string }[] } | undefined;

  return (
    <div className="h-full flex flex-col overflow-hidden">
      {/* Compact Non-Clipping Radix Select Switcher (ZERO clipped tabs!) */}
      <div
        className="px-3 py-2 border-b flex items-center justify-between gap-2"
        style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
      >
        <Select.Root value={activeLab} onValueChange={(v) => openLab(v as ForensicLabId)}>
          <Select.Trigger
            className="h-8 px-3 rounded-lg border text-xs font-medium flex items-center justify-between gap-2 min-w-[200px]"
            style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-strong)", color: "var(--text)" }}
          >
            <Select.Value />
            <Select.Icon>
              <CaretDown size={12} />
            </Select.Icon>
          </Select.Trigger>
          <Select.Portal>
            <Select.Content
              className="z-50 rounded-xl border p-1 shadow-xl"
              style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-strong)", color: "var(--text)" }}
            >
              <Select.Viewport>
                {labOptions.map((opt) => (
                  <Select.Item
                    key={opt.id}
                    value={opt.id}
                    className="px-2.5 py-1.5 rounded-lg text-xs flex items-center justify-between gap-4 cursor-pointer outline-none data-[highlighted]:bg-[var(--secondary)]"
                  >
                    <Select.ItemText>{opt.label}</Select.ItemText>
                    <Select.ItemIndicator>
                      <Check size={12} />
                    </Select.ItemIndicator>
                  </Select.Item>
                ))}
              </Select.Viewport>
            </Select.Content>
          </Select.Portal>
        </Select.Root>

        <button
          type="button"
          disabled={loading}
          onClick={() => void runActiveLab(activeLab)}
          className="h-8 px-3 rounded-lg text-xs font-medium flex items-center gap-1.5"
          style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
        >
          <Play size={11} weight="fill" />
          <span>{loading ? "..." : "Run"}</span>
        </button>
      </div>

      {/* Lab Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
        {activeLab === "repo-xray" && (
          <div className="space-y-3">
            <div className="flex gap-2">
              <input
                value={customRepoRoot}
                onChange={(e) => setCustomRepoRoot(e.target.value)}
                placeholder="Optional local repo path (defaults to RHENIUM/)"
                className="flex-1 px-2.5 py-1.5 rounded-lg border bg-transparent font-mono outline-none"
                style={{ borderColor: "var(--border-hairline)" }}
              />
            </div>

            {xrayData && (
              <>
                <div className="grid grid-cols-3 gap-2">
                  {[
                    { k: "Files", v: String(xrayData.total_files ?? 0) },
                    { k: "Lines of Code", v: Number(xrayData.total_loc ?? 0).toLocaleString() },
                    { k: "Cycles", v: String((xrayData.cycles as unknown[] | undefined)?.length ?? 0) },
                  ].map((stat) => (
                    <div
                      key={stat.k}
                      className="p-2.5 rounded-xl border"
                      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                    >
                      <div style={{ color: "var(--text-muted)" }}>{stat.k}</div>
                      <div className="text-base font-semibold font-mono mt-0.5">{stat.v}</div>
                    </div>
                  ))}
                </div>

                {/* SVG Dependency & Blast-Radius Graph */}
                {graph && graph.nodes.length > 0 && (
                  <div className="p-2.5 rounded-xl border" style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}>
                    <div className="font-semibold mb-2">Dependency & Blast-Radius Graph (Top {graph.nodes.length} Files)</div>
                    <svg width="100%" viewBox="0 0 360 190">
                      {graph.nodes.map((n, i) => {
                        const angle = (i / graph.nodes.length) * Math.PI * 2;
                        const x = 180 + Math.cos(angle) * 120;
                        const y = 95 + Math.sin(angle) * 68;
                        const r = Math.min(14, 5 + n.blast_radius * 1.4);
                        return (
                          <g key={n.id}>
                            <circle cx={x} cy={y} r={r} fill="var(--primary)" opacity={0.85} />
                            <text x={x} y={y + r + 10} textAnchor="middle" fontSize="8" fill="var(--text-muted)">
                              {n.label.slice(0, 14)}
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                  </div>
                )}

                {/* Hotspots Table */}
                <div className="space-y-1">
                  <div className="font-semibold" style={{ color: "var(--text-muted)" }}>
                    Hotspot Centrality & Blast Radius
                  </div>
                  {(xrayData.hotspots as { path: string; in_degree: number; out_degree: number; blast_radius: number }[] | undefined)?.slice(0, 8).map((h) => (
                    <div
                      key={h.path}
                      className="px-2.5 py-1.5 rounded-lg border flex items-center justify-between font-mono text-[11px]"
                      style={{ borderColor: "var(--border-hairline)" }}
                    >
                      <span className="truncate">{h.path}</span>
                      <span className="shrink-0 ms-2" style={{ color: "var(--text-muted)" }}>
                        in:{h.in_degree} out:{h.out_degree}
                      </span>
                    </div>
                  ))}
                </div>

                {/* Test Coverage & Doc Drift */}
                <div className="grid grid-cols-2 gap-2">
                  <div className="p-2.5 rounded-xl border" style={{ borderColor: "var(--border-hairline)" }}>
                    <div className="font-semibold">Test Coverage Map</div>
                    <div className="font-mono mt-1" style={{ color: "var(--text-muted)" }}>
                      {(xrayData.test_coverage_map as { test_files: number; source_files: number } | undefined)?.test_files ?? 0} test files /{" "}
                      {(xrayData.test_coverage_map as { source_files: number } | undefined)?.source_files ?? 0} source files
                    </div>
                  </div>
                  <div className="p-2.5 rounded-xl border" style={{ borderColor: "var(--border-hairline)" }}>
                    <div className="font-semibold">README Doc Drift</div>
                    <div className="font-mono mt-1" style={{ color: "var(--text-muted)" }}>
                      {(xrayData.doc_drift as unknown[] | undefined)?.length ?? 0} stale refs
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {activeLab === "privacy-audit" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">{copy.labPrivacyAudit}</div>
            <div className="space-y-2">
              <input
                value={auditQuery}
                onChange={(e) => setAuditQuery(e.target.value)}
                placeholder="Search across rhenium.db, Memory, Media Vault & logs..."
                className="w-full px-2.5 py-2 rounded-lg border bg-transparent outline-none"
                style={{ borderColor: "var(--border-hairline)" }}
              />
              <input
                value={auditTarget}
                onChange={(e) => setAuditTarget(e.target.value)}
                placeholder="Optional relative path inside RHENIUM/ to verify deletion..."
                className="w-full px-2.5 py-2 rounded-lg border bg-transparent font-mono outline-none"
                style={{ borderColor: "var(--border-hairline)" }}
              />
            </div>

            {auditData && (
              <div className="space-y-2">
                {(auditData.verdicts as { store: string; target: string; verdict: string; detail: string }[] | undefined)?.map((v, i) => (
                  <div
                    key={i}
                    className="p-3 rounded-xl border space-y-1"
                    style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-medium truncate">{v.target}</span>
                      <span className="font-mono text-[10px] px-2 py-0.5 rounded-full font-semibold" style={{ backgroundColor: "var(--secondary)" }}>
                        {v.verdict}
                      </span>
                    </div>
                    <div style={{ color: "var(--text-muted)" }}>{v.detail}</div>
                  </div>
                ))}
                {(auditData.hits as { store: string; label: string; verdict: string }[] | undefined)?.map((h, i) => (
                  <div
                    key={i}
                    className="px-3 py-2 rounded-lg border flex items-center justify-between gap-2 font-mono text-[11px]"
                    style={{ borderColor: "var(--border-hairline)" }}
                  >
                    <span className="truncate">{h.store}: {h.label}</span>
                    <span>{h.verdict}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeLab === "agent-autopsy" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">{copy.labAgentAutopsy}</div>
            {autopsyData?.empty ? (
              <div className="p-4 rounded-xl border text-center space-y-1" style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}>
                <div className="font-medium">No recorded runs yet</div>
                <div style={{ color: "var(--text-muted)" }}>{String(autopsyData.message)}</div>
              </div>
            ) : autopsyData ? (
              <div className="space-y-2">
                <div className="font-medium">{String(autopsyData.title)}</div>
                {Boolean(autopsyData.first_divergence) && (
                  <div className="p-3 rounded-xl border space-y-1" style={{ backgroundColor: "var(--secondary)", borderColor: "var(--border-strong)" }}>
                    <div className="font-semibold">First Point of Divergence</div>
                    <div className="font-mono text-[11px]">
                      Step #{(autopsyData.first_divergence as { step: number }).step}
                    </div>
                  </div>
                )}
                {(autopsyData.events as { step: number; phase: string; label: string; variants: number; steered: boolean }[] | undefined)?.map((ev) => (
                  <div
                    key={ev.step}
                    className="p-2.5 rounded-xl border flex items-center justify-between gap-2"
                    style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
                  >
                    <div className="min-w-0">
                      <div className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                        #{ev.step} · {ev.phase} {ev.steered ? "· STEERED" : ""}
                      </div>
                      <div dir="auto" className="truncate mt-0.5 bidi-auto">{ev.label}</div>
                    </div>
                    <span className="font-mono text-[10px] shrink-0">{ev.variants} br</span>
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        )}

        {activeLab === "prompt-compiler" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">{copy.labPromptCompiler}</div>
            <textarea
              dir="auto"
              rows={4}
              value={compilerInput}
              onChange={(e) => setCompilerInput(e.target.value)}
              className="w-full rounded-xl border p-2.5 font-mono text-xs bg-transparent outline-none bidi-auto"
              style={{ borderColor: "var(--border-strong)" }}
            />
            {compilerData && (
              <div className="space-y-2">
                <div className="font-mono text-xs px-2.5 py-1 rounded-lg inline-block" style={{ backgroundColor: "var(--secondary)" }}>
                  Status: {String(compilerData.status)}
                </div>
                {(compilerData.contradictions as { title: string; clause_a: string; clause_b: string; explanation: string }[] | undefined)?.map((c, idx) => (
                  <div key={idx} className="p-3 rounded-xl border space-y-1" style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-strong)" }}>
                    <div className="font-semibold">{c.title}</div>
                    <div style={{ color: "var(--text-muted)" }}>{c.explanation}</div>
                    <div className="font-mono text-[11px]">“{c.clause_a}” ⇄ “{c.clause_b}”</div>
                  </div>
                ))}
                <pre className="p-2.5 rounded-xl border font-mono text-[11px] overflow-x-auto" style={{ borderColor: "var(--border-hairline)" }}>
                  {JSON.stringify(compilerData.ir, null, 2)}
                </pre>
              </div>
            )}
          </div>
        )}

        {activeLab === "model-diff" && (
          <div className="space-y-3">
            <div className="font-semibold text-sm">{copy.labModelDiff}</div>
            <textarea
              dir="auto"
              rows={2}
              value={diffPrompt}
              onChange={(e) => setDiffPrompt(e.target.value)}
              className="w-full rounded-xl border p-2.5 bg-transparent outline-none bidi-auto"
              style={{ borderColor: "var(--border-hairline)" }}
            />
            {liveChatModels.length > 0 && (
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={diffModelA}
                  onChange={(e) => setDiffModelA(e.target.value)}
                  className="px-2 py-1.5 rounded-lg border bg-transparent font-mono"
                  style={{ borderColor: "var(--border-hairline)" }}
                >
                  {liveChatModels.map((m) => (
                    <option key={m.id} value={m.id}>{m.name}</option>
                  ))}
                </select>
                <select
                  value={diffModelB}
                  onChange={(e) => setDiffModelB(e.target.value)}
                  className="px-2 py-1.5 rounded-lg border bg-transparent font-mono"
                  style={{ borderColor: "var(--border-hairline)" }}
                >
                  {liveChatModels.map((m) => (
                    <option key={m.id} value={m.id}>{m.name}</option>
                  ))}
                </select>
              </div>
            )}

            {diffData?.offline ? (
              <div className="p-3.5 rounded-xl border flex items-start gap-2.5" style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-strong)" }}>
                <WarningCircle size={18} className="text-amber-500 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <div className="font-semibold">{copy.offlineTitle}</div>
                  <div style={{ color: "var(--text-muted)" }}>{String(diffData.message)}</div>
                </div>
              </div>
            ) : diffData ? (
              <div className="space-y-2">
                <div className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                  Mode: {String(diffData.comparison_mode)} · Divergence: {String(diffData.divergence_score)} · ΔLatency: {String(diffData.latency_delta_ms)}ms
                </div>
                {(["model_a", "model_b"] as const).map((k) => {
                  const entry = diffData[k] as { id: string; output: string; latency_ms: number; tokens: number } | undefined;
                  if (!entry) return null;
                  return (
                    <div key={k} className="p-3 rounded-xl border space-y-1" style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}>
                      <div className="flex items-center justify-between font-mono text-[11px]">
                        <strong>{entry.id}</strong>
                        <span>{entry.latency_ms}ms · {entry.tokens} tok</span>
                      </div>
                      <pre dir="auto" className="whitespace-pre-wrap text-xs m-0 font-sans bidi-auto">{entry.output}</pre>
                    </div>
                  );
                })}
              </div>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
}
