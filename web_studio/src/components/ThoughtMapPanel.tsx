import { useEffect, useState } from "react";
import { ArrowCounterClockwise, Play, Plus, Trash, X } from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";

interface ThoughtNode {
  id: number;
  text: string;
  pruned: boolean;
}

export function ThoughtMapPanel({ messageId }: { messageId: string }) {
  const { lang, messages, continueFromThoughtMap, setContextPanel } = useStore();
  const msg = messages.find((m) => m.id === messageId);
  const variant = msg?.variants?.[msg.activeVariant ?? 0];

  const [nodes, setNodes] = useState<ThoughtNode[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [constraints, setConstraints] = useState<string[]>([]);
  const [constraintInput, setConstraintInput] = useState("");

  useEffect(() => {
    const rawSteps =
      variant?.thinkingSteps && variant.thinkingSteps.length > 0
        ? variant.thinkingSteps
        : variant?.thinkingRaw
        ? variant.thinkingRaw
            .split("\n")
            .map((s) => s.trim())
            .filter(Boolean)
        : ["Analyze the user's request", "Structure a clear, accurate response"];
    const built = rawSteps.map((text, idx) => ({ id: idx + 1, text, pruned: false }));
    setNodes(built);
    setSelectedId(built[0]?.id ?? null);
  }, [messageId, variant?.branchId]);

  const selected = nodes.find((n) => n.id === selectedId) ?? null;

  const addConstraint = () => {
    const c = constraintInput.trim();
    if (!c) return;
    setConstraints((prev) => [...prev, c]);
    setConstraintInput("");
  };

  const handleContinue = async () => {
    const activeSteps = nodes.filter((n) => !n.pruned && n.text.trim()).map((n) => n.text.trim());
    setContextPanel(null);
    await continueFromThoughtMap(messageId, activeSteps, constraints);
  };

  // Spaced SVG layout (zero overlapping nodes: 92px vertical stride, 300px card width)
  const nodeW = 300;
  const nodeH = 54;
  const strideY = 82;
  const svgHeight = Math.max(220, nodes.length * strideY + 40);

  return (
    <div className="h-full flex flex-col bg-[var(--bg)]">
      <div className="px-4 py-3 border-b border-[var(--border-hairline)]">
        <p className="text-[12.5px] text-[var(--text-muted)] m-0">{t(lang, "thoughtMapSubtitle")}</p>
      </div>

      {/* Spaced interactive SVG tree */}
      <div className="flex-1 overflow-auto p-4 bg-[var(--surface-elevated)]">
        <svg
          width="100%"
          viewBox={`0 0 360 ${svgHeight}`}
          className="mx-auto block max-w-[360px]"
          role="img"
          aria-label={t(lang, "thoughtMap")}
        >
          {nodes.map((node, i) => {
            const x = 30;
            const y = 18 + i * strideY;
            const isSel = node.id === selectedId;
            return (
              <g key={node.id}>
                {i > 0 && (
                  <line
                    x1={x + nodeW / 2}
                    y1={y - (strideY - nodeH)}
                    x2={x + nodeW / 2}
                    y2={y}
                    stroke="var(--border-strong)"
                    strokeWidth={1.5}
                    strokeDasharray={node.pruned ? "4 4" : undefined}
                  />
                )}
                <g
                  onClick={() => setSelectedId(node.id)}
                  className="cursor-pointer"
                  opacity={node.pruned ? 0.42 : 1}
                >
                  <rect
                    x={x}
                    y={y}
                    width={nodeW}
                    height={nodeH}
                    rx={12}
                    fill={isSel ? "var(--secondary)" : "var(--bg)"}
                    stroke={isSel ? "var(--primary)" : "var(--border-strong)"}
                    strokeWidth={isSel ? 1.8 : 1}
                  />
                  <circle cx={x + 22} cy={y + nodeH / 2} r={10} fill="var(--secondary)" />
                  <text
                    x={x + 22}
                    y={y + nodeH / 2 + 4}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="600"
                    fill="var(--text)"
                  >
                    {node.id}
                  </text>
                  <text
                    x={x + 42}
                    y={y + nodeH / 2 + 4}
                    fontSize="12"
                    fill="var(--text)"
                    textDecoration={node.pruned ? "line-through" : undefined}
                  >
                    {node.text.length > 34 ? `${node.text.slice(0, 34)}…` : node.text}
                  </text>
                </g>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Selected node editor + constraints */}
      <div className="p-4 border-t border-[var(--border-hairline)] space-y-3 bg-[var(--bg)]">
        {selected && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11.5px] font-medium text-[var(--text-muted)] tabular-nums">
                #{selected.id}
              </span>
              <button
                type="button"
                onClick={() =>
                  setNodes((prev) =>
                    prev.map((n) => (n.id === selected.id ? { ...n, pruned: !n.pruned } : n))
                  )
                }
                className="inline-flex items-center gap-1 text-[11.5px] text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
              >
                {selected.pruned ? <ArrowCounterClockwise size={12} /> : <Trash size={12} />}
                <span>{selected.pruned ? t(lang, "restoreNode") : t(lang, "pruneNode")}</span>
              </button>
            </div>
            <textarea
              rows={2}
              value={selected.text}
              onChange={(e) =>
                setNodes((prev) =>
                  prev.map((n) => (n.id === selected.id ? { ...n, text: e.target.value } : n))
                )
              }
              className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface-elevated)] px-2.5 py-2 text-[13px] text-[var(--text)] focus:outline-none bidi-auto"
            />
          </div>
        )}

        {/* Steering constraints */}
        <div className="space-y-1.5">
          <div className="flex gap-1.5">
            <input
              type="text"
              value={constraintInput}
              onChange={(e) => setConstraintInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && addConstraint()}
              placeholder={t(lang, "addConstraint")}
              className="flex-1 h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-2.5 text-[12.5px] focus:outline-none"
            />
            <button
              type="button"
              onClick={addConstraint}
              className="h-8 px-2.5 rounded-lg border border-[var(--border-hairline)] hover:bg-[var(--surface-subtle)] cursor-pointer"
            >
              <Plus size={14} />
            </button>
          </div>
          {constraints.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {constraints.map((c, idx) => (
                <span
                  key={idx}
                  className="inline-flex items-center gap-1 rounded-full bg-[var(--secondary)] px-2 py-0.5 text-[11.5px]"
                >
                  <span>{c}</span>
                  <button
                    type="button"
                    onClick={() => setConstraints((prev) => prev.filter((_, i) => i !== idx))}
                    className="cursor-pointer"
                  >
                    <X size={10} />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={() => void handleContinue()}
          className="w-full h-9 rounded-xl bg-[var(--primary)] text-[var(--primary-fg)] text-[13px] font-medium flex items-center justify-center gap-1.5 hover:opacity-90 transition-opacity cursor-pointer"
        >
          <Play size={14} weight="fill" />
          <span>{t(lang, "continueFromHere")}</span>
        </button>
      </div>
    </div>
  );
}
