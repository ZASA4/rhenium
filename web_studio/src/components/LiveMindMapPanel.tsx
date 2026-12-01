import * as Collapsible from "@radix-ui/react-collapsible";
import {
  ArrowsOutSimple,
  CaretDown,
  GitBranch,
  ListBullets,
  PauseCircle,
  PencilSimpleLine,
  Play,
  Plus,
  Sparkle,
  Trash,
} from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { AssistantVariant, MindMapNode } from "../types";

export function LiveMindMapPanel({
  messageId,
  variant,
  isStreaming,
  inCanvas = false,
}: {
  messageId: string;
  variant: AssistantVariant;
  isStreaming: boolean;
  inCanvas?: boolean;
}) {
  const {
    lang,
    interveningMessageId,
    pauseAndIntervene,
    clearIntervention,
    resumeFromMindMap,
    openMindMapInCanvas,
  } = useRheniumStore();
  const copy = t(lang);

  const [open, setOpen] = useState(isStreaming || inCanvas);
  const [viewMode, setViewMode] = useState<"steps" | "graph">(inCanvas ? "graph" : "steps");
  const [editing, setEditing] = useState(false);
  const [editableNodes, setEditableNodes] = useState<MindMapNode[]>([]);
  const [constraints, setConstraints] = useState<string[]>([]);
  const [newConstraint, setNewConstraint] = useState("");
  const [draftPrefix, setDraftPrefix] = useState("");

  const isInterveningHere = interveningMessageId === messageId;

  const baseNodes: MindMapNode[] =
    variant.thinkingNodes && variant.thinkingNodes.length > 0
      ? variant.thinkingNodes
      : variant.thinkingSteps.map((s, idx) => ({
          id: `step_${idx}`,
          kind: "reasoning" as const,
          text: s,
          steered: variant.steered,
        }));

  useEffect(() => {
    if (isStreaming) setOpen(true);
  }, [isStreaming]);

  useEffect(() => {
    if (isInterveningHere) {
      setEditableNodes(
        baseNodes.length > 0
          ? baseNodes
          : [{ id: "node_0", kind: "reasoning", text: "Direct reasoning path" }]
      );
      setConstraints(variant.steeringConstraints ?? []);
      setDraftPrefix(variant.content ?? "");
      setEditing(true);
      setOpen(true);
    }
  }, [isInterveningHere]);

  const beginEdit = () => {
    if (isStreaming) {
      pauseAndIntervene(messageId);
      return;
    }
    setEditableNodes(
      baseNodes.length > 0
        ? baseNodes
        : [{ id: "node_0", kind: "reasoning", text: "Direct reasoning path" }]
    );
    setConstraints(variant.steeringConstraints ?? []);
    setDraftPrefix(variant.content ?? "");
    setEditing(true);
    setOpen(true);
  };

  const handleResume = async () => {
    setEditing(false);
    await resumeFromMindMap(messageId, editableNodes, constraints, draftPrefix);
  };

  const renderGraph = (nodes: MindMapNode[]) => {
    const rowH = 56;
    const svgH = Math.max(170, (nodes.length + 2) * rowH);
    const cx = 190;
    return (
      <div className="overflow-x-auto rounded-lg border p-2" style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}>
        <svg width="100%" viewBox={`0 0 380 ${svgH}`} className="min-w-[340px]">
          {/* Root Prompt Node */}
          <rect x={cx - 86} y={10} width={172} height={30} rx={8} fill="var(--primary)" />
          <text x={cx} y={29} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--primary-fg)">
            Prompt Root
          </text>

          {nodes.map((node, idx) => {
            const y = 62 + idx * rowH;
            const prevY = idx === 0 ? 40 : 62 + (idx - 1) * rowH + 34;
            return (
              <g key={node.id} onClick={beginEdit} style={{ cursor: "pointer" }}>
                <line x1={cx} y1={prevY} x2={cx} y2={y} stroke="var(--border-strong)" strokeWidth="1.5" />
                <rect
                  x={28}
                  y={y}
                  width={324}
                  height={34}
                  rx={8}
                  fill={node.steered ? "var(--secondary)" : "var(--surface-elevated)"}
                  stroke={node.steered ? "var(--primary)" : "var(--border-strong)"}
                  strokeWidth={node.steered ? "1.5" : "1"}
                />
                <text x={40} y={y + 21} fontSize="11" fill="var(--text)">
                  {`${idx + 1}. ${node.text.slice(0, 44)}${node.text.length > 44 ? "…" : ""}`}
                </text>
              </g>
            );
          })}

          {/* Response Synthesis Leaf */}
          {(() => {
            const y = 62 + nodes.length * rowH;
            const prevY = nodes.length === 0 ? 40 : 62 + (nodes.length - 1) * rowH + 34;
            return (
              <g>
                <line x1={cx} y1={prevY} x2={cx} y2={y} stroke="var(--border-strong)" strokeWidth="1.5" strokeDasharray="3 3" />
                <rect x={cx - 95} y={y} width={190} height={30} rx={8} fill="var(--secondary)" stroke="var(--border-hairline)" />
                <text x={cx} y={y + 19} textAnchor="middle" fontSize="11" fontWeight="500" fill="var(--text)">
                  {isStreaming ? copy.thinkingStreaming : "Response Synthesis"}
                </text>
              </g>
            );
          })()}
        </svg>
      </div>
    );
  };

  if (baseNodes.length === 0 && !variant.thinkingLiveBuffer && !isStreaming && !editing && !inCanvas) {
    return null;
  }

  return (
    <Collapsible.Root
      open={inCanvas ? true : open}
      onOpenChange={setOpen}
      className="mb-3 rounded-xl border overflow-hidden"
      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
    >
      <div className="px-3 py-2 flex items-center justify-between gap-2 flex-wrap">
        <Collapsible.Trigger className="flex items-center gap-2 text-xs font-medium cursor-pointer text-start">
          <Sparkle size={14} weight="duotone" style={{ color: "var(--accent)" }} />
          <span>{isStreaming && !variant.content ? copy.thinkingStreaming : copy.thinkingProcess}</span>
          <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
            ({baseNodes.length})
          </span>
          {variant.steered && (
            <span
              className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              {copy.steeredBadge}
            </span>
          )}
          {variant.interrupted && (
            <span
              className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full"
              style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
            >
              {copy.interruptedBadge}
            </span>
          )}
          {!inCanvas && (
            <CaretDown
              size={12}
              className={`transition-transform ${open ? "rotate-0" : "-rotate-90"}`}
              style={{ color: "var(--text-muted)" }}
            />
          )}
        </Collapsible.Trigger>

        <div className="flex items-center gap-1.5">
          {/* Step List vs Mind-Map View Switcher */}
          <div className="flex items-center p-0.5 rounded-md text-[11px]" style={{ backgroundColor: "var(--secondary)" }}>
            <button
              type="button"
              onClick={() => setViewMode("steps")}
              className="px-2 py-0.5 rounded flex items-center gap-1"
              style={{
                backgroundColor: viewMode === "steps" ? "var(--bg)" : "transparent",
                color: viewMode === "steps" ? "var(--text)" : "var(--text-muted)",
              }}
            >
              <ListBullets size={11} />
              <span>{copy.stepListView}</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode("graph")}
              className="px-2 py-0.5 rounded flex items-center gap-1"
              style={{
                backgroundColor: viewMode === "graph" ? "var(--bg)" : "transparent",
                color: viewMode === "graph" ? "var(--text)" : "var(--text-muted)",
              }}
            >
              <GitBranch size={11} />
              <span>{copy.mindMapView}</span>
            </button>
          </div>

          {!inCanvas && (
            <button
              type="button"
              onClick={() => openMindMapInCanvas(messageId)}
              className="h-6 w-6 rounded-md flex items-center justify-center border"
              style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)", color: "var(--text-muted)" }}
              title={copy.expandCanvas}
            >
              <ArrowsOutSimple size={12} />
            </button>
          )}

          {/* True Mid-Generation Pause & Intervene OR Post-Generation Edit */}
          {isStreaming ? (
            <button
              type="button"
              onClick={() => pauseAndIntervene(messageId)}
              className="px-2.5 py-1 rounded-md text-[11px] font-semibold flex items-center gap-1"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              <PauseCircle size={13} weight="fill" />
              <span>{copy.pauseIntervene}</span>
            </button>
          ) : (
            !editing && (
              <button
                type="button"
                onClick={beginEdit}
                className="px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 border"
                style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)", color: "var(--text)" }}
              >
                <PencilSimpleLine size={12} />
                <span>{copy.pauseIntervene}</span>
              </button>
            )
          )}
        </div>
      </div>

      <Collapsible.Content className="px-3 pb-3 pt-2 border-t space-y-2.5" style={{ borderColor: "var(--border-hairline)" }}>
        {editing ? (
          <div className="space-y-3">
            {/* Editable Reasoning Nodes */}
            <div className="space-y-1.5">
              {editableNodes.map((node, idx) => (
                <div key={node.id} className="flex items-start gap-1.5">
                  <span className="font-mono text-[11px] pt-2 opacity-60">{idx + 1}.</span>
                  <input
                    dir="auto"
                    value={node.text}
                    onChange={(e) =>
                      setEditableNodes((prev) =>
                        prev.map((n) => (n.id === node.id ? { ...n, text: e.target.value, steered: true } : n))
                      )
                    }
                    className="flex-1 text-xs px-2.5 py-1.5 rounded-lg border bg-transparent outline-none bidi-auto"
                    style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-strong)" }}
                  />
                  <button
                    type="button"
                    onClick={() => setEditableNodes((prev) => prev.filter((n) => n.id !== node.id))}
                    className="p-1.5 rounded-md opacity-65 hover:opacity-100"
                    title="Prune node"
                  >
                    <Trash size={13} />
                  </button>
                </div>
              ))}
              <button
                type="button"
                onClick={() =>
                  setEditableNodes((prev) => [
                    ...prev,
                    { id: `node_${Date.now()}`, kind: "decision", text: "", steered: true },
                  ])
                }
                className="text-[11px] px-2 py-1 rounded-md flex items-center gap-1"
                style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
              >
                <Plus size={11} />
                <span>Add Reasoning Node</span>
              </button>
            </div>

            {/* Steering Constraints */}
            <div className="space-y-1.5 pt-2 border-t" style={{ borderColor: "var(--border-hairline)" }}>
              <div className="text-[11px] font-semibold" style={{ color: "var(--text-muted)" }}>
                {copy.addConstraint}
              </div>
              <div className="flex gap-1.5">
                <input
                  dir="auto"
                  value={newConstraint}
                  onChange={(e) => setNewConstraint(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && newConstraint.trim()) {
                      setConstraints((prev) => [...prev, newConstraint.trim()]);
                      setNewConstraint("");
                    }
                  }}
                  placeholder='e.g. "Use method X", "Reject assumption Y"'
                  className="flex-1 text-xs px-2.5 py-1.5 rounded-lg border bg-transparent outline-none bidi-auto"
                  style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
                />
                <button
                  type="button"
                  onClick={() => {
                    if (!newConstraint.trim()) return;
                    setConstraints((prev) => [...prev, newConstraint.trim()]);
                    setNewConstraint("");
                  }}
                  className="px-2.5 rounded-lg text-xs font-medium"
                  style={{ backgroundColor: "var(--secondary)" }}
                >
                  +
                </button>
              </div>
              {constraints.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {constraints.map((c, i) => (
                    <span
                      key={i}
                      dir="auto"
                      className="text-[11px] px-2 py-0.5 rounded-full flex items-center gap-1 bidi-auto"
                      style={{ backgroundColor: "var(--secondary)" }}
                    >
                      <span>{c}</span>
                      <button type="button" onClick={() => setConstraints((prev) => prev.filter((_, idx) => idx !== i))}>
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Optional Draft Response Prefix */}
            <div className="space-y-1">
              <div className="text-[11px] font-semibold" style={{ color: "var(--text-muted)" }}>
                {copy.draftReplyLabel}
              </div>
              <textarea
                dir="auto"
                rows={2}
                value={draftPrefix}
                onChange={(e) => setDraftPrefix(e.target.value)}
                className="w-full text-xs p-2 rounded-lg border bg-transparent outline-none resize-y bidi-auto"
                style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
              />
            </div>

            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setEditing(false);
                  clearIntervention();
                }}
                className="px-2.5 py-1.5 rounded-lg text-xs border"
                style={{ borderColor: "var(--border-hairline)", color: "var(--text-muted)" }}
              >
                {copy.cancel}
              </button>
              <button
                type="button"
                onClick={() => void handleResume()}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5"
                style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
              >
                <Play size={12} weight="fill" />
                <span>{copy.resumeFromNode}</span>
              </button>
            </div>
          </div>
        ) : viewMode === "graph" ? (
          renderGraph(baseNodes)
        ) : (
          <div className="space-y-1.5">
            <ol className="space-y-1.5 ps-4 m-0 text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
              {baseNodes.map((node) => (
                <li
                  key={node.id}
                  dir="auto"
                  onClick={beginEdit}
                  className="cursor-pointer hover:opacity-100 bidi-auto"
                  title="Click to intervene at this node"
                >
                  {node.text}
                </li>
              ))}
            </ol>
            {variant.thinkingLiveBuffer && (
              <div dir="auto" className="text-xs italic opacity-75 ps-4 bidi-auto">
                {variant.thinkingLiveBuffer}
              </div>
            )}
          </div>
        )}
      </Collapsible.Content>
    </Collapsible.Root>
  );
}
