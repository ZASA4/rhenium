import {
  Check,
  Code,
  Copy,
  DownloadSimple,
  Eye,
  FilmStrip,
  Flask,
  GitBranch,
  GitDiff,
  X,
} from "@phosphor-icons/react";
import { motion } from "framer-motion";
import { useState } from "react";
import { Streamdown } from "streamdown";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import { ForensicLabsPanel } from "./ForensicLabsPanel";
import { LiveMindMapPanel } from "./LiveMindMapPanel";
import { VideoStudioCanvas } from "./VideoStudioCanvas";

function CodeDocsCanvas() {
  const { codeTabs, activeCodeTabId, setActiveCodeTabId, updateCodeTab, closeCodeTab } = useRheniumStore();
  const [subView, setSubView] = useState<"edit" | "preview" | "diff">("edit");
  const [copied, setCopied] = useState(false);

  const activeTab = codeTabs.find((tab) => tab.id === activeCodeTabId) ?? codeTabs[0] ?? null;

  const handleCopy = () => {
    if (!activeTab) return;
    void navigator.clipboard.writeText(activeTab.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  const handleDownload = () => {
    if (!activeTab) return;
    const blob = new Blob([activeTab.content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = activeTab.title;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="h-full flex flex-col overflow-hidden">
      <div
        className="px-2.5 py-1.5 border-b flex items-center justify-between gap-2"
        style={{ borderColor: "var(--border-hairline)", backgroundColor: "var(--surface-elevated)" }}
      >
        <div className="flex items-center gap-1 overflow-x-auto min-w-0">
          {codeTabs.map((tab) => {
            const active = tab.id === activeTab?.id;
            return (
              <div
                key={tab.id}
                onClick={() => setActiveCodeTabId(tab.id)}
                className="px-2.5 py-1 rounded-md text-xs font-mono flex items-center gap-1.5 cursor-pointer shrink-0"
                style={{
                  backgroundColor: active ? "var(--bg)" : "transparent",
                  color: active ? "var(--text)" : "var(--text-muted)",
                }}
              >
                <span>{tab.title}</span>
                {codeTabs.length > 1 && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      closeCodeTab(tab.id);
                    }}
                    className="opacity-50 hover:opacity-100"
                  >
                    <X size={11} />
                  </button>
                )}
              </div>
            );
          })}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <div className="flex items-center p-0.5 rounded-md text-[11px]" style={{ backgroundColor: "var(--secondary)" }}>
            {[
              { id: "edit" as const, icon: Code, label: "Edit" },
              { id: "preview" as const, icon: Eye, label: "Preview" },
              { id: "diff" as const, icon: GitDiff, label: "Diff" },
            ].map((v) => {
              const Icon = v.icon;
              return (
                <button
                  key={v.id}
                  type="button"
                  onClick={() => setSubView(v.id)}
                  className="px-2 py-0.5 rounded flex items-center gap-1"
                  style={{
                    backgroundColor: subView === v.id ? "var(--bg)" : "transparent",
                    color: subView === v.id ? "var(--text)" : "var(--text-muted)",
                  }}
                >
                  <Icon size={11} />
                  <span>{v.label}</span>
                </button>
              );
            })}
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="h-7 w-7 rounded-md flex items-center justify-center hover:opacity-80"
            style={{ backgroundColor: "var(--secondary)" }}
          >
            {copied ? <Check size={13} /> : <Copy size={13} />}
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="h-7 w-7 rounded-md flex items-center justify-center hover:opacity-80"
            style={{ backgroundColor: "var(--secondary)" }}
          >
            <DownloadSimple size={13} />
          </button>
        </div>
      </div>

      {activeTab ? (
        <div className="flex-1 overflow-y-auto">
          {subView === "edit" && (
            <textarea
              value={activeTab.content}
              onChange={(e) => updateCodeTab(activeTab.id, e.target.value)}
              spellCheck={false}
              className="w-full h-full p-4 bg-transparent font-mono text-xs leading-relaxed outline-none resize-none"
              style={{ color: "var(--text)" }}
            />
          )}
          {subView === "preview" && (
            <div className="p-4 rhenium-prose">
              <Streamdown>
                {activeTab.language === "markdown"
                  ? activeTab.content
                  : `\`\`\`${activeTab.language}\n${activeTab.content}\n\`\`\``}
              </Streamdown>
            </div>
          )}
          {subView === "diff" && (
            <div className="p-4 font-mono text-xs space-y-1">
              {(() => {
                const orig = (activeTab.originalContent ?? "").split("\n");
                const curr = activeTab.content.split("\n");
                const maxLen = Math.max(orig.length, curr.length);
                return Array.from({ length: maxLen }).map((_, i) => {
                  const a = orig[i];
                  const b = curr[i];
                  if (a === b) {
                    return (
                      <div key={i} className="px-2 py-0.5 opacity-65">
                        {"  "}
                        {b ?? ""}
                      </div>
                    );
                  }
                  return (
                    <div key={i} className="space-y-0.5">
                      {a !== undefined && <div className="px-2 py-0.5 rounded bg-red-500/10 text-red-500">- {a}</div>}
                      {b !== undefined && <div className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-500">+ {b}</div>}
                    </div>
                  );
                });
              })()}
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}

function MindMapCanvasView() {
  const { messages, mindMapCanvasMessageId, streaming } = useRheniumStore();
  const msg =
    messages.find((m) => m.id === mindMapCanvasMessageId) ??
    [...messages].reverse().find((m) => m.role === "assistant");
  const variant = msg?.variants?.[msg.activeVariantIndex ?? 0];

  if (!msg || !variant) {
    return (
      <div className="p-6 text-center text-xs" style={{ color: "var(--text-muted)" }}>
        Start a live reasoning turn to inspect and steer its Mind-Map here.
      </div>
    );
  }
  return (
    <div className="h-full overflow-y-auto p-3.5">
      <LiveMindMapPanel messageId={msg.id} variant={variant} isStreaming={streaming} inCanvas />
    </div>
  );
}

export function RightCanvas() {
  const { lang, canvasOpen, setCanvasOpen, canvasMode, setCanvasMode } = useRheniumStore();
  const copy = t(lang);

  if (!canvasOpen) return null;

  const modes = [
    { id: "code" as const, label: copy.codeDocs, icon: Code },
    { id: "video" as const, label: copy.videoStudio, icon: FilmStrip },
    { id: "labs" as const, label: copy.labs, icon: Flask },
    { id: "mindmap" as const, label: copy.mindMap, icon: GitBranch },
  ];

  const isVideo = canvasMode === "video";

  return (
    <motion.section
      initial={{ width: 0, opacity: 0 }}
      animate={{ width: "44%", opacity: 1 }}
      exit={{ width: 0, opacity: 0 }}
      transition={{ duration: 0.22, ease: "easeOut" }}
      className="h-full min-w-[380px] max-w-[680px] border-s flex flex-col shrink-0 overflow-hidden"
      style={{
        backgroundColor: isVideo ? "var(--vs-bg)" : "var(--bg)",
        color: isVideo ? "var(--vs-text)" : "var(--text)",
        borderColor: isVideo ? "rgba(255,255,255,0.1)" : "var(--border-hairline)",
      }}
    >
      <div
        className="h-[52px] shrink-0 px-3 border-b flex items-center justify-between gap-2"
        style={{ borderColor: isVideo ? "rgba(255,255,255,0.08)" : "var(--border-hairline)" }}
      >
        <div
          className="flex items-center p-0.5 rounded-lg text-xs overflow-x-auto"
          style={{ backgroundColor: isVideo ? "var(--vs-secondary)" : "var(--secondary)" }}
        >
          {modes.map((m) => {
            const Icon = m.icon;
            const active = canvasMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setCanvasMode(m.id)}
                className="px-2 py-1 rounded-md font-medium flex items-center gap-1 shrink-0 transition-colors"
                style={{
                  backgroundColor: active ? (isVideo ? "var(--vs-primary)" : "var(--bg)") : "transparent",
                  color: active ? (isVideo ? "#060709" : "var(--text)") : isVideo ? "var(--vs-accent)" : "var(--text-muted)",
                }}
              >
                <Icon size={12} />
                <span>{m.label}</span>
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => setCanvasOpen(false)}
          className="h-7 w-7 rounded-lg flex items-center justify-center opacity-70 hover:opacity-100 shrink-0"
          title="Close Canvas"
        >
          <X size={15} />
        </button>
      </div>

      <div className="flex-1 overflow-hidden">
        {canvasMode === "code" && <CodeDocsCanvas />}
        {canvasMode === "video" && <VideoStudioCanvas />}
        {canvasMode === "labs" && <ForensicLabsPanel />}
        {canvasMode === "mindmap" && <MindMapCanvasView />}
      </div>
    </motion.section>
  );
}
