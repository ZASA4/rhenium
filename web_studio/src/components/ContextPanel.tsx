import { useMemo, useState } from "react";
import { Check, Code, Copy, DownloadSimple, Eye, GitDiff, X } from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";
import { ThoughtMapPanel } from "./ThoughtMapPanel";
import { VideoStudioPanel } from "./VideoStudioPanel";

function buildPreviewDoc(language: string, code: string): string {
  if (language === "svg") {
    return `<!doctype html><html><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#fff;">${code}</body></html>`;
  }
  if (language === "mermaid") {
    // Clean safe preformatted diagram view with zero external network calls (strict air-gap)
    const escaped = code.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return `<!doctype html><html><body style="margin:0;padding:24px;font-family:ui-monospace,monospace;background:#f8f9fb;color:#090a0d;"><pre style="white-space:pre-wrap;line-height:1.6;">${escaped}</pre></body></html>`;
  }
  return code;
}

export function ContextPanel() {
  const { lang, contextPanel, setContextPanel, composerMode, mediaItems } = useStore();
  const [tab, setTab] = useState<"preview" | "code" | "diff">("code");
  const [copied, setCopied] = useState(false);

  const canPreview = useMemo(() => {
    if (!contextPanel || contextPanel.kind !== "artifact") return false;
    return ["html", "svg", "mermaid"].includes(contextPanel.artifact.language);
  }, [contextPanel]);

  if (!contextPanel) return null;

  const activeStudioMedia =
    contextPanel.kind === "video" && contextPanel.mediaId
      ? mediaItems.find((m) => m.id === contextPanel.mediaId)
      : null;
  const isImageStudio =
    contextPanel.kind === "video" &&
    (activeStudioMedia ? activeStudioMedia.kind === "image" : composerMode === "image");

  const title =
    contextPanel.kind === "artifact"
      ? contextPanel.artifact.title
      : contextPanel.kind === "thought"
      ? t(lang, "thoughtMap")
      : isImageStudio
      ? (lang === "ar" ? "استوديو الصور" : "Image Studio")
      : (lang === "ar" ? "استوديو الفيديو" : "Video Studio");

  const isVideo = contextPanel.kind === "video";

  const handleCopy = async (code: string) => {
    await navigator.clipboard.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  const handleDownload = (filename: string, code: string) => {
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <aside
      className={`w-[46%] max-w-[600px] min-w-[360px] shrink-0 h-full flex flex-col border-s ${
        isVideo
          ? "video-studio-surface border-white/10"
          : "bg-[var(--bg)] border-[var(--border-hairline)]"
      }`}
    >
      {/* Clean header with subtle × close button */}
      <div
        className={`h-12 shrink-0 px-4 flex items-center justify-between border-b ${
          isVideo ? "border-white/10" : "border-[var(--border-hairline)]"
        }`}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[13.5px] font-medium truncate">{title}</span>
          {contextPanel.kind === "artifact" && (
            <div className="inline-flex items-center rounded-lg bg-[var(--surface-subtle)] p-0.5 ms-2">
              {canPreview && (
                <button
                  type="button"
                  onClick={() => setTab("preview")}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11.5px] cursor-pointer ${
                    tab === "preview" ? "bg-[var(--bg)] text-[var(--text)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                  }`}
                >
                  <Eye size={12} />
                  <span>{t(lang, "preview")}</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setTab("code")}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11.5px] cursor-pointer ${
                  tab === "code" ? "bg-[var(--bg)] text-[var(--text)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                }`}
              >
                <Code size={12} />
                <span>{t(lang, "code")}</span>
              </button>
              {contextPanel.artifact.previousCode && (
                <button
                  type="button"
                  onClick={() => setTab("diff")}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11.5px] cursor-pointer ${
                    tab === "diff" ? "bg-[var(--bg)] text-[var(--text)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                  }`}
                >
                  <GitDiff size={12} />
                  <span>{t(lang, "diff")}</span>
                </button>
              )}
            </div>
          )}
        </div>

        <div className="flex items-center gap-1">
          {contextPanel.kind === "artifact" && (
            <>
              <button
                type="button"
                onClick={() => void handleCopy(contextPanel.artifact.code)}
                title={t(lang, "copy")}
                className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
              >
                {copied ? <Check size={14} /> : <Copy size={14} />}
              </button>
              <button
                type="button"
                onClick={() =>
                  handleDownload(
                    `artifact.${contextPanel.artifact.language || "txt"}`,
                    contextPanel.artifact.code
                  )
                }
                title={t(lang, "download")}
                className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
              >
                <DownloadSimple size={14} />
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() => setContextPanel(null)}
            title={t(lang, "close")}
            className={`h-7 w-7 flex items-center justify-center rounded-md cursor-pointer ${
              isVideo
                ? "text-white/60 hover:text-white hover:bg-white/10"
                : "text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)]"
            }`}
          >
            <X size={15} />
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="flex-1 min-h-0 overflow-hidden">
        {contextPanel.kind === "thought" && <ThoughtMapPanel messageId={contextPanel.messageId} />}

        {contextPanel.kind === "video" && <VideoStudioPanel mediaId={contextPanel.mediaId} />}

        {contextPanel.kind === "artifact" && (
          <div className="h-full overflow-auto">
            {tab === "preview" && canPreview ? (
              <iframe
                title={contextPanel.artifact.title}
                sandbox="allow-scripts"
                srcDoc={buildPreviewDoc(contextPanel.artifact.language, contextPanel.artifact.code)}
                className="w-full h-full border-0 bg-white"
              />
            ) : (
              <pre
                dir="ltr"
                className="m-0 p-4 text-[13px] font-mono leading-relaxed text-[var(--text)] bg-[var(--surface-elevated)] min-h-full overflow-x-auto"
              >
                <code>{contextPanel.artifact.code}</code>
              </pre>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
