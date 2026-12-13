import { useEffect, useMemo, useState } from "react";
import {
  Archive,
  ArrowsClockwise,
  ArrowsInSimple,
  ArrowsOutSimple,
  Check,
  ClockCounterClockwise,
  Code,
  Copy,
  DownloadSimple,
  Eye,
  GitDiff,
  ShieldCheck,
  X,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, authHeaders } from "../lib/api";
import { useStore } from "../store";
import { ThoughtMapPanel } from "./ThoughtMapPanel";
import { VideoStudioPanel } from "./VideoStudioPanel";

interface ArtifactVersionEntry {
  artifact_id: string;
  version: number;
  title: string;
  filename: string;
  size_bytes: number;
  diff_from_prev: string;
  added_lines: number;
  removed_lines: number;
  note: string;
  created_at: number;
}

function buildPreviewDoc(language: string, code: string): string {
  if (language === "svg") {
    return `<!doctype html><html><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#fff;">${code}</body></html>`;
  }
  if (language === "mermaid") {
    const escaped = code.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return `<!doctype html><html><body style="margin:0;padding:24px;font-family:ui-monospace,monospace;background:#f8f9fb;color:#090a0d;"><pre style="white-space:pre-wrap;line-height:1.6;">${escaped}</pre></body></html>`;
  }
  return code;
}

export async function downloadAuthenticatedZipBundle(itemId: string, fallbackName = "rhenium_bundle.zip"): Promise<void> {
  const resp = await fetch(`/api/library/${encodeURIComponent(itemId)}/export-bundle`, { headers: authHeaders() });
  if (!resp.ok) return;
  const blob = await resp.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fallbackName;
  a.click();
  URL.revokeObjectURL(url);
}

export function ContextPanel() {
  const { lang, contextPanel, setContextPanel, composerMode, mediaItems, refreshMedia, openArtifact } = useStore();
  const [tab, setTab] = useState<"preview" | "code" | "history" | "diff">("preview");
  const [copied, setCopied] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [fetchedPreviewHtml, setFetchedPreviewHtml] = useState("");
  const [historyList, setHistoryList] = useState<ArtifactVersionEntry[]>([]);
  const [rollingBack, setRollingBack] = useState<number | null>(null);
  const [pqVerified, setPqVerified] = useState<boolean>(false);

  const canPreview = useMemo(() => {
    if (!contextPanel || contextPanel.kind !== "artifact") return false;
    return ["html", "svg", "mermaid"].includes(contextPanel.artifact.language) || Boolean(contextPanel.artifact.previewUrl);
  }, [contextPanel]);

  const artifactKey = contextPanel?.kind === "artifact" ? contextPanel.artifact.artifactId || contextPanel.artifact.id : "";

  useEffect(() => {
    if (contextPanel?.kind !== "artifact") return;
    setTab(canPreview ? "preview" : "code");
    const art = contextPanel.artifact;
    setPqVerified(Boolean(art.pqVerified));
    if (art.previewUrl) {
      fetch(art.previewUrl, { headers: authHeaders() })
        .then((r) => (r.ok ? r.text() : ""))
        .then((html) => {
          if (html) setFetchedPreviewHtml(html);
        })
        .catch(() => {});
    } else {
      setFetchedPreviewHtml("");
    }
    if (art.artifactId) {
      apiJson<{ versions: ArtifactVersionEntry[] }>(`/api/artifacts/${encodeURIComponent(art.artifactId)}/history`)
        .then((r) => setHistoryList(r.versions ?? []))
        .catch(() => setHistoryList([]));
      const verifyTarget = art.mediaId || art.artifactId;
      apiJson<{ valid: boolean }>(`/api/library/${encodeURIComponent(verifyTarget)}/verify`)
        .then((r) => setPqVerified(Boolean(r.valid)))
        .catch(() => {});
    } else {
      setHistoryList([]);
    }
  }, [contextPanel?.kind, artifactKey, canPreview]);

  useEffect(() => {
    const onMessage = async (ev: MessageEvent) => {
      const msg = ev.data as Record<string, unknown> | null;
      if (!msg || msg.type !== "rhenium:storage" || !msg.artifactId || !msg.reqId) return;
      const artId = encodeURIComponent(String(msg.artifactId));
      const reqId = String(msg.reqId);
      const op = String(msg.op ?? "");
      try {
        let result: unknown = null;
        if (op === "get") {
          const res = await apiJson<{ value: unknown }>(`/api/artifacts/${artId}/storage?key=${encodeURIComponent(String(msg.key ?? ""))}`);
          result = res.value ?? null;
        } else if (op === "set") {
          await apiJson(`/api/artifacts/${artId}/storage`, {
            method: "POST",
            body: JSON.stringify({ key: String(msg.key ?? ""), value: msg.value }),
          });
          result = true;
        } else if (op === "delete") {
          await apiJson(`/api/artifacts/${artId}/storage/${encodeURIComponent(String(msg.key ?? ""))}`, { method: "DELETE" });
          result = true;
        } else if (op === "list") {
          const res = await apiJson<{ items: unknown[] }>(`/api/artifacts/${artId}/storage?prefix=${encodeURIComponent(String(msg.prefix ?? ""))}`);
          result = res.items ?? [];
        }
        (ev.source as WindowProxy | null)?.postMessage({ type: "rhenium:storage:result", reqId, ok: true, data: result }, "*");
      } catch (err) {
        (ev.source as WindowProxy | null)?.postMessage(
          { type: "rhenium:storage:result", reqId, ok: false, error: err instanceof Error ? err.message : "Storage error" },
          "*"
        );
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, []);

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

  const handleRollback = async (ver: number) => {
    if (contextPanel.kind !== "artifact" || !contextPanel.artifact.artifactId) return;
    setRollingBack(ver);
    try {
      const res = await apiJson<{ content: string; restored_version: number; pq_verified?: boolean }>(
        `/api/artifacts/${encodeURIComponent(contextPanel.artifact.artifactId)}/rollback/${ver}`,
        { method: "POST" }
      );
      setFetchedPreviewHtml(res.content);
      setPqVerified(Boolean(res.pq_verified));
      openArtifact({
        ...contextPanel.artifact,
        code: res.content,
        version: res.restored_version,
        pqVerified: Boolean(res.pq_verified),
      });
      await refreshMedia();
      setTab("preview");
    } finally {
      setRollingBack(null);
    }
  };

  const previewHtmlDoc =
    contextPanel.kind === "artifact"
      ? fetchedPreviewHtml || buildPreviewDoc(contextPanel.artifact.language, contextPanel.artifact.code)
      : "";

  return (
    <aside
      className={`${
        fullscreen ? "fixed inset-0 z-50 w-full max-w-none" : "w-[46%] max-w-[600px] min-w-[360px] shrink-0 h-full"
      } flex flex-col border-s ${
        isVideo
          ? "video-studio-surface border-[var(--vs-border)]"
          : "bg-[var(--bg)] border-[var(--border-hairline)]"
      }`}
    >
      <div
        className={`h-12 shrink-0 px-4 flex items-center justify-between border-b ${
          isVideo ? "border-[var(--vs-border)]" : "border-[var(--border-hairline)]"
        }`}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[13.5px] font-medium truncate">{title}</span>
          {contextPanel.kind === "artifact" && pqVerified && (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 px-2 py-0.5 text-[10.5px] font-mono shrink-0">
              <ShieldCheck size={11} weight="fill" />
              <span>PQ Verified ✓</span>
            </span>
          )}
          {contextPanel.kind === "artifact" && (
            <div className="inline-flex items-center rounded-lg bg-[var(--surface-subtle)] p-0.5 ms-1">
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
              {contextPanel.artifact.artifactId && (
                <button
                  type="button"
                  onClick={() => setTab("history")}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11.5px] cursor-pointer ${
                    tab === "history" ? "bg-[var(--bg)] text-[var(--text)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                  }`}
                >
                  <ClockCounterClockwise size={12} />
                  <span>{lang === "ar" ? "السجل" : "History"}</span>
                </button>
              )}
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
              {(contextPanel.artifact.mediaId || contextPanel.artifact.artifactId) && (
                <button
                  type="button"
                  onClick={() =>
                    void downloadAuthenticatedZipBundle(
                      contextPanel.artifact.mediaId || contextPanel.artifact.artifactId!,
                      `${contextPanel.artifact.filename || "artifact"}_bundle.zip`
                    )
                  }
                  title="Export Bundle (.zip)"
                  className="h-7 px-2 flex items-center gap-1 rounded-md text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
                >
                  <Archive size={13} />
                  <span>.zip</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => void handleCopy(fetchedPreviewHtml || contextPanel.artifact.code)}
                title={t(lang, "copy")}
                className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
              >
                {copied ? <Check size={14} /> : <Copy size={14} />}
              </button>
              <button
                type="button"
                onClick={() => setFullscreen((v) => !v)}
                title={t(lang, "fullscreen")}
                className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
              >
                {fullscreen ? <ArrowsInSimple size={14} /> : <ArrowsOutSimple size={14} />}
              </button>
              <button
                type="button"
                onClick={() =>
                  handleDownload(
                    contextPanel.artifact.filename || `artifact.${contextPanel.artifact.language || "txt"}`,
                    fetchedPreviewHtml || contextPanel.artifact.code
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
            className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
          >
            <X size={15} />
          </button>
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-hidden">
        {contextPanel.kind === "thought" && <ThoughtMapPanel messageId={contextPanel.messageId} />}
        {contextPanel.kind === "video" && <VideoStudioPanel mediaId={contextPanel.mediaId} />}
        {contextPanel.kind === "artifact" && (
          <div className="h-full overflow-auto">
            {tab === "preview" && canPreview ? (
              <iframe
                title={contextPanel.artifact.title}
                sandbox="allow-scripts"
                srcDoc={previewHtmlDoc}
                className="w-full h-full border-0 bg-white"
              />
            ) : tab === "history" ? (
              <div className="p-4 space-y-3 bg-[var(--bg)] min-h-full">
                {historyList.length === 0 ? (
                  <div className="text-[12.5px] text-[var(--text-muted)]">
                    {lang === "ar" ? "لا توجد إصدارات سابقة مسجلة بعد." : "No recorded snapshot versions yet."}
                  </div>
                ) : (
                  historyList.map((hv) => (
                    <div
                      key={hv.version}
                      className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3 space-y-2"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="text-[12.5px] font-semibold">
                          v{hv.version} · {hv.filename} ({(hv.size_bytes / 1024).toFixed(1)} KB)
                        </div>
                        <button
                          type="button"
                          disabled={rollingBack === hv.version}
                          onClick={() => void handleRollback(hv.version)}
                          className="inline-flex items-center gap-1 h-7 px-2.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[11.5px] font-medium cursor-pointer disabled:opacity-50"
                        >
                          <ArrowsClockwise size={12} />
                          <span>{rollingBack === hv.version ? "…" : (lang === "ar" ? "استرجاع" : "Rollback")}</span>
                        </button>
                      </div>
                      {hv.note && <div className="text-[11.5px] text-[var(--text-muted)]">{hv.note}</div>}
                      {hv.diff_from_prev && (
                        <pre dir="ltr" className="text-[11px] font-mono p-2 rounded-lg bg-[var(--surface-subtle)] overflow-x-auto max-h-40">
                          <code>{hv.diff_from_prev.slice(0, 2000)}</code>
                        </pre>
                      )}
                    </div>
                  ))
                )}
              </div>
            ) : (
              <pre
                dir="ltr"
                className="m-0 p-4 text-[13px] font-mono leading-relaxed text-[var(--text)] bg-[var(--surface-elevated)] min-h-full overflow-x-auto"
              >
                <code>{contextPanel.artifact.code || fetchedPreviewHtml}</code>
              </pre>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
