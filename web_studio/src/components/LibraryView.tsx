import { useEffect, useRef, useState } from "react";
import {
  Archive,
  ChatCircleText,
  Check,
  Copy,
  DownloadSimple,
  Eye,
  FolderOpen,
  LinkSimple,
  ShieldCheck,
  Star,
  Trash,
  UploadSimple,
  Waveform,
  X,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, mediaUrl, streamPostSSE, ApiError } from "../lib/api";
import { claimPlayback, registerMedia } from "../lib/mediaSessionController";
import { saveMediaToFolder } from "../lib/nativeSave";
import { downloadAuthenticatedZipBundle } from "./ContextPanel";
import { useStore } from "../store";
import type { MediaItem } from "../types";

function LibraryModalVideo({ item }: { item: MediaItem }) {
  const ref = useRef<HTMLVideoElement>(null);
  const ownerId = `library-modal:${item.id}:${item.content_sha256 ?? ""}`;
  useEffect(() => {
    const unregister = registerMedia(ownerId, ref.current);
    claimPlayback(ownerId, { hardDetachOthers: true });
    return () => unregister();
  }, [ownerId]);
  return (
    <video
      key={`${item.id}-${item.content_sha256 ?? item.created_at}`}
      ref={ref}
      controls
      autoPlay
      playsInline
      onPlay={() => claimPlayback(ownerId, { hardDetachOthers: true })}
      src={mediaUrl(item.url)}
      className="w-full max-h-[65vh] object-contain"
    />
  );
}

function formatLibrarySize(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

interface ProbeQuality {
  format_id: string;
  label: string;
  height: number;
  filesize_bytes?: number | null;
  filesize_label: string;
  kind: string;
}

interface ProbeResponse {
  ok: boolean;
  url: string;
  title: string;
  duration_sec?: number | null;
  extractor?: string;
  qualities: ProbeQuality[];
}

export function LibraryView() {
  const {
    lang,
    mediaItems,
    refreshMedia,
    importMediaFile,
    toggleFavoriteMedia,
    deleteMediaItem,
    exportVideo,
    openArtifact,
    continueMediaInChat,
    setContextPanel,
    setActiveNav,
    stopAllMedia,
  } = useStore();

  const [filter, setFilter] = useState<"all" | "downloads" | "generated_video" | "generated_image" | "files" | "favorites">("all");
  const [previewItem, setPreviewItem] = useState<MediaItem | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [urlInput, setUrlInput] = useState("");
  const [safariCookies, setSafariCookies] = useState(false);
  const [probing, setProbing] = useState(false);
  const [probeData, setProbeData] = useState<ProbeResponse | null>(null);
  const [selectedFormat, setSelectedFormat] = useState("best");
  const [dlActive, setDlActive] = useState(false);
  const [dlPct, setDlPct] = useState<number | null>(null);
  const [dlNote, setDlNote] = useState("");
  const [isolatingId, setIsolatingId] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void refreshMedia();
  }, [refreshMedia]);

  const filtered = mediaItems.filter((item) => {
    const dom =
      item.media_domain ??
      (item.kind === "file"
        ? "files"
        : item.meta.source === "downloaded" || item.meta.source === "vocal_isolated"
        ? "downloads"
        : item.kind === "image"
        ? "generated_image"
        : "generated_video");
    if (filter === "favorites") return item.favorite;
    if (filter === "all") return true;
    return dom === filter;
  });

  const handleOpen = (item: MediaItem) => {
    if (item.kind === "file" && item.file_name.toLowerCase().endsWith(".html")) {
      openArtifact({
        id: item.meta.artifact_id || item.id,
        artifactId: item.meta.artifact_id || item.id,
        mediaId: item.id,
        version: item.meta.version,
        pqVerified: Boolean(item.meta.pq_verified),
        title: item.prompt,
        filename: item.meta.display_filename || item.file_name,
        language: "html",
        code: "",
        previewUrl: item.meta.preview_url || `/api/artifacts/${encodeURIComponent(item.meta.artifact_id || item.id)}/preview`,
        storageUrl: item.meta.storage_url,
      });
      return;
    }
    setPreviewItem(item);
  };

  const handleExport = async (item: MediaItem) => {
    if (item.kind === "file") {
      await downloadAuthenticatedZipBundle(item.id, `${item.meta.display_filename || item.file_name}_bundle.zip`);
      return;
    }
    if (item.kind === "video") {
      const res = await exportVideo(item.id, { resolution: "720p" });
      if (res) {
        const a = document.createElement("a");
        a.href = mediaUrl(res.download_url);
        a.download = res.file_name;
        a.click();
      }
    } else {
      const a = document.createElement("a");
      a.href = mediaUrl(item.url);
      a.download = item.file_name;
      a.click();
    }
  };

  const handleRemix = async (item: MediaItem) => {
    await apiJson("/api/video/remix", {
      method: "POST",
      body: JSON.stringify({ media_id: item.id }),
    }).catch(() => {});
  };

  const handleProbeUrl = async () => {
    const clean = urlInput.trim();
    if (!clean || probing) return;
    setProbing(true);
    setDlNote("");
    try {
      const res = await apiJson<ProbeResponse>("/api/media/probe", {
        method: "POST",
        body: JSON.stringify({ url: clean, use_safari_cookies: safariCookies }),
      });
      setProbeData(res);
      const first = res.qualities[0]?.format_id ?? "best";
      setSelectedFormat(first);
    } catch (err) {
      setProbeData(null);
      setDlNote(err instanceof ApiError ? err.message : "Failed to probe URL.");
    } finally {
      setProbing(false);
    }
  };

  const handleDownloadUrl = async () => {
    const clean = (probeData?.url || urlInput).trim();
    if (!clean || dlActive) return;
    stopAllMedia();
    setDlActive(true);
    setDlPct(0);
    setDlNote(lang === "ar" ? "جاري التنزيل مباشرة إلى المكتبة..." : "Streaming download to Library…");
    try {
      await streamPostSSE(
        "/api/media/download",
        { url: clean, format_id: selectedFormat, use_safari_cookies: safariCookies },
        {
          onEvent: (ev, data) => {
            if (ev === "progress") {
              setDlPct(data.percent != null ? Number(data.percent) : null);
              if (data.status === "remuxing") {
                setDlNote(lang === "ar" ? "جاري تحضير MP4..." : "Remuxing playable MP4…");
              }
            } else if (ev === "done") {
              setDlNote(lang === "ar" ? "تم الحفظ في المكتبة." : "Saved to Library.");
              setUrlInput("");
              setProbeData(null);
              void refreshMedia();
            } else if (ev === "error") {
              setDlNote(String(data.message ?? "Download failed."));
            }
          },
        }
      );
    } catch (err) {
      setDlNote(err instanceof ApiError ? err.message : "Download failed.");
    } finally {
      setDlActive(false);
    }
  };

  const handleRemoveMusic = async (item: MediaItem) => {
    if (item.kind !== "video" || isolatingId) return;
    stopAllMedia();
    setIsolatingId(item.id);
    setDlNote(lang === "ar" ? "جاري حذف الموسيقى وعزل الصوت..." : "Removing music & isolating vocals…");
    try {
      const res = await apiJson<{ media: MediaItem; tier_label: string }>("/api/media/remove-music", {
        method: "POST",
        body: JSON.stringify({ media_id: item.id, prefer_neural: true }),
      });
      await refreshMedia();
      setDlNote(`${res.tier_label}: ${res.media.file_name}`);
    } catch (err) {
      setDlNote(err instanceof ApiError ? err.message : "Vocal isolation failed.");
    } finally {
      setIsolatingId(null);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-6 bg-[var(--bg)]">
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1.5 rounded-xl bg-[var(--surface-subtle)] p-1">
            {(
              [
                { id: "all", label: t(lang, "allMedia") },
                { id: "downloads", label: lang === "ar" ? "التحميلات" : "Downloads" },
                { id: "generated_video", label: t(lang, "videos") },
                { id: "generated_image", label: t(lang, "images") },
                { id: "files", label: t(lang, "filesAndApps") },
                { id: "favorites", label: t(lang, "favorites") },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  stopAllMedia();
                  setFilter(tab.id);
                }}
                className={`px-3 py-1 rounded-lg text-[12.5px] font-medium transition-colors cursor-pointer ${
                  filter === tab.id
                    ? "bg-[var(--bg)] text-[var(--text)] shadow-xs"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {filtered.length > 0 && (
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="h-8 px-3.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12.5px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <UploadSimple size={14} />
              <span>{t(lang, "importMedia")}</span>
            </button>
          )}
          <input
            ref={fileRef}
            type="file"
            accept="video/mp4,video/quicktime,image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void importMediaFile(file);
              e.target.value = "";
            }}
          />
        </div>

        {/* Universal Low-RAM Media URL Downloader */}
        <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex-1 min-w-[220px] flex items-center gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] px-3 h-9">
              <LinkSimple size={14} className="text-[var(--text-muted)] shrink-0" />
              <input
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder={lang === "ar" ? "الصق أي رابط فيديو (YouTube, X, Instagram, TikTok, MP4...)" : "Paste any media URL (YouTube, X, Instagram, TikTok, MP4…)"}
                className="w-full bg-transparent text-[12.5px] outline-none text-[var(--text)]"
              />
            </div>
            <label className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--text-muted)] cursor-pointer select-none px-1">
              <input
                type="checkbox"
                checked={safariCookies}
                onChange={(e) => setSafariCookies(e.target.checked)}
                className="rounded"
              />
              <span>{lang === "ar" ? "كوكيز Safari" : "Safari Cookies"}</span>
            </label>
            <button
              type="button"
              disabled={probing || dlActive || !urlInput.trim()}
              onClick={() => void handleProbeUrl()}
              className="h-9 px-3.5 rounded-xl border border-[var(--border-strong)] text-[12px] font-medium hover:bg-[var(--surface-subtle)] disabled:opacity-50 cursor-pointer"
            >
              {probing ? (lang === "ar" ? "فحص..." : "Probing…") : (lang === "ar" ? "جلب الجودات" : "Probe Qualities")}
            </button>
            <button
              type="button"
              disabled={dlActive || !urlInput.trim()}
              onClick={() => void handleDownloadUrl()}
              className="h-9 px-3.5 rounded-xl bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1.5 disabled:opacity-50 cursor-pointer"
            >
              <DownloadSimple size={14} />
              <span>{dlActive ? (dlPct != null ? `${dlPct}%` : "…") : (lang === "ar" ? "تنزيل" : "Download")}</span>
            </button>
          </div>

          {probeData && (
            <div className="space-y-2 pt-1 text-[12px]">
              <div className="font-medium truncate bidi-auto">{probeData.title}</div>
              <div className="flex flex-wrap items-center gap-1.5">
                {probeData.qualities.map((q) => {
                  const active = selectedFormat === q.format_id;
                  return (
                    <button
                      key={q.format_id}
                      type="button"
                      onClick={() => setSelectedFormat(q.format_id)}
                      className={`h-7 px-2.5 rounded-full border text-[11.5px] font-medium transition-colors cursor-pointer tabular-nums ${
                        active
                          ? "bg-[var(--primary)] text-[var(--primary-fg)] border-transparent"
                          : "border-[var(--border-hairline)] bg-[var(--bg)] text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                      }`}
                    >
                      {q.label} {q.filesize_label !== "—" ? `(${q.filesize_label})` : ""}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {dlActive && (
            <div className="h-1.5 rounded-full bg-[var(--secondary)] overflow-hidden">
              <div className="h-full bg-[var(--primary)] transition-all" style={{ width: `${dlPct ?? 12}%` }} />
            </div>
          )}

          {dlNote && (
            <div className="text-[11.5px] font-mono text-[var(--text-muted)] tabular-nums">{dlNote}</div>
          )}
        </div>

        {filtered.length === 0 ? (
          <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-12 text-center space-y-4">
            <p className="text-[13.5px] text-[var(--text-muted)] m-0 max-w-md mx-auto">
              {t(lang, "noMediaYet")}
            </p>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="h-9 px-4 rounded-xl bg-[var(--primary)] text-[var(--primary-fg)] text-[13px] font-medium inline-flex items-center gap-1.5 hover:opacity-90 transition-opacity cursor-pointer"
            >
              <UploadSimple size={15} />
              <span>{t(lang, "importMedia")}</span>
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {filtered.map((item) => (
              <div
                key={item.id}
                className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] overflow-hidden group relative"
              >
                <div
                  onClick={() => handleOpen(item)}
                  className="relative aspect-video bg-[var(--surface-subtle)] flex items-center justify-center overflow-hidden cursor-pointer"
                >
                  {item.kind === "video" ? (
                    <video
                      key={`${item.id}-${item.content_sha256 ?? item.created_at}`}
                      src={mediaUrl(item.url)}
                      muted
                      playsInline
                      preload="metadata"
                      className="w-full h-full object-cover"
                    />
                  ) : item.kind === "image" ? (
                    <img
                      key={`${item.id}-${item.content_sha256 ?? item.created_at}`}
                      src={mediaUrl(item.url)}
                      alt={item.user_prompt || item.prompt}
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <div className="w-full h-full flex flex-col items-center justify-center bg-[var(--surface-subtle)] text-[var(--text)] p-3 text-center">
                      <span className="text-[12px] font-mono font-semibold truncate max-w-full">
                        {item.meta.display_filename || item.file_name}
                      </span>
                      <span className="text-[11px] text-[var(--text-muted)]">
                        {formatLibrarySize(item.meta.size_bytes) || "Artifact"}
                      </span>
                    </div>
                  )}

                  {/* Minimalist Museum-Grade Outer Card: ONLY favorite star + subtle icon actions on hover */}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void toggleFavoriteMedia(item.id, !item.favorite);
                    }}
                    title={lang === "ar" ? "تفضيل" : "Favorite"}
                    className="absolute top-2 end-2 h-7 w-7 rounded-full border border-[var(--border-hairline)] bg-[var(--bg)]/85 text-[var(--text)] flex items-center justify-center cursor-pointer"
                  >
                    <Star size={14} weight={item.favorite ? "fill" : "regular"} />
                  </button>

                  <div className="absolute bottom-2 end-2 flex items-center gap-1 opacity-0 group-hover:opacity-100 focus-within:opacity-100 transition-opacity">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleOpen(item);
                      }}
                      title={t(lang, "open")}
                      className="h-7 w-7 rounded-full border border-[var(--border-hairline)] bg-[var(--bg)]/90 text-[var(--text)] flex items-center justify-center cursor-pointer"
                    >
                      <Eye size={13} />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void saveMediaToFolder(item);
                      }}
                      title={lang === "ar" ? "حفظ في ملف..." : "Save to Folder…"}
                      className="h-7 w-7 rounded-full border border-[var(--border-hairline)] bg-[var(--bg)]/90 text-[var(--text)] flex items-center justify-center cursor-pointer"
                    >
                      <FolderOpen size={13} />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void deleteMediaItem(item.id);
                      }}
                      title={lang === "ar" ? "حذف نهائي" : "Delete"}
                      className="h-7 w-7 rounded-full border border-[var(--border-hairline)] bg-[var(--bg)]/90 text-[var(--text)] hover:text-red-500 flex items-center justify-center cursor-pointer"
                    >
                      <Trash size={13} />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Opened Lightbox Modal ONLY: Model Used, Full Clean Prompt, PQ Verified, Save to Folder, Continue in Chat */}
        {previewItem && (
          <div
            onClick={() => setPreviewItem(null)}
            className="fixed inset-0 z-50 bg-[var(--text)]/45 backdrop-blur-[2px] flex items-center justify-center p-4"
          >
            <div
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-3xl rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] overflow-hidden shadow-2xl"
            >
              <div className="px-4 py-3 border-b border-[var(--border-hairline)] flex items-center justify-between gap-3">
                <div className="min-w-0 flex items-center gap-2 flex-wrap">
                  <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-2 py-0.5 text-[11px] font-mono">
                    {previewItem.meta.tier_label || previewItem.meta.model_id || (previewItem.kind === "video" ? "MP4" : "PNG")}
                  </span>
                  {previewItem.meta.pq_verified && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 px-2 py-0.5 text-[10.5px] font-mono">
                      <ShieldCheck size={11} weight="fill" />
                      <span>PQ Verified ✓</span>
                    </span>
                  )}
                  <span className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                    {previewItem.meta.width && previewItem.meta.height ? `${previewItem.meta.width}×${previewItem.meta.height} · ` : ""}
                    {previewItem.meta.duration_sec ? `${previewItem.meta.duration_sec}s · ` : ""}
                    {previewItem.meta.size_bytes
                      ? `${(previewItem.meta.size_bytes / (1024 * 1024)).toFixed(2)} MB`
                      : previewItem.file_name}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setPreviewItem(null)}
                  className="h-8 w-8 rounded-lg flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
                >
                  <X size={16} />
                </button>
              </div>
              <div className="bg-[var(--surface-subtle)] flex items-center justify-center max-h-[55vh]">
                {previewItem.kind === "video" ? (
                  <LibraryModalVideo item={previewItem} />
                ) : (
                  <img
                    key={`${previewItem.id}-${previewItem.content_sha256 ?? previewItem.created_at}`}
                    src={mediaUrl(previewItem.url)}
                    alt={previewItem.user_prompt || previewItem.prompt}
                    className="w-full max-h-[55vh] object-contain"
                  />
                )}
              </div>
              <div className="px-4 py-2.5 border-t border-[var(--border-hairline)] bg-[var(--surface-elevated)] flex items-start justify-between gap-2">
                <p className="text-[12.5px] text-[var(--text)] m-0 leading-relaxed bidi-auto">
                  {previewItem.user_prompt || previewItem.prompt}
                </p>
                <button
                  type="button"
                  onClick={async () => {
                    await navigator.clipboard.writeText(previewItem.user_prompt || previewItem.prompt || "").catch(() => {});
                    setCopiedPrompt(true);
                    setTimeout(() => setCopiedPrompt(false), 1200);
                  }}
                  className="h-7 px-2 rounded-md border border-[var(--border-hairline)] text-[11px] inline-flex items-center gap-1 shrink-0 cursor-pointer"
                >
                  {copiedPrompt ? <Check size={12} /> : <Copy size={12} />}
                  <span>{copiedPrompt ? t(lang, "copied") : t(lang, "copy")}</span>
                </button>
              </div>
              <div className="px-4 py-3 border-t border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void saveMediaToFolder(previewItem)}
                    className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <FolderOpen size={13} />
                    <span>{lang === "ar" ? "حفظ في مجلد..." : "Save to Folder…"}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const target = previewItem;
                      setPreviewItem(null);
                      void continueMediaInChat(target);
                    }}
                    className="h-8 px-3 rounded-lg bg-[var(--secondary)] text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <ChatCircleText size={13} />
                    <span>{lang === "ar" ? "متابعة وتطوير في المحادثة" : "Continue & Evolve in Chat"}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const target = previewItem;
                      setPreviewItem(null);
                      setActiveNav("chats");
                      setContextPanel({ kind: "video", mediaId: target.id });
                    }}
                    className="h-8 px-3 rounded-lg border border-[var(--border-hairline)] text-[12px] font-medium cursor-pointer"
                  >
                    {lang === "ar" ? "فتح في الاستوديو" : "Open in Studio"}
                  </button>
                  {previewItem.kind === "video" && (
                    <button
                      type="button"
                      disabled={isolatingId === previewItem.id}
                      onClick={() => void handleRemoveMusic(previewItem)}
                      className="h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Waveform size={13} />
                      <span>
                        {isolatingId === previewItem.id
                          ? (lang === "ar" ? "جاري عزل الصوت..." : "Isolating…")
                          : (lang === "ar" ? "حذف الموسيقى" : "Remove Music")}
                      </span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void handleExport(previewItem)}
                    className="h-8 px-3 rounded-lg border border-[var(--border-hairline)] text-[12px] inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    {previewItem.kind === "file" ? <Archive size={13} /> : <DownloadSimple size={13} />}
                    <span>{lang === "ar" ? "تصدير نسخة" : "Export Copy"}</span>
                  </button>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    const id = previewItem.id;
                    setPreviewItem(null);
                    await deleteMediaItem(id);
                  }}
                  className="h-8 px-3 rounded-lg border border-red-500/30 text-red-500 text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Trash size={13} />
                  <span>{lang === "ar" ? "حذف نهائي" : "Delete Permanently"}</span>
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
