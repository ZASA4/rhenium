import { useEffect, useRef, useState } from "react";
import {
  DownloadSimple,
  FilmStrip,
  Image as ImageIcon,
  LinkSimple,
  Play,
  Shuffle,
  Star,
  Trash,
  UploadSimple,
  Waveform,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, mediaUrl, streamPostSSE, ApiError } from "../lib/api";
import { useStore } from "../store";
import type { MediaItem } from "../types";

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
    setContextPanel,
    setActiveNav,
  } = useStore();

  const [filter, setFilter] = useState<"all" | "video" | "image" | "favorites">("all");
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
    if (filter === "video") return item.kind === "video";
    if (filter === "image") return item.kind === "image";
    if (filter === "favorites") return item.favorite;
    return true;
  });

  const handleOpen = (item: MediaItem) => {
    setActiveNav("chats");
    setContextPanel({ kind: "video", mediaId: item.id });
  };

  const handleExport = async (item: MediaItem) => {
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
                { id: "video", label: t(lang, "videos") },
                { id: "image", label: t(lang, "images") },
                { id: "favorites", label: t(lang, "favorites") },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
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
                className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] overflow-hidden flex flex-col"
              >
                <div
                  onClick={() => handleOpen(item)}
                  className="relative aspect-video bg-black flex items-center justify-center overflow-hidden cursor-pointer group"
                >
                  {item.kind === "video" ? (
                    <video
                      src={mediaUrl(item.url)}
                      muted
                      playsInline
                      preload="metadata"
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <img
                      src={mediaUrl(item.url)}
                      alt={item.prompt}
                      className="w-full h-full object-cover"
                    />
                  )}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void toggleFavoriteMedia(item.id, !item.favorite);
                    }}
                    className="absolute top-2 end-2 h-7 w-7 rounded-full bg-black/55 text-white flex items-center justify-center cursor-pointer"
                  >
                    <Star size={14} weight={item.favorite ? "fill" : "regular"} />
                  </button>
                  <span className="absolute bottom-2 start-2 rounded-md bg-black/60 text-white px-1.5 py-0.5 text-[10.5px] inline-flex items-center gap-1">
                    {item.kind === "video" ? <FilmStrip size={11} /> : <ImageIcon size={11} />}
                    <span>{item.kind === "video" ? "MP4" : "PNG"}</span>
                    {item.meta.tier_label ? <span className="opacity-75">· {item.meta.tier_label}</span> : null}
                  </span>
                </div>

                <div className="p-3 flex-1 flex flex-col justify-between gap-2.5">
                  <div className="text-[13px] font-medium line-clamp-2 bidi-auto">{item.prompt}</div>

                  {/* Uniform Open, Remix, MP4, Delete actions */}
                  <div className="grid grid-cols-4 gap-1 text-[11.5px]">
                    <button
                      type="button"
                      onClick={() => handleOpen(item)}
                      className="h-7 rounded-md bg-[var(--secondary)] hover:opacity-85 inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Play size={11} weight="fill" />
                      <span>{t(lang, "open")}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleRemix(item)}
                      className="h-7 rounded-md border border-[var(--border-hairline)] hover:bg-[var(--surface-subtle)] inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Shuffle size={11} />
                      <span>{t(lang, "remix")}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExport(item)}
                      className="h-7 rounded-md border border-[var(--border-hairline)] hover:bg-[var(--surface-subtle)] inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <DownloadSimple size={11} />
                      <span>{item.kind === "video" ? "MP4" : "PNG"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void deleteMediaItem(item.id)}
                      title={lang === "ar" ? "حذف نهائي" : "Delete Permanently"}
                      className="h-7 rounded-md border border-[var(--border-hairline)] hover:text-red-500 hover:bg-[var(--surface-subtle)] inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Trash size={11} />
                      <span>{lang === "ar" ? "حذف نهائي" : "Delete"}</span>
                    </button>
                  </div>
                  {item.kind === "video" && (
                    <button
                      type="button"
                      disabled={isolatingId === item.id}
                      onClick={() => void handleRemoveMusic(item)}
                      className="w-full h-7 rounded-md border border-[var(--border-hairline)] hover:bg-[var(--surface-subtle)] text-[11.5px] inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Waveform size={12} />
                      <span>
                        {isolatingId === item.id
                          ? (lang === "ar" ? "جاري عزل الصوت..." : "Isolating Vocals…")
                          : (lang === "ar" ? "حذف الموسيقى / Remove Music" : "Remove Music / حذف الموسيقى")}
                      </span>
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
