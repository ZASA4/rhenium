import { useEffect, useRef, useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import gsap from "gsap";
import {
  ArrowsInSimple,
  ArrowsOutSimple,
  CaretDown,
  Check,
  DownloadSimple,
  FolderOpen,
  Pause,
  Play,
  Repeat,
  Shuffle,
  SpeakerHigh,
  SpeakerSlash,
  UploadSimple,
  WarningCircle,
  Waveform,
  XCircle,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, mediaUrl, ApiError } from "../lib/api";
import { claimPlayback, registerMedia } from "../lib/mediaSessionController";
import { saveMediaToFolder } from "../lib/nativeSave";
import { useStore } from "../store";
import type { MediaItem, VideoExportPreset } from "../types";

function formatTimecode(sec: number, fps = 24): string {
  const safe = Math.max(0, sec || 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const frames = Math.floor((safe % 1) * fps);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}:${String(frames).padStart(2, "0")}`;
}

function formatExactSize(bytes?: number): string {
  if (!bytes || bytes <= 0) return "—";
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB (${bytes.toLocaleString()} B)`;
  }
  return `${(bytes / 1024).toFixed(1)} KB (${bytes.toLocaleString()} B)`;
}

export function VideoStudioPanel({ mediaId }: { mediaId?: string }) {
  const {
    lang,
    composerMode,
    mediaItems,
    activeVideoItem,
    activeImageItem,
    activePlaybackToken,
    selectVideoStudioItem,
    selectImageStudioItem,
    stopAllMedia,
    videoPreset,
    setVideoPreset,
    imageModelId,
    setImageModelId,
    videoJobStatus,
    lastMediaPrompt,
    importMediaFile,
    exportVideo,
    refreshMedia,
    cancelVideoJob,
    sendMessage,
    bootstrapAndGenerateVideo,
    setContextPanel,
  } = useStore();

  const videos = mediaItems.filter(
    (m) => (m.media_domain ? m.media_domain === "generated_video" : m.kind === "video" && m.meta.source !== "downloaded" && m.meta.source !== "vocal_isolated")
  );
  const images = mediaItems.filter((m) => (m.media_domain ? m.media_domain === "generated_image" : m.kind === "image"));

  const isJobRunning = Boolean(videoJobStatus && !videoJobStatus.error);
  const hasJobOverlay = Boolean(videoJobStatus);
  const isImageTab = composerMode === "image";
  const [inspectorOpen, setInspectorOpen] = useState(false);

  const requestedByProp = mediaId ? mediaItems.find((m) => m.id === mediaId) ?? null : null;
  const item: MediaItem | null = isImageTab
    ? (requestedByProp && requestedByProp.kind === "image" ? requestedByProp : activeImageItem && images.some((i) => i.id === activeImageItem.id) ? activeImageItem : images[0] ?? null)
    : (requestedByProp && requestedByProp.kind === "video" ? requestedByProp : activeVideoItem && videos.some((v) => v.id === activeVideoItem.id) ? activeVideoItem : videos[0] ?? null);

  const [playing, setPlaying] = useState(true);
  const [loop, setLoop] = useState(true);
  const [muted, setMuted] = useState(false);
  const [cinema, setCinema] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [statusMsg, setStatusMsg] = useState("");
  const [exportOpen, setExportOpen] = useState(false);
  const [exportPreset, setExportPreset] = useState<VideoExportPreset | null>(null);
  const [exportRes, setExportRes] = useState<"480p" | "720p" | "1080p">("1080p");
  const [exportFps, setExportFps] = useState<number>(24);
  const [exporting, setExporting] = useState(false);
  const [isolating, setIsolating] = useState(false);
  const [lastExportBytes, setLastExportBytes] = useState<number | undefined>(undefined);

  const videoRef = useRef<HTMLVideoElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const isImageMode = isImageTab || (item ? item.kind === "image" : false);
  const takeList = isImageMode ? images : videos;
  const fps = item?.meta.fps ?? 24;
  const mediaSessionOwnerId = item && item.kind === "video" ? `studio-video:${item.id}:${item.content_sha256 ?? ""}` : "";

  useEffect(() => {
    if (isJobRunning || isImageMode || !item || item.kind !== "video" || !videoRef.current) {
      return;
    }
    const unregister = registerMedia(mediaSessionOwnerId, videoRef.current);
    claimPlayback(mediaSessionOwnerId, { hardDetachOthers: true });
    const PIPELINE_STAGES: { key: string; label: string }[] = [
    { key: "grounding", label: "Grounding" },
    { key: "encoding", label: "Encoding" },
    { key: "keyframe", label: "Keyframe" },
    { key: "video_dit", label: "Neural Video DiT" },
    { key: "audio", label: "Audio Mastering" },
    { key: "muxing", label: "Muxing" },
  ];

  return () => {
      unregister();
    };
  }, [isJobRunning, isImageMode, item?.id, item?.content_sha256, activePlaybackToken, mediaSessionOwnerId]);

  // GSAP smooth playhead glide
  useEffect(() => {
    if (!playheadRef.current || !duration) return;
    const pct = Math.min(100, Math.max(0, (currentTime / duration) * 100));
    gsap.to(playheadRef.current, { left: `${pct}%`, duration: 0.08, ease: "none" });
  }, [currentTime, duration]);

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
      setPlaying(true);
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  const handleImport = async (files: FileList | null) => {
    if (!files || !files[0]) return;
    const imported = await importMediaFile(files[0]);
    if (imported) {
      if (imported.kind === "image") selectImageStudioItem(imported);
      else selectVideoStudioItem(imported);
      setLastExportBytes(undefined);
      setContextPanel({ kind: "video", mediaId: imported.id });
    }
  };

  const handleRemix = async () => {
    if (!item) return;
    try {
      await apiJson("/api/video/remix", { method: "POST", body: JSON.stringify({ media_id: item.id }) });
      setStatusMsg("Remix queued.");
    } catch (err) {
      setStatusMsg(err instanceof ApiError ? err.message : "Remix requires installed open weights.");
    }
  };

  const handleExtend = async () => {
    if (!item) return;
    try {
      await apiJson("/api/video/extend", {
        method: "POST",
        body: JSON.stringify({ media_id: item.id, extra_seconds: 3 }),
      });
      setStatusMsg("Extension queued.");
    } catch (err) {
      setStatusMsg(err instanceof ApiError ? err.message : "Extend requires installed open weights.");
    }
  };

  const handleRemoveMusic = async () => {
    if (!item || item.kind !== "video" || isolating) return;
    stopAllMedia();
    setIsolating(true);
    setStatusMsg(lang === "ar" ? "جاري حذف الموسيقى وعزل الصوت (-c:v copy)…" : "Removing music & isolating vocals (-c:v copy)…");
    try {
      const res = await apiJson<{ media: MediaItem; tier_label: string }>("/api/media/remove-music", {
        method: "POST",
        body: JSON.stringify({ media_id: item.id, prefer_neural: true }),
      });
      await refreshMedia();
      selectVideoStudioItem(res.media);
      setContextPanel({ kind: "video", mediaId: res.media.id });
      setStatusMsg(`${res.tier_label} · ${res.media.file_name}`);
    } catch (err) {
      setStatusMsg(err instanceof ApiError ? err.message : "Music removal failed.");
    } finally {
      setIsolating(false);
    }
  };

  const runExport = async (overridePreset?: VideoExportPreset | null) => {
    if (!item || exporting) return;
    const chosenPreset = overridePreset !== undefined ? overridePreset : exportPreset;
    setExporting(true);
    setStatusMsg("Encoding MP4…");
    const res = await exportVideo(item.id, {
      resolution: exportRes,
      preset: chosenPreset,
      fps: exportFps,
    });
    setExporting(false);
    if (res) {
      setLastExportBytes(res.size_bytes);
      const a = document.createElement("a");
      a.href = mediaUrl(res.download_url);
      a.download = res.file_name;
      a.click();
      const dims = res.width && res.height ? `${res.width}×${res.height}` : res.resolution;
      setStatusMsg(`Exported ${dims} · ${res.fps ?? exportFps} fps · ${formatExactSize(res.size_bytes)}`);
      setExportOpen(false);
    } else {
      setStatusMsg("Export failed.");
    }
  };

  const aspectClass =
    item?.meta.aspect === "9:16"
      ? "aspect-[9/16] max-h-[420px]"
      : item?.meta.aspect === "1:1"
      ? "aspect-square max-h-[380px]"
      : "aspect-video";

  const smartPresets: { id: VideoExportPreset; label: string; defaultFps: number }[] = [
    { id: "shorts_reels", label: t(lang, "presetShorts"), defaultFps: 30 },
    { id: "youtube_1080p", label: t(lang, "presetYoutube"), defaultFps: 24 },
    { id: "square_1080", label: t(lang, "presetSquare"), defaultFps: 24 },
  ];

  const PIPELINE_STAGES: { key: string; label: string }[] = [
    { key: "grounding", label: "Grounding" },
    { key: "encoding", label: "Encoding" },
    { key: "keyframe", label: "Keyframe" },
    { key: "video_dit", label: "Neural Video DiT" },
    { key: "audio", label: "Audio Mastering" },
    { key: "muxing", label: "Muxing" },
  ];

  return (
    <div
      data-video-preset={String(videoPreset)}
      className={`video-studio-surface flex flex-col ${
        cinema ? "fixed inset-0 z-50" : "h-full"
      }`}
    >
      {/* Top toolbar: Preset 1 / Preset 2 + Takes + Full Cinema */}
      <div className="px-4 py-2.5 border-b border-[var(--vs-border)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 overflow-x-auto">
          {takeList.slice(0, 5).map((v, i) => (
            <button
              key={v.id}
              type="button"
              onClick={() => {
                if (v.kind === "image") selectImageStudioItem(v);
                else selectVideoStudioItem(v);
                setLastExportBytes(undefined);
                setContextPanel({ kind: "video", mediaId: v.id });
              }}
              className="px-2.5 py-1 rounded-md text-[12px] font-medium whitespace-nowrap transition-colors cursor-pointer"
              style={{
                backgroundColor: item?.id === v.id ? "var(--vs-primary)" : "var(--vs-secondary)",
                color: item?.id === v.id ? "var(--vs-primary-fg)" : "var(--vs-text)",
              }}
            >
              {isImageMode ? (lang === "ar" ? `صورة ${i + 1}` : `Shot ${i + 1}`) : `${t(lang, "take")} ${i + 1}`}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {isImageMode && (
            <div className="hidden md:inline-flex items-center rounded-lg p-0.5 border border-[var(--vs-border)] gap-0.5" style={{ backgroundColor: "var(--vs-secondary)" }}>
              {([
                { id: "z-image-turbo-mflux-4bit", label: "Z-Image-Turbo" },
                { id: "flux2-klein-4b-mflux-4bit", label: "FLUX.2-klein-4B" },
                { id: "sdxl-turbo-local", label: "SDXL Draft" },
                { id: "cartography-50m-v2", label: "50m Map" },
              ] as const).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setImageModelId(opt.id)}
                  className="px-2 py-0.5 rounded-md text-[10.5px] font-medium cursor-pointer transition-colors"
                  style={{
                    backgroundColor: imageModelId === opt.id ? "var(--vs-primary)" : "transparent",
                    color: imageModelId === opt.id ? "var(--vs-primary-fg)" : "var(--vs-text)",
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          {/* Instant Preset 1 / Preset 2 switch */}
          <div className="inline-flex rounded-lg p-0.5 border border-[var(--vs-border)]" style={{ backgroundColor: "var(--vs-secondary)" }}>
            <button
              type="button"
              onClick={() => setVideoPreset(1)}
              className="px-2 py-0.5 rounded-md text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: videoPreset === 1 ? "var(--vs-primary)" : "transparent",
                color: videoPreset === 1 ? "var(--vs-primary-fg)" : "var(--vs-text)",
              }}
            >
              {t(lang, "preset1")}
            </button>
            <button
              type="button"
              onClick={() => setVideoPreset(2)}
              className="px-2 py-0.5 rounded-md text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: videoPreset === 2 ? "#F59E0B" : "transparent",
                color: videoPreset === 2 ? "#060709" : "var(--vs-text)",
              }}
            >
              {t(lang, "preset2")}
            </button>
          </div>

          <button
            type="button"
            onClick={() => setCinema(!cinema)}
            title={cinema ? t(lang, "exitCinema") : t(lang, "cinemaView")}
            className="h-7 w-7 flex items-center justify-center rounded-md hover:bg-[var(--vs-secondary)] cursor-pointer"
            style={{ color: "var(--vs-accent)" }}
          >
            {cinema ? <ArrowsInSimple size={15} /> : <ArrowsOutSimple size={15} />}
          </button>
        </div>
      </div>

      {/* Main Viewport */}
      <div className="flex-1 flex flex-col items-center justify-center p-4 overflow-auto">
        {videoJobStatus && (
          <div
            className="w-full max-w-lg mb-4 rounded-xl p-4 border border-[var(--vs-border)] space-y-2.5"
            style={{ backgroundColor: "var(--vs-secondary)" }}
          >
            {videoJobStatus.error ? (
              <>
                <div className="flex items-center gap-2 text-[13px] font-medium" style={{ color: "var(--vs-accent)" }}>
                  <WarningCircle size={16} />
                  <span>{videoJobStatus.error}</span>
                </div>
                {videoJobStatus.errorCode && (
                  <div className="text-[11px] font-mono opacity-75">
                    Code: {videoJobStatus.errorCode}
                  </div>
                )}
                <div className="flex flex-wrap gap-2 pt-1">
                  {videoJobStatus.errorCode === "MISSING_WEIGHTS" ? (
                    <button
                      type="button"
                      onClick={() => void bootstrapAndGenerateVideo()}
                      className="px-3 py-1.5 rounded-lg text-[12px] font-semibold cursor-pointer"
                      style={{ backgroundColor: "var(--vs-primary)", color: "var(--vs-primary-fg)" }}
                    >
                      {lang === "ar" ? "تنزيل الأوزان والتوليد تلقائياً" : "Download Weights & Generate"}
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void (lastMediaPrompt ? sendMessage(lastMediaPrompt) : bootstrapAndGenerateVideo())}
                      className="px-3 py-1.5 rounded-lg text-[12px] font-semibold cursor-pointer"
                      style={{ backgroundColor: "var(--vs-primary)", color: "var(--vs-primary-fg)" }}
                    >
                      {lang === "ar" ? "إعادة المحاولة" : "Retry Generation"}
                    </button>
                  )}
                </div>
              </>
            ) : (
              <>
                <div className="flex items-center justify-between gap-2 text-[12px] tabular-nums">
                  <span className="font-medium truncate">{videoJobStatus.stage}</span>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono">{videoJobStatus.progress}%</span>
                    <button
                      type="button"
                      onClick={() => void cancelVideoJob()}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-red-500/40 bg-red-500/10 text-red-500 text-[11px] font-medium cursor-pointer hover:bg-red-500/20"
                    >
                      <XCircle size={12} />
                      <span>{lang === "ar" ? "إلغاء" : "Cancel"}</span>
                    </button>
                  </div>
                </div>
                {!isImageMode && videoJobStatus.planLabel && (
                  <div className="text-[11px] font-mono opacity-75 tabular-nums" style={{ color: "var(--vs-accent)" }}>
                    {videoJobStatus.planLabel}
                  </div>
                )}
                <div className="h-1.5 rounded-full overflow-hidden border border-[var(--vs-border)]" style={{ backgroundColor: "var(--vs-bg)" }}>
                  <div
                    className="h-full transition-all"
                    style={{ width: `${videoJobStatus.progress}%`, backgroundColor: "var(--vs-primary)" }}
                  />
                </div>
                {/* Live Stage Pills & Telemetry HUD */}
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {PIPELINE_STAGES.map((st) => {
                    const active = videoJobStatus.stageKey === st.key;
                    return (
                      <span
                        key={st.key}
                        className="px-1.5 py-0.5 rounded text-[10px] font-mono border border-[var(--vs-border)]"
                        style={{
                          backgroundColor: active ? "var(--vs-primary)" : "var(--vs-bg)",
                          color: active ? "var(--vs-primary-fg)" : "var(--vs-text)",
                          opacity: active ? 1 : 0.65,
                        }}
                      >
                        {st.label}
                      </span>
                    );
                  })}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[10.5px] font-mono opacity-80 tabular-nums">
                  <span>
                    {videoJobStatus.elapsedSec != null ? `Elapsed ${videoJobStatus.elapsedSec}s` : "Running…"}
                    {videoJobStatus.etaSec != null ? ` · ETA ~${videoJobStatus.etaSec}s` : ""}
                  </span>
                  <span>
                    {videoJobStatus.memoryUsedGb != null && videoJobStatus.memoryTotalGb != null
                      ? `Metal ${videoJobStatus.memoryUsedGb}/${videoJobStatus.memoryTotalGb} GB`
                      : ""}
                    {videoJobStatus.thermalLevel ? ` · Thermal: ${videoJobStatus.thermalLevel}` : ""}
                  </span>
                </div>
                {videoJobStatus.directorContract && (
                  <div className="pt-1 border-t border-[var(--vs-border)]">
                    <button
                      type="button"
                      onClick={() => setInspectorOpen(!inspectorOpen)}
                      className="text-[10.5px] font-mono opacity-85 hover:opacity-100 cursor-pointer"
                      style={{ color: "var(--vs-accent)" }}
                    >
                      Director: {videoJobStatus.directorContract.era_classification}
                      {videoJobStatus.directorContract.grounded_entities.length > 0
                        ? ` · ${videoJobStatus.directorContract.grounded_entities.slice(0, 2).join(", ")}`
                        : ""}
                      {inspectorOpen ? " ▴" : " ▾"}
                    </button>
                    {inspectorOpen && (
                      <div className="mt-1 text-[10.5px] font-mono opacity-75">
                        Era Tag: {videoJobStatus.directorContract.era_tag ?? videoJobStatus.directorContract.era_classification} · Entities: {videoJobStatus.directorContract.grounded_entities.join(", ") || "none"}
                      </div>
                    )}
                  </div>
                )}
                {videoJobStatus.shotThumbnails && videoJobStatus.shotThumbnails.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {videoJobStatus.shotThumbnails.map((src, ti) => (
                      <img
                        key={ti}
                        src={src}
                        alt={`Shot ${ti + 1}`}
                        className="h-10 w-18 rounded object-cover border border-[var(--vs-border)]"
                      />
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {hasJobOverlay ? null : item ? (
          !isImageMode && item.kind === "video" ? (
            <div
              className={`w-full ${aspectClass} rounded-xl overflow-hidden border border-[var(--vs-border)] flex items-center justify-center`}
              style={{ backgroundColor: "var(--vs-media-bg)" }}
            >
              <video
                key={`${item.id}-${item.content_sha256 ?? item.created_at}-${activePlaybackToken}`}
                ref={videoRef}
                src={mediaUrl(item.url)}
                autoPlay
                loop={loop}
                muted={muted}
                playsInline
                onPlay={() => claimPlayback(mediaSessionOwnerId, { hardDetachOthers: true })}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
                onClick={togglePlay}
                className="w-full h-full object-contain cursor-pointer"
              />
            </div>
          ) : (
            <div className="flex flex-col items-center gap-3 w-full">
              <div
                className="w-full rounded-xl border border-[var(--vs-border)] flex items-center justify-center p-2"
                style={{ backgroundColor: "var(--vs-media-bg)" }}
              >
                <img
                  key={`${item.id}-${item.content_sha256 ?? item.created_at}`}
                  src={mediaUrl(item.url)}
                  alt={item.prompt}
                  className="max-h-[420px] rounded-lg object-contain"
                />
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2 text-[11.5px]">
                {item.meta.pq_verified && (
                  <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 px-2.5 py-0.5 font-mono font-medium">
                    PQ Verified ✓
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => void saveMediaToFolder(item)}
                  className="inline-flex items-center gap-1.5 h-7 px-3 rounded-lg bg-[var(--vs-primary)] text-[var(--vs-primary-fg)] text-[12px] font-medium cursor-pointer"
                >
                  <FolderOpen size={13} />
                  <span>{lang === "ar" ? "حفظ في مجلد..." : "Save to Folder…"}</span>
                </button>
                <a
                  href={mediaUrl(item.url)}
                  download={item.file_name}
                  className="inline-flex items-center gap-1.5 h-7 px-3 rounded-lg border border-[var(--vs-border)] hover:bg-[var(--vs-secondary)] text-[12px] font-medium"
                >
                  <DownloadSimple size={13} />
                  <span>{lang === "ar" ? "تنزيل PNG" : "Download PNG"}</span>
                </a>
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="inline-flex items-center gap-1.5 h-7 px-3 rounded-lg border border-[var(--vs-border)] hover:bg-[var(--vs-secondary)] text-[12px] cursor-pointer"
                >
                  <UploadSimple size={13} />
                  <span>{lang === "ar" ? "+ إرفاق مرجع" : "+ Attach Reference"}</span>
                </button>
              </div>
            </div>
          )
        ) : (
          <div
            className="w-full max-w-sm rounded-2xl p-6 text-center space-y-3 border border-[var(--vs-border)]"
            style={{ backgroundColor: "var(--vs-secondary)" }}
          >
            <div className="text-[14px] font-semibold">
              {composerMode === "image"
                ? (lang === "ar" ? "استوديو توليد الصور المباشر" : "Direct Text-to-Image Studio")
                : (lang === "ar" ? "استوديو الفيديو المباشر" : "Direct Text-to-Video Studio")}
            </div>
            <p className="text-[12.5px] opacity-75 m-0">
              {composerMode === "image"
                ? (lang === "ar"
                    ? "اكتب وصف الصورة في مربع الإدخال واضغط إرسال لتوليدها أو تعديلها محلياً."
                    : "Describe your image in the composer and press Send to generate or edit locally.")
                : (lang === "ar"
                    ? "اكتب وصف المشهد في مربع الإدخال واضغط إرسال لتوليد الفيديو مباشرةً."
                    : "Describe your scene in the composer and press Send to generate video directly.")}
            </p>
            <div className="flex items-center justify-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12px] border border-[var(--vs-border)] hover:bg-[var(--vs-bg)] cursor-pointer"
              >
                <UploadSimple size={13} />
                <span>{lang === "ar" ? "+ إرفاق مرجع اختياري" : "+ Attach Reference"}</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Scrubbable GSAP Frame Timeline & Controls */}
      {!hasJobOverlay && !isImageMode && item && item.kind === "video" && (
        <div className="px-4 py-3 border-t border-[var(--vs-border)] space-y-3" style={{ backgroundColor: "var(--vs-secondary)" }}>
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={togglePlay}
                className="h-8 w-8 rounded-full flex items-center justify-center cursor-pointer"
                style={{ backgroundColor: "var(--vs-primary)", color: "var(--vs-primary-fg)" }}
              >
                {playing ? <Pause size={14} weight="fill" /> : <Play size={14} weight="fill" />}
              </button>
              <button
                type="button"
                onClick={() => setLoop(!loop)}
                title={t(lang, "loop")}
                className="h-7 px-2 rounded-md text-[11.5px] inline-flex items-center gap-1 cursor-pointer"
                style={{ color: loop ? "var(--vs-primary)" : "var(--vs-accent)" }}
              >
                <Repeat size={14} />
              </button>
              <button
                type="button"
                onClick={() => setMuted(!muted)}
                title={t(lang, "mute")}
                className="h-7 px-2 rounded-md inline-flex items-center cursor-pointer"
                style={{ color: "var(--vs-accent)" }}
              >
                {muted ? <SpeakerSlash size={15} /> : <SpeakerHigh size={15} />}
              </button>
              {item.meta.plan_label && (
                <span className="rounded-md border border-[var(--vs-border)] bg-[var(--vs-bg)] px-2 py-0.5 text-[11px] font-mono tabular-nums">
                  {item.meta.plan_label}
                </span>
              )}
              {item.meta.pq_verified && (
                <span className="rounded-md border border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 px-2 py-0.5 text-[10.5px] font-mono">
                  PQ Verified ✓
                </span>
              )}
            </div>

            <div className="font-mono text-[12px] tabular-nums" style={{ color: "var(--vs-accent)" }}>
              {formatTimecode(currentTime, fps)} / {formatTimecode(duration, fps)}
            </div>
          </div>

          {/* Scrubbable track */}
          <div
            className="relative h-2 rounded-full border border-[var(--vs-border)] cursor-pointer"
            style={{ backgroundColor: "var(--vs-bg)" }}
            onClick={(e) => {
              if (!videoRef.current || !duration) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
              videoRef.current.currentTime = ratio * duration;
              setCurrentTime(ratio * duration);
            }}
          >
            <div
              className="h-full rounded-full"
              style={{
                width: `${duration ? (currentTime / duration) * 100 : 0}%`,
                backgroundColor: "var(--vs-primary)",
              }}
            />
            <div
              ref={playheadRef}
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 h-3.5 w-3.5 rounded-full shadow"
              style={{ backgroundColor: "var(--vs-accent)", left: "0%" }}
            />
          </div>

          {/* Actions: Remix, Extend, Import, Smart Export MP4 Radix Popover */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void handleRemix()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-[var(--vs-border)] text-[12px] hover:bg-[var(--vs-bg)] cursor-pointer"
              >
                <Shuffle size={13} />
                <span>{t(lang, "remix")}</span>
              </button>
              <button
                type="button"
                onClick={() => void handleExtend()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-[var(--vs-border)] text-[12px] hover:bg-[var(--vs-bg)] cursor-pointer"
              >
                <span>+ {t(lang, "extend")}</span>
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-[var(--vs-border)] text-[12px] hover:bg-[var(--vs-bg)] cursor-pointer"
              >
                <UploadSimple size={13} />
                <span>{lang === "ar" ? "+ مرجع" : "+ Attach Reference"}</span>
              </button>
              <button
                type="button"
                onClick={() => void saveMediaToFolder(item)}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-[var(--vs-border)] text-[12px] hover:bg-[var(--vs-bg)] cursor-pointer"
              >
                <FolderOpen size={13} />
                <span>{lang === "ar" ? "حفظ في مجلد..." : "Save to Folder…"}</span>
              </button>
              <button
                type="button"
                disabled={isolating}
                onClick={() => void handleRemoveMusic()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-[var(--vs-border)] text-[12px] hover:bg-[var(--vs-bg)] cursor-pointer disabled:opacity-50"
              >
                <Waveform size={13} />
                <span>{isolating ? (lang === "ar" ? "عزل..." : "Isolating…") : (lang === "ar" ? "حذف الموسيقى" : "Remove Music")}</span>
              </button>
            </div>

            {/* Smart Export MP4 Radix Popover */}
            <Popover.Root open={exportOpen} onOpenChange={setExportOpen}>
              <Popover.Trigger asChild>
                <button
                  type="button"
                  className="inline-flex items-center gap-1.5 h-7 px-3 rounded-md text-[12px] font-semibold cursor-pointer"
                  style={{ backgroundColor: "var(--vs-primary)", color: "var(--vs-primary-fg)" }}
                >
                  <DownloadSimple size={13} weight="bold" />
                  <span>{t(lang, "exportMp4")}</span>
                  <CaretDown size={11} weight="bold" />
                </button>
              </Popover.Trigger>
              <Popover.Portal>
                <Popover.Content
                  side="top"
                  align="end"
                  sideOffset={8}
                  className="z-50 w-80 rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] text-[var(--text)] p-3 shadow-2xl space-y-3 text-[12px]"
                >
                  {/* Source / Export Metadata Strip */}
                  <div className="rounded-lg p-2.5 space-y-1 font-mono text-[11px] tabular-nums border border-[var(--border-hairline)] bg-[var(--surface-subtle)]">
                    <div className="flex justify-between">
                      <span className="opacity-65">Source</span>
                      <span>
                        {item.meta.width && item.meta.height ? `${item.meta.width}×${item.meta.height}` : "MP4"} · {fps} fps
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="opacity-65">{t(lang, "fileSize")}</span>
                      <span>{formatExactSize(lastExportBytes ?? item.meta.size_bytes)}</span>
                    </div>
                  </div>

                  {/* 1-Click Smart Export Presets */}
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold uppercase tracking-wide opacity-70">
                      {t(lang, "exportPresets")}
                    </div>
                    <div className="space-y-1">
                      {smartPresets.map((sp) => {
                        const selected = exportPreset === sp.id;
                        const PIPELINE_STAGES: { key: string; label: string }[] = [
    { key: "grounding", label: "Grounding" },
    { key: "encoding", label: "Encoding" },
    { key: "keyframe", label: "Keyframe" },
    { key: "video_dit", label: "Neural Video DiT" },
    { key: "audio", label: "Audio Mastering" },
    { key: "muxing", label: "Muxing" },
  ];

  return (
                          <button
                            key={sp.id}
                            type="button"
                            disabled={exporting}
                            onClick={() => {
                              setExportPreset(sp.id);
                              setExportFps(sp.defaultFps);
                              void runExport(sp.id);
                            }}
                            className={`w-full flex items-center justify-between rounded-lg px-2.5 py-2 text-start text-[12px] border transition-colors cursor-pointer ${
                              selected
                                ? "bg-[var(--primary)]/10 border-[var(--primary)] text-[var(--text)]"
                                : "bg-[var(--surface-subtle)] border-[var(--border-hairline)] text-[var(--text)]"
                            }`}
                          >
                            <span className="tabular-nums">{sp.label}</span>
                            {selected ? (
                              <Check size={13} weight="bold" />
                            ) : (
                              <DownloadSimple size={13} className="opacity-70" />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Custom Resolution + FPS */}
                  <div className="space-y-2 pt-1 border-t border-[var(--border-hairline)]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] opacity-75">{t(lang, "customResolution")}</span>
                      <div className="inline-flex gap-1">
                        {(["480p", "720p", "1080p"] as const).map((r) => (
                          <button
                            key={r}
                            type="button"
                            onClick={() => {
                              setExportPreset(null);
                              setExportRes(r);
                            }}
                            className={`px-2 py-0.5 rounded text-[11px] font-mono tabular-nums cursor-pointer ${
                              exportPreset === null && exportRes === r
                                ? "bg-[var(--primary)] text-[var(--primary-fg)]"
                                : "bg-[var(--surface-subtle)] text-[var(--text)]"
                            }`}
                          >
                            {r}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] opacity-75">{t(lang, "fpsLabel")}</span>
                      <div className="inline-flex gap-1">
                        {[24, 30].map((f) => (
                          <button
                            key={f}
                            type="button"
                            onClick={() => setExportFps(f)}
                            className={`px-2 py-0.5 rounded text-[11px] font-mono tabular-nums cursor-pointer ${
                              exportFps === f
                                ? "bg-[var(--primary)] text-[var(--primary-fg)]"
                                : "bg-[var(--surface-subtle)] text-[var(--text)]"
                            }`}
                          >
                            {f} fps
                          </button>
                        ))}
                      </div>
                    </div>

                    <button
                      type="button"
                      disabled={exporting}
                      onClick={() => void runExport()}
                      className="w-full h-8 rounded-lg text-[12px] font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 bg-[var(--primary)] text-[var(--primary-fg)]"
                    >
                      <DownloadSimple size={13} weight="bold" />
                      <span>
                        {exporting
                          ? "Encoding…"
                          : `${t(lang, "exportMp4")} (${exportPreset ? exportPreset.replace("_", " ") : exportRes} · ${exportFps} fps)`}
                      </span>
                    </button>
                  </div>
                </Popover.Content>
              </Popover.Portal>
            </Popover.Root>
          </div>

          {statusMsg && (
            <div className="text-[11.5px] font-mono tabular-nums opacity-85" style={{ color: "var(--vs-accent)" }}>
              {statusMsg}
            </div>
          )}
        </div>
      )}

      <input
        ref={fileRef}
        type="file"
        accept="video/mp4,video/quicktime,image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={(e) => void handleImport(e.target.files)}
      />
    </div>
  );
}
