import { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import {
  ArrowsInSimple,
  ArrowsOutSimple,
  DownloadSimple,
  Pause,
  Play,
  Repeat,
  Shuffle,
  SpeakerHigh,
  SpeakerSlash,
  UploadSimple,
  WarningCircle,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, mediaUrl, ApiError } from "../lib/api";
import { useStore } from "../store";

function formatTimecode(sec: number, fps = 24): string {
  const safe = Math.max(0, sec || 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const frames = Math.floor((safe % 1) * fps);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}:${String(frames).padStart(2, "0")}`;
}

export function VideoStudioPanel({ mediaId }: { mediaId?: string }) {
  const {
    lang,
    mediaItems,
    videoPreset,
    setVideoPreset,
    videoJobStatus,
    importMediaFile,
    exportVideo,
    openSettings,
    setContextPanel,
  } = useStore();

  const videos = mediaItems.filter((m) => m.kind === "video");
  const activeMedia =
    mediaItems.find((m) => m.id === mediaId) ?? videos[0] ?? mediaItems[0] ?? null;

  const [selectedId, setSelectedId] = useState<string | undefined>(activeMedia?.id);
  const [playing, setPlaying] = useState(true);
  const [loop, setLoop] = useState(true);
  const [muted, setMuted] = useState(false);
  const [cinema, setCinema] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [statusMsg, setStatusMsg] = useState("");
  const [exportRes, setExportRes] = useState<"480p" | "720p" | "1080p">("720p");

  const videoRef = useRef<HTMLVideoElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (mediaId) setSelectedId(mediaId);
  }, [mediaId]);

  const item = mediaItems.find((m) => m.id === selectedId) ?? activeMedia;
  const fps = item?.meta.fps ?? 24;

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
      setSelectedId(imported.id);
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

  const handleExport = async () => {
    if (!item) return;
    setStatusMsg("Exporting…");
    const res = await exportVideo(item.id, exportRes);
    if (res) {
      const a = document.createElement("a");
      a.href = mediaUrl(res.download_url);
      a.download = res.file_name;
      a.click();
      setStatusMsg(`Exported ${exportRes} MP4.`);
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

  return (
    <div
      data-video-preset={String(videoPreset)}
      className={`video-studio-surface flex flex-col ${
        cinema ? "fixed inset-0 z-50" : "h-full"
      }`}
    >
      {/* Top toolbar: Preset 1 (#E2E8F0) / Preset 2 (#F59E0B) + Takes + Full Cinema */}
      <div className="px-4 py-2.5 border-b border-white/10 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 overflow-x-auto">
          {videos.slice(0, 5).map((v, i) => (
            <button
              key={v.id}
              type="button"
              onClick={() => setSelectedId(v.id)}
              className="px-2.5 py-1 rounded-md text-[12px] font-medium whitespace-nowrap transition-colors cursor-pointer"
              style={{
                backgroundColor: item?.id === v.id ? "var(--vs-primary)" : "var(--vs-secondary)",
                color: item?.id === v.id ? "#060709" : "var(--vs-text)",
              }}
            >
              {t(lang, "take")} {i + 1}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {/* Instant Preset 1 / Preset 2 switch */}
          <div className="inline-flex rounded-lg p-0.5" style={{ backgroundColor: "var(--vs-secondary)" }}>
            <button
              type="button"
              onClick={() => setVideoPreset(1)}
              className="px-2 py-0.5 rounded-md text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: videoPreset === 1 ? "#E2E8F0" : "transparent",
                color: videoPreset === 1 ? "#060709" : "var(--vs-text)",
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
            className="h-7 w-7 flex items-center justify-center rounded-md hover:bg-white/10 cursor-pointer"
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
            className="w-full max-w-md mb-4 rounded-xl p-4 border border-white/10 space-y-2"
            style={{ backgroundColor: "var(--vs-secondary)" }}
          >
            {videoJobStatus.error ? (
              <>
                <div className="flex items-center gap-2 text-[13px] font-medium" style={{ color: "var(--vs-accent)" }}>
                  <WarningCircle size={16} />
                  <span>{t(lang, "openWeightsNeeded")}</span>
                </div>
                <p className="text-[12.5px] opacity-80 m-0">{videoJobStatus.error}</p>
                <div className="flex gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => openSettings("models")}
                    className="px-3 py-1.5 rounded-lg text-[12px] font-semibold cursor-pointer"
                    style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
                  >
                    {t(lang, "openModelManager")}
                  </button>
                  <button
                    type="button"
                    onClick={() => fileRef.current?.click()}
                    className="px-3 py-1.5 rounded-lg text-[12px] border border-white/15 cursor-pointer"
                  >
                    {t(lang, "importMedia")}
                  </button>
                </div>
              </>
            ) : (
              <>
                <div className="flex justify-between text-[12px] tabular-nums">
                  <span>{videoJobStatus.stage}</span>
                  <span>{videoJobStatus.progress}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className="h-full transition-all"
                    style={{ width: `${videoJobStatus.progress}%`, backgroundColor: "var(--vs-primary)" }}
                  />
                </div>
              </>
            )}
          </div>
        )}

        {item ? (
          item.kind === "video" ? (
            <div className={`w-full ${aspectClass} rounded-xl overflow-hidden bg-black border border-white/10 flex items-center justify-center`}>
              <video
                ref={videoRef}
                src={mediaUrl(item.url)}
                autoPlay
                loop={loop}
                muted={muted}
                playsInline
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
                onClick={togglePlay}
                className="w-full h-full object-contain cursor-pointer"
              />
            </div>
          ) : (
            <img
              src={mediaUrl(item.url)}
              alt={item.prompt}
              className="max-h-[420px] rounded-xl border border-white/10 object-contain"
            />
          )
        ) : (
          <div
            className="w-full max-w-sm rounded-2xl p-6 text-center space-y-3 border border-white/10"
            style={{ backgroundColor: "var(--vs-secondary)" }}
          >
            <div className="text-[14px] font-semibold">{t(lang, "openWeightsNeeded")}</div>
            <p className="text-[12.5px] opacity-75 m-0">{t(lang, "openWeightsHint")}</p>
            <div className="flex items-center justify-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => openSettings("models")}
                className="px-3 py-1.5 rounded-lg text-[12.5px] font-semibold cursor-pointer"
                style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
              >
                {t(lang, "openModelManager")}
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12.5px] border border-white/15 hover:bg-white/5 cursor-pointer"
              >
                <UploadSimple size={14} />
                <span>{t(lang, "importMedia")}</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Scrubbable GSAP Frame Timeline & Controls */}
      {item && item.kind === "video" && (
        <div className="px-4 py-3 border-t border-white/10 space-y-3" style={{ backgroundColor: "var(--vs-secondary)" }}>
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={togglePlay}
                className="h-8 w-8 rounded-full flex items-center justify-center cursor-pointer"
                style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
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
            </div>

            <div className="font-mono text-[12px] tabular-nums" style={{ color: "var(--vs-accent)" }}>
              {formatTimecode(currentTime, fps)} / {formatTimecode(duration, fps)}
            </div>
          </div>

          {/* Scrubbable track */}
          <div
            className="relative h-2 rounded-full bg-white/10 cursor-pointer"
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

          {/* Actions: Remix, Extend, Export MP4 */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void handleRemix()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-white/15 text-[12px] hover:bg-white/5 cursor-pointer"
              >
                <Shuffle size={13} />
                <span>{t(lang, "remix")}</span>
              </button>
              <button
                type="button"
                onClick={() => void handleExtend()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-white/15 text-[12px] hover:bg-white/5 cursor-pointer"
              >
                <span>+ {t(lang, "extend")}</span>
              </button>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md border border-white/15 text-[12px] hover:bg-white/5 cursor-pointer"
              >
                <UploadSimple size={13} />
                <span>{t(lang, "importMedia")}</span>
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <select
                value={exportRes}
                onChange={(e) => setExportRes(e.target.value as "480p" | "720p" | "1080p")}
                className="h-7 rounded-md bg-black/40 border border-white/15 px-2 text-[11.5px] tabular-nums"
              >
                <option value="480p">480p</option>
                <option value="720p">720p</option>
                <option value="1080p">1080p</option>
              </select>
              <button
                type="button"
                onClick={() => void handleExport()}
                className="inline-flex items-center gap-1 h-7 px-3 rounded-md text-[12px] font-semibold cursor-pointer"
                style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
              >
                <DownloadSimple size={13} weight="bold" />
                <span>{t(lang, "exportMp4")}</span>
              </button>
            </div>
          </div>

          {statusMsg && (
            <div className="text-[11.5px] opacity-80" style={{ color: "var(--vs-accent)" }}>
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
