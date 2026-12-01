import {
  ArrowsOut,
  ArrowsIn,
  DownloadSimple,
  FilmStrip,
  Pause,
  Play,
  PlusCircle,
  Repeat,
  SpeakerHigh,
  SpeakerSlash,
  Sparkle,
} from "@phosphor-icons/react";
import gsap from "gsap";
import { useEffect, useRef, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";

function formatTimecode(seconds: number, fps = 24): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const frames = Math.floor((safe - Math.floor(safe)) * fps);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}:${String(frames).padStart(2, "0")}`;
}

export function VideoStudioCanvas() {
  const {
    lang,
    videoPreset,
    setVideoPreset,
    videoTakes,
    activeVideoTakeId,
    setActiveVideoTakeId,
    remixMedia,
    extendVideoTake,
  } = useRheniumStore();

  const copy = t(lang);
  const videoRef = useRef<HTMLVideoElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);

  const [playing, setPlaying] = useState(true);
  const [looping, setLooping] = useState(true);
  const [muted, setMuted] = useState(true);
  const [volume, setVolume] = useState(0.8);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(4);
  const [cinema, setCinema] = useState(false);
  const [exportRes, setExportRes] = useState<"480p" | "720p" | "1080p">("720p");
  const [exporting, setExporting] = useState(false);
  const [extending, setExtending] = useState(false);

  const activeTake = videoTakes.find((v) => v.id === activeVideoTakeId) ?? videoTakes[0] ?? null;
  const fps = activeTake?.meta.fps ?? 24;
  const aspect = activeTake?.meta.aspect ?? "16:9";

  // Smooth GSAP playhead glide synced to video playback
  useEffect(() => {
    const pct = duration > 0 ? Math.min(100, Math.max(0, (currentTime / duration) * 100)) : 0;
    if (playheadRef.current) {
      gsap.to(playheadRef.current, {
        width: `${pct}%`,
        duration: 0.08,
        ease: "none",
        overwrite: "auto",
      });
    }
  }, [currentTime, duration]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    el.muted = muted;
    el.volume = volume;
  }, [muted, volume, activeTake?.id]);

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

  const scrubToClientX = (clientX: number) => {
    const track = trackRef.current;
    const el = videoRef.current;
    if (!track || !el || duration <= 0) return;
    const rect = track.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const target = ratio * duration;
    el.currentTime = target;
    setCurrentTime(target);
  };

  const handleExport = async () => {
    if (!activeTake) return;
    setExporting(true);
    try {
      const res = await fetch("/api/video/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ media_id: activeTake.id, resolution: exportRes }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.download_url) window.open(data.download_url, "_blank");
      }
    } finally {
      setExporting(false);
    }
  };

  const handleExtend = async () => {
    if (!activeTake) return;
    setExtending(true);
    try {
      await extendVideoTake(activeTake.id);
    } finally {
      setExtending(false);
    }
  };

  const aspectClass =
    aspect === "9:16"
      ? "aspect-[9/16] max-h-[420px] mx-auto"
      : aspect === "1:1"
      ? "aspect-square max-h-[380px] mx-auto"
      : "aspect-video w-full";

  const studioBody = (
    <div
      className="h-full flex flex-col p-3.5 gap-3 overflow-y-auto"
      style={{ backgroundColor: "var(--vs-bg)", color: "var(--vs-text)" }}
    >
      {/* Top Take Tabs + Preset 1 / Preset 2 Toggle */}
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-1 overflow-x-auto">
          {videoTakes.length === 0 ? (
            <span className="text-xs opacity-60 px-2 py-1">No takes yet</span>
          ) : (
            videoTakes.map((take, idx) => {
              const active = take.id === activeTake?.id;
              return (
                <button
                  key={take.id}
                  type="button"
                  onClick={() => setActiveVideoTakeId(take.id)}
                  className="px-2.5 py-1 rounded-lg text-xs font-medium shrink-0 transition-colors"
                  style={{
                    backgroundColor: active ? "var(--vs-primary)" : "var(--vs-secondary)",
                    color: active ? "#060709" : "var(--vs-text)",
                  }}
                >
                  Take {take.meta.take_number ?? videoTakes.length - idx}
                </button>
              );
            })
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <div className="flex items-center p-0.5 rounded-lg text-[11px]" style={{ backgroundColor: "var(--vs-secondary)" }}>
            <button
              type="button"
              onClick={() => setVideoPreset("1")}
              className="px-2 py-0.5 rounded-md font-medium"
              style={{
                backgroundColor: videoPreset === "1" ? "var(--vs-accent)" : "transparent",
                color: videoPreset === "1" ? "#060709" : "var(--vs-text)",
              }}
            >
              {copy.preset1}
            </button>
            <button
              type="button"
              onClick={() => setVideoPreset("2")}
              className="px-2 py-0.5 rounded-md font-medium"
              style={{
                backgroundColor: videoPreset === "2" ? "var(--vs-accent)" : "transparent",
                color: videoPreset === "2" ? "#060709" : "var(--vs-text)",
              }}
            >
              {copy.preset2}
            </button>
          </div>

          <button
            type="button"
            onClick={() => setCinema(!cinema)}
            className="h-7 px-2 rounded-lg text-xs flex items-center gap-1"
            style={{ backgroundColor: "var(--vs-secondary)", color: "var(--vs-accent)" }}
            title={cinema ? copy.exitCinema : copy.fullCinema}
          >
            {cinema ? <ArrowsIn size={13} /> : <ArrowsOut size={13} />}
          </button>
        </div>
      </div>

      {/* Adaptive Viewport */}
      {activeTake ? (
        <>
          <div
            className="rounded-2xl overflow-hidden border flex items-center justify-center p-2"
            style={{ backgroundColor: "#020304", borderColor: "rgba(255,255,255,0.08)" }}
          >
            <div className={`relative overflow-hidden rounded-xl ${aspectClass}`}>
              <video
                ref={videoRef}
                key={activeTake.id}
                src={activeTake.url}
                autoPlay
                loop={looping}
                muted={muted}
                playsInline
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || activeTake.meta.duration_sec || 4)}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                className="w-full h-full object-cover block"
              />
              <span
                className="absolute top-2 start-2 text-[10px] font-mono px-2 py-0.5 rounded-full"
                style={{ backgroundColor: "rgba(6,7,9,0.82)", color: activeTake.meta.is_neural ? "var(--vs-primary)" : "#F59E0B" }}
              >
                {activeTake.meta.is_neural
                  ? `NEURAL LOCAL RENDER (${activeTake.meta.model_id ?? "LTX-Video"})`
                  : "LOCAL PROCEDURAL TEST CLIP (Open Weights Not Installed)"}
              </span>
            </div>
          </div>

          {/* GSAP Scrubbable MM:SS:FF Frame Timeline */}
          <div
            className="rounded-xl p-3 space-y-2.5 border"
            style={{ backgroundColor: "var(--vs-secondary)", borderColor: "rgba(255,255,255,0.08)" }}
          >
            <div className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={togglePlay}
                  className="h-7 w-7 rounded-full flex items-center justify-center"
                  style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
                >
                  {playing ? <Pause size={13} weight="fill" /> : <Play size={13} weight="fill" />}
                </button>
                <button
                  type="button"
                  onClick={() => setLooping(!looping)}
                  className="px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1"
                  style={{
                    backgroundColor: looping ? "rgba(187,242,70,0.16)" : "transparent",
                    color: looping ? "var(--vs-primary)" : "var(--vs-accent)",
                  }}
                >
                  <Repeat size={12} />
                  <span>Loop</span>
                </button>
                <button
                  type="button"
                  onClick={() => setMuted(!muted)}
                  className="p-1 rounded-md opacity-80 hover:opacity-100"
                >
                  {muted ? <SpeakerSlash size={14} /> : <SpeakerHigh size={14} />}
                </button>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={muted ? 0 : volume}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setVolume(v);
                    setMuted(v === 0);
                  }}
                  className="w-16 accent-[#BBF246]"
                />
              </div>

              <div className="font-mono text-xs tracking-wide" style={{ color: "var(--vs-primary)" }}>
                {formatTimecode(currentTime, fps)}{" "}
                <span className="opacity-50 text-[11px]" style={{ color: "var(--vs-text)" }}>
                  / {formatTimecode(duration, fps)}
                </span>
              </div>
            </div>

            {/* Interactive Scrub Track */}
            <div
              ref={trackRef}
              onPointerDown={(e) => {
                scrubToClientX(e.clientX);
                const onMove = (ev: PointerEvent) => scrubToClientX(ev.clientX);
                const onUp = () => {
                  window.removeEventListener("pointermove", onMove);
                  window.removeEventListener("pointerup", onUp);
                };
                window.addEventListener("pointermove", onMove);
                window.addEventListener("pointerup", onUp);
              }}
              className="relative h-6 rounded-lg overflow-hidden cursor-ew-resize flex items-center"
              style={{ backgroundColor: "#060709" }}
            >
              {/* Subtle frame ticks */}
              <div className="absolute inset-0 flex justify-between px-2 items-end opacity-25 pointer-events-none">
                {Array.from({ length: 24 }).map((_, i) => (
                  <div key={i} className={`w-px bg-white ${i % 6 === 0 ? "h-3" : "h-1.5"}`} />
                ))}
              </div>
              <div
                ref={playheadRef}
                className="h-full relative"
                style={{ width: "0%", backgroundColor: "rgba(187, 242, 70, 0.22)" }}
              >
                <div
                  className="absolute inset-y-0 end-0 w-0.5"
                  style={{ backgroundColor: "var(--vs-primary)" }}
                />
              </div>
            </div>
          </div>

          {/* Prompt Caption + Actions: Remix | Extend | Export MP4 (480p/720p/1080p) */}
          <div className="text-xs opacity-75 leading-relaxed px-0.5">{activeTake.prompt}</div>

          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              onClick={() => remixMedia(activeTake)}
              className="px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5"
              style={{ backgroundColor: "var(--vs-secondary)", color: "var(--vs-text)" }}
            >
              <Sparkle size={13} style={{ color: "var(--vs-primary)" }} />
              <span>{copy.remix}</span>
            </button>

            <button
              type="button"
              disabled={extending}
              onClick={() => void handleExtend()}
              className="px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 disabled:opacity-50"
              style={{ backgroundColor: "var(--vs-secondary)", color: "var(--vs-text)" }}
            >
              <PlusCircle size={13} style={{ color: "var(--vs-accent)" }} />
              <span>{extending ? "Extending..." : copy.extend}</span>
            </button>

            <div className="ms-auto flex items-center gap-1.5">
              <select
                value={exportRes}
                onChange={(e) => setExportRes(e.target.value as "480p" | "720p" | "1080p")}
                className="h-8 px-2 rounded-lg text-xs font-mono outline-none"
                style={{ backgroundColor: "var(--vs-secondary)", color: "var(--vs-text)" }}
              >
                <option value="480p">480p</option>
                <option value="720p">720p</option>
                <option value="1080p">1080p</option>
              </select>
              <button
                type="button"
                disabled={exporting}
                onClick={() => void handleExport()}
                className="h-8 px-3 rounded-lg text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
                style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
              >
                <DownloadSimple size={13} weight="bold" />
                <span>{exporting ? "Exporting..." : copy.exportMp4}</span>
              </button>
            </div>
          </div>
        </>
      ) : (
        <div className="flex-1 flex flex-col items-center justify-center text-center p-6 space-y-2 opacity-75">
          <FilmStrip size={32} style={{ color: "var(--vs-primary)" }} />
          <div className="text-sm font-medium">RHENIUM-Video Studio Ready</div>
          <p className="text-xs max-w-xs opacity-70 m-0">
            Switch the bottom dock to <strong>Video</strong> mode to generate local takes with LTX-Video 2B or Wan2.1-T2V-1.3B.
          </p>
        </div>
      )}
    </div>
  );

  if (cinema) {
    return (
      <div className="fixed inset-0 z-50" style={{ backgroundColor: "var(--vs-bg)" }}>
        {studioBody}
      </div>
    );
  }
  return studioBody;
}
