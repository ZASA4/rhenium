import { useEffect, useMemo, useRef, useState } from "react";
import * as Collapsible from "@radix-ui/react-collapsible";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import * as Popover from "@radix-ui/react-popover";
import * as Slider from "@radix-ui/react-slider";
import {
  ArrowsClockwise,
  ArrowUp,
  BookOpenText,
  CaretDown,
  ChatCircle,
  Check,
  Clock,
  FilmSlate,
  FilmStrip,
  FolderSimple,
  Globe,
  Image as ImageIcon,
  LockSimple,
  LockSimpleOpen,
  Microphone,
  Paperclip,
  Plus,
  Quotes,
  Sparkle,
  Stop,
  Trash,
  VideoCamera as VideoCameraIcon,
  X,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson } from "../lib/api";
import { detectDominantDirection } from "../lib/bidi";
import { useStore } from "../store";
import type { ComposerMode, EffortLevel, ImageModelId, NarratorVoiceId, SceneBeat, VideoAspect, VideoCamera, VideoModelId } from "../types";

interface Props {
  centered?: boolean;
}

const DURATION_PRESETS: { sec: number; label: string }[] = [
  { sec: 4, label: "4s" },
  { sec: 8, label: "8s" },
  { sec: 15, label: "15s" },
  { sec: 30, label: "30s" },
  { sec: 59, label: "59s" },
  { sec: 75, label: "1:15" },
];

const VIDEO_MODELS: { id: VideoModelId; label: string; ram: string }[] = [
  { id: "rhenium-cinema-stack", label: "RHENIUM Cinema Stack", ram: "10.5 GB" },
  { id: "ltx-2.3-mlx-q4", label: "LTX-2.3 Q4 (MLX)", ram: "10.5 GB" },
  { id: "ltx-video-2b", label: "LTX-Video 2B", ram: "8 GB" },
  { id: "wan2.1-t2v-1.3b", label: "Wan2.1-T2V-1.3B", ram: "8 GB" },
];

const IMAGE_MODELS: { id: ImageModelId; label: string; ram: string }[] = [
  { id: "z-image-turbo-mflux-4bit", label: "Z-Image-Turbo (Ultra 6B MLX)", ram: "5.5 GB" },
  { id: "flux2-klein-4b-mflux-4bit", label: "FLUX.2-klein-4B (Fast + Edit MLX)", ram: "4.3 GB" },
  { id: "sdxl-turbo-local", label: "SDXL-Turbo (Draft)", ram: "6.5 GB" },
  { id: "cartography-50m-v2", label: "50m Cartography v2", ram: "0.2 GB" },
];

const NARRATOR_VOICES: { id: NarratorVoiceId; labelAr: string; labelEn: string }[] = [
  { id: "ar-SA-HamedNeural", labelAr: "حامد الوثائقي", labelEn: "Hamed (Documentary)" },
  { id: "ar-IQ-BasselNeural", labelAr: "باسل", labelEn: "Bassel" },
  { id: "ar-EG-ShakirNeural", labelAr: "شاكر", labelEn: "Shakir" },
  { id: "ar-SA-ZariyahNeural", labelAr: "زارية", labelEn: "Zariyah" },
  { id: "piper-ar-kareem", labelAr: "كريم Offline", labelEn: "Kareem Offline" },
];

function fmtClock(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function fmtDurationBadge(sec: number): string {
  if (sec === 75) return "1:15";
  return `${sec}s`;
}

function buildAutoBeats(totalSec: number): SceneBeat[] {
  const uid = (i: number) => `beat_${Date.now()}_${i}`;
  if (totalSec >= 55) {
    const b1 = 15;
    const b2 = Math.min(totalSec - 10, 40);
    return [
      { id: uid(0), start_sec: 0, end_sec: b1, prompt: "Establishing wide shot, atmospheric lighting", camera: "zoom_in" },
      { id: uid(1), start_sec: b1, end_sec: b2, prompt: "Primary subject focus, continuous motion", camera: "orbit" },
      { id: uid(2), start_sec: b2, end_sec: totalSec, prompt: "Closing reveal, calm horizon", camera: "pan_left" },
    ];
  }
  const mid = Math.round(totalSec / 2);
  return [
    { id: uid(0), start_sec: 0, end_sec: mid, prompt: "Opening frame, crisp depth of field", camera: "zoom_in" },
    { id: uid(1), start_sec: mid, end_sec: totalSec, prompt: "Continuous camera sweep to closing beat", camera: "orbit" },
  ];
}

export function PromptComposer({ centered = false }: Props) {
  const {
    lang,
    composerMode,
    setComposerMode,
    effort,
    setEffort,
    citedMode,
    setCitedMode,
    webSearchMode,
    setWebSearchMode,
    imageModelId,
    setImageModelId,
    activeProjectId,
    setActiveProjectId,
    projects,
    modelsInfo,
    startingModels,
    modelStatusNote,
    startOrRefreshLocalModels,
    selectedModelId,
    setSelectedModelId,
    quotedText,
    setQuotedText,
    composerDraft,
    setComposerDraft,
    isStreaming,
    sendMessage,
    stopStreaming,
    messages,
    personalize,
    videoModelId,
    videoVoiceId,
    videoAspect,
    videoCamera,
    videoDuration,
    videoSeedLock,
    videoSeed,
    videoSceneBeats,
    setVideoOptions,
    openSettings,
  } = useStore();

  const [attachments, setAttachments] = useState<{ name: string; file_name?: string; staged_id?: string; url: string; contentType?: string }[]>([]);
  const [listening, setListening] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const [effortOpen, setEffortOpen] = useState(false);
  const [durationOpen, setDurationOpen] = useState(false);
  const [beatsOpen, setBeatsOpen] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const recognitionRef = useRef<{ stop: () => void } | null>(null);

  const hiddenTools = new Set(personalize?.profile.hidden_tools ?? []);
  const customCommands = personalize?.profile.commands ?? [];

  const liveChatModels = useMemo(
    () => (modelsInfo?.chat_models ?? []).filter((m) => m.status === "live"),
    [modelsInfo]
  );

  const activeModel = liveChatModels.find((m) => m.id === selectedModelId) ?? liveChatModels[0];

  const catalogVideoModels = useMemo(() => {
    const map = new Map((modelsInfo?.models ?? []).map((m) => [m.id, m]));
    return VIDEO_MODELS.map((vm) => ({
      ...vm,
      installed: Boolean(map.get(vm.id)?.weights_installed),
    }));
  }, [modelsInfo]);

  const catalogImageModels = useMemo(() => {
    const map = new Map((modelsInfo?.models ?? []).map((m) => [m.id, m]));
    return IMAGE_MODELS.map((im) => ({
      ...im,
      installed: Boolean(map.get(im.id)?.weights_installed),
    }));
  }, [modelsInfo]);

  const activeImageModel = catalogImageModels.find((m) => m.id === imageModelId) ?? catalogImageModels[0];

  const activeVideoModel = catalogVideoModels.find((m) => m.id === videoModelId) ?? catalogVideoModels[0];

  const segmentCount = useMemo(() => Math.max(1, Math.ceil(videoDuration / 8)), [videoDuration]);

  // Slash command autocomplete when typing "/"
  const slashMatches = useMemo(() => {
    const trimmed = composerDraft.trimStart();
    if (!trimmed.startsWith("/") || trimmed.includes(" ")) return [];
    const q = trimmed.toLowerCase();
    const builtIn = [{ name: "/dev", description: t(lang, "customize"), template: "" }];
    return [...builtIn, ...customCommands].filter((c) => c.name.startsWith(q));
  }, [composerDraft, customCommands, lang]);

  // Listen for Native macOS Swift APFS-staged files (window.rheniumNative bridge)
  useEffect(() => {
    const onStaged = async (ev: Event) => {
      const custom = ev as CustomEvent<{ staged_id: string; filename: string; size_bytes: number; mime_type?: string }[]>;
      const items = Array.isArray(custom.detail) ? custom.detail : [];
      for (const item of items) {
        try {
          const res = await apiJson<{
            staged_id: string;
            file_name: string;
            original_name: string;
            url: string;
          }>("/api/ingest/staged", {
            method: "POST",
            body: JSON.stringify({ staged_id: item.staged_id, filename: item.filename }),
          });
          setAttachments((prev) => [
            ...prev,
            {
              name: res.original_name || item.filename,
              file_name: res.file_name,
              staged_id: res.staged_id,
              url: res.url,
              contentType: item.mime_type,
            },
          ]);
        } catch {
          // ignore failed staged ingest
        }
      }
    };
    window.addEventListener("rhenium:files-staged", onStaged as EventListener);
    return () => window.removeEventListener("rhenium:files-staged", onStaged as EventListener);
  }, []);

  const triggerAttachPicker = () => {
    const bridge = (
      window as unknown as {
        webkit?: { messageHandlers?: { rheniumNative?: { postMessage: (msg: unknown) => void } } };
      }
    ).webkit?.messageHandlers?.rheniumNative;
    if (bridge) {
      setToolsOpen(false);
      bridge.postMessage({ action: "pick_files", multiple: true });
      return;
    }
    fileInputRef.current?.click();
  };

  // Auto-resize textarea cleanly
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [composerDraft]);

  const inputDir = composerDraft ? detectDominantDirection(composerDraft) : lang === "ar" ? "rtl" : "ltr";

  const cameraLabel = (cam: VideoCamera) =>
    cam === "zoom_in"
      ? t(lang, "camZoomIn")
      : cam === "pan_left"
      ? t(lang, "camPanLeft")
      : cam === "orbit"
      ? t(lang, "camOrbit")
      : t(lang, "camStatic");

  const handleDurationChange = (nextSec: number) => {
    const clamped = Math.max(2, Math.min(75, Math.round(nextSec)));
    if (clamped < 15 && videoSceneBeats.length > 0) {
      setVideoOptions({ duration: clamped, sceneBeats: [] });
      setBeatsOpen(false);
    } else if (videoSceneBeats.length > 0) {
      const updated = videoSceneBeats.map((b, idx) =>
        idx === videoSceneBeats.length - 1
          ? { ...b, end_sec: Math.max(b.start_sec + 1, clamped) }
          : b
      );
      setVideoOptions({ duration: clamped, sceneBeats: updated });
    } else {
      setVideoOptions({ duration: clamped });
    }
  };

  const handleAddBeat = () => {
    const lastEnd = videoSceneBeats.length > 0 ? videoSceneBeats[videoSceneBeats.length - 1].end_sec : 0;
    const start = Math.min(lastEnd, Math.max(0, videoDuration - 4));
    const end = Math.min(videoDuration, Math.max(start + 4, videoDuration));
    const next: SceneBeat = {
      id: `beat_${Date.now()}`,
      start_sec: start,
      end_sec: end,
      prompt: "",
      camera: "static",
    };
    setVideoOptions({ sceneBeats: [...videoSceneBeats, next] });
    setBeatsOpen(true);
  };

  const updateBeat = (id: string, patch: Partial<SceneBeat>) => {
    setVideoOptions({
      sceneBeats: videoSceneBeats.map((b) => (b.id === id ? { ...b, ...patch } : b)),
    });
  };

  const removeBeat = (id: string) => {
    setVideoOptions({ sceneBeats: videoSceneBeats.filter((b) => b.id !== id) });
  };

  const handleSubmit = async () => {
    if (isStreaming) {
      stopStreaming();
      return;
    }
    const text = composerDraft.trim();
    if (!text) return;
    const atts = [...attachments];
    setAttachments([]);
    await sendMessage(text, atts);
  };

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || !files.length) return;
    for (const file of Array.from(files)) {
      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await apiJson<{ file_name: string; original_name: string; url: string; content_type?: string }>("/api/ingest/file", {
          method: "POST",
          body: fd,
        });
        setAttachments((prev) => [...prev, { name: res.original_name, file_name: res.file_name, url: res.url, contentType: res.content_type }]);
      } catch {
        // ignore failed upload
      }
    }
    setToolsOpen(false);
  };

  const toggleVoice = () => {
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => unknown; webkitSpeechRecognition?: new () => unknown })
        .SpeechRecognition ??
      (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition;
    if (!SpeechRec) return;

    const rec = new SpeechRec() as {
      lang: string;
      continuous: boolean;
      interimResults: boolean;
      onresult: (e: { results: ArrayLike<{ 0: { transcript: string } }> }) => void;
      onend: () => void;
      start: () => void;
      stop: () => void;
    };
    rec.lang = lang === "ar" ? "ar-SA" : "en-US";
    rec.continuous = false;
    rec.interimResults = false;
    rec.onresult = (e) => {
      const spoken = Array.from(e.results)
        .map((r) => r[0].transcript)
        .join(" ")
        .trim();
      if (spoken) {
        setComposerDraft(composerDraft ? `${composerDraft} ${spoken}` : spoken);
      }
    };
    rec.onend = () => setListening(false);
    recognitionRef.current = rec;
    setListening(true);
    setToolsOpen(false);
    rec.start();
  };

  const placeholder =
    composerMode === "video"
      ? t(lang, "placeholderVideo")
      : composerMode === "image"
      ? t(lang, "placeholderImage")
      : t(lang, "placeholderChat");

  const effortLabel = (e: EffortLevel) =>
    e === "low"
      ? t(lang, "effortLow")
      : e === "medium"
      ? t(lang, "effortMedium")
      : e === "high"
      ? t(lang, "effortHigh")
      : e === "xhigh"
      ? t(lang, "effortXHigh")
      : t(lang, "effortMax");

  const activeProject = projects.find((p) => p.id === activeProjectId);
  const hasDraft = Boolean(composerDraft.trim());
  const isVideoReady = composerMode === "video" && hasDraft && !isStreaming;

  return (
    <div
      className={`w-full mx-auto ${centered ? "max-w-[720px]" : ""}`}
      style={centered ? undefined : { maxWidth: "var(--reading-width)" }}
    >
      {/* Slash command autocomplete popup */}
      {slashMatches.length > 0 && (
        <div className="mb-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] shadow-lg overflow-hidden">
          {slashMatches.slice(0, 6).map((cmd) => (
            <button
              key={cmd.name}
              type="button"
              onClick={() => {
                setComposerDraft(`${cmd.name} `);
                textareaRef.current?.focus();
              }}
              className="w-full flex items-center justify-between px-3 py-2 text-[13px] hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
            >
              <span className="font-mono font-medium text-[var(--text)]">{cmd.name}</span>
              <span className="text-[12px] text-[var(--text-muted)] truncate ms-3">{cmd.description}</span>
            </button>
          ))}
        </div>
      )}

      {/* Main floating composer */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
        }}
        onDrop={(e) => {
          e.preventDefault();
          if (e.dataTransfer?.files?.length) {
            void handleFileUpload(e.dataTransfer.files);
          }
        }}
        className="rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-[0_2px_16px_rgba(0,0,0,0.04)] transition-shadow focus-within:shadow-[0_4px_24px_rgba(0,0,0,0.07)]"
      >
        {/* Quoted selection pill */}
        {quotedText && (
          <div className="px-3.5 pt-3 flex items-start justify-between gap-2">
            <div className="flex items-start gap-2 rounded-lg bg-[var(--surface-subtle)] px-2.5 py-1.5 text-[12.5px] text-[var(--text-muted)] flex-1 min-w-0">
              <Quotes size={14} className="shrink-0 mt-0.5" />
              <span className="line-clamp-2 bidi-auto">{quotedText}</span>
            </div>
            <button
              type="button"
              onClick={() => setQuotedText("")}
              className="p-1 text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
            >
              <X size={14} />
            </button>
          </div>
        )}

        {/* Active context chips (Project / Cited / Web Search / Attachments) */}
        {(activeProject || citedMode || webSearchMode || attachments.length > 0) && (
          <div className="px-3.5 pt-2.5 flex flex-wrap items-center gap-1.5">
            {webSearchMode && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11.5px] font-medium">
                <Globe size={12} />
                <span>{lang === "ar" ? "بحث الويب" : "Web Search"}</span>
                <button
                  type="button"
                  onClick={() => setWebSearchMode(false)}
                  className="ms-0.5 text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
                >
                  <X size={11} />
                </button>
              </span>
            )}
            {activeProject && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11.5px] font-medium">
                <FolderSimple size={12} />
                <span>{activeProject.name}</span>
                <button
                  type="button"
                  onClick={() => setActiveProjectId(null)}
                  className="ms-0.5 text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
                >
                  <X size={11} />
                </button>
              </span>
            )}
            {citedMode && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11.5px] font-medium">
                <BookOpenText size={12} />
                <span>{t(lang, "citedMode")}</span>
                <button
                  type="button"
                  onClick={() => setCitedMode(false)}
                  className="ms-0.5 text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
                >
                  <X size={11} />
                </button>
              </span>
            )}
            {composerMode === "image" && attachments.some((a) => a.contentType?.startsWith("image/") || /\.(png|jpe?g|webp)$/i.test(a.name)) && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[#15171E] text-[#BBF246] border border-[#BBF246]/40 px-2.5 py-0.5 text-[11.5px] font-medium">
                <Sparkle size={11} />
                <span>{lang === "ar" ? "تعديل الصورة (Img2Img / InstructPix2Pix)" : "Photo Edit (Img2Img / InstructPix2Pix)"}</span>
              </span>
            )}
            {attachments.map((att, idx) => (
              <span
                key={`${att.url}-${idx}`}
                className="inline-flex items-center gap-1 rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11.5px]"
              >
                <Paperclip size={11} />
                <span className="max-w-[140px] truncate">{att.name}</span>
                <button
                  type="button"
                  onClick={() => setAttachments((prev) => prev.filter((_, i) => i !== idx))}
                  className="ms-0.5 text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
                >
                  <X size={11} />
                </button>
              </span>
            ))}
          </div>
        )}

        {/* Textarea */}
        <textarea
          ref={textareaRef}
          rows={centered ? 2 : 1}
          dir={inputDir}
          value={composerDraft}
          onChange={(e) => setComposerDraft(e.target.value)}
          onPaste={(e) => {
            const pastedFiles = e.clipboardData?.files;
            if (pastedFiles && pastedFiles.length > 0) {
              e.preventDefault();
              void handleFileUpload(pastedFiles);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void handleSubmit();
            } else if (e.key === "ArrowUp" && !composerDraft.trim() && messages.length > 0) {
              const lastUser = [...messages].reverse().find((m) => m.role === "user");
              if (lastUser) {
                e.preventDefault();
                setComposerDraft(lastUser.content);
              }
            }
          }}
          placeholder={listening ? t(lang, "voiceListening") : placeholder}
          className="w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[14.5px] text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-none bidi-auto"
        />

        {/* Inline Video Controls when in Video mode (Radix Dropdowns & Popovers) */}
        {composerMode === "video" && (
          <div className="px-3.5 pb-2 space-y-2">
            <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
              {/* Aspect Ratio Pills */}
              {(["16:9", "9:16", "1:1"] as VideoAspect[]).map((asp) => (
                <button
                  key={asp}
                  type="button"
                  onClick={() => setVideoOptions({ aspect: asp })}
                  className={`h-6 px-2 rounded-md border transition-colors cursor-pointer tabular-nums ${
                    videoAspect === asp
                      ? "bg-[var(--primary)] text-[var(--primary-fg)] border-transparent font-medium"
                      : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text)]"
                  }`}
                >
                  {asp}
                </button>
              ))}

              {/* Radix DropdownMenu: Camera Movement */}
              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <button
                    type="button"
                    className="h-6 inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-2 text-[11.5px] text-[var(--text)] hover:border-[var(--border-strong)] transition-colors cursor-pointer"
                  >
                    <VideoCameraIcon size={12} className="text-[var(--text-muted)]" />
                    <span>{cameraLabel(videoCamera)}</span>
                    <CaretDown size={10} className="text-[var(--text-muted)]" />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Portal>
                  <DropdownMenu.Content
                    side="top"
                    align="start"
                    sideOffset={6}
                    className="z-50 min-w-[148px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-1 shadow-xl text-[12px]"
                  >
                    {(["static", "zoom_in", "pan_left", "orbit"] as VideoCamera[]).map((cam) => (
                      <DropdownMenu.Item
                        key={cam}
                        onSelect={() => setVideoOptions({ camera: cam })}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded-lg outline-none hover:bg-[var(--surface-subtle)] text-[var(--text)] cursor-pointer"
                      >
                        <span>{cameraLabel(cam)}</span>
                        {videoCamera === cam && <Check size={12} weight="bold" />}
                      </DropdownMenu.Item>
                    ))}
                  </DropdownMenu.Content>
                </DropdownMenu.Portal>
              </DropdownMenu.Root>

              {/* Radix Popover: Duration Presets (4s · 8s · 15s · 30s · 59s · 1:15) + Custom Slider (2s–75s) */}
              <Popover.Root open={durationOpen} onOpenChange={setDurationOpen}>
                <Popover.Trigger asChild>
                  <button
                    type="button"
                    className="h-6 inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-2 text-[11.5px] text-[var(--text)] hover:border-[var(--border-strong)] transition-colors cursor-pointer tabular-nums"
                  >
                    <Clock size={12} className="text-[var(--text-muted)]" />
                    <span className="font-medium">{fmtDurationBadge(videoDuration)}</span>
                    {segmentCount > 1 && (
                      <span className="text-[10.5px] text-[var(--text-muted)]">
                        · {segmentCount} {t(lang, "chainedSegments")}
                      </span>
                    )}
                    <CaretDown size={10} className="text-[var(--text-muted)]" />
                  </button>
                </Popover.Trigger>
                <Popover.Portal>
                  <Popover.Content
                    side="top"
                    align="start"
                    sideOffset={8}
                    className="z-50 w-[310px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-3 shadow-xl space-y-3 text-[12px]"
                  >
                    <div className="flex items-center justify-between gap-2 whitespace-nowrap">
                      <span className="font-medium text-[var(--text)] whitespace-nowrap">{t(lang, "duration")}</span>
                      <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums whitespace-nowrap">
                        {videoDuration === 75 ? "1:15 (75s)" : `${videoDuration}s`} ·{" "}
                        {segmentCount > 1
                          ? `${segmentCount} ${t(lang, "chainedSegments")}`
                          : t(lang, "singleSegment")}
                      </span>
                    </div>

                    <div className="grid grid-cols-6 gap-1">
                      {DURATION_PRESETS.map((p) => {
                        const active = videoDuration === p.sec;
                        return (
                          <button
                            key={p.sec}
                            type="button"
                            onClick={() => handleDurationChange(p.sec)}
                            className={`h-7 rounded-lg text-[11.5px] font-medium tabular-nums transition-colors cursor-pointer ${
                              active
                                ? "bg-[#BBF246] text-[#060709] font-semibold"
                                : "bg-[var(--surface-subtle)] text-[var(--text)] hover:bg-[var(--secondary)]"
                            }`}
                          >
                            {p.label}
                          </button>
                        );
                      })}
                    </div>

                    <div className="space-y-1.5 pt-1">
                      <div className="flex justify-between text-[11px] text-[var(--text-muted)] tabular-nums">
                        <span>2s</span>
                        <span>{t(lang, "customSlider")}</span>
                        <span>1:15 (75s)</span>
                      </div>
                      <Slider.Root
                        min={2}
                        max={75}
                        step={1}
                        value={[videoDuration]}
                        onValueChange={(vals) => {
                          if (vals[0] != null) handleDurationChange(vals[0]);
                        }}
                        className="relative flex items-center select-none touch-none w-full h-4 cursor-pointer"
                      >
                        <Slider.Track className="bg-[var(--secondary)] relative grow rounded-full h-1.5 overflow-hidden">
                          <Slider.Range className="absolute bg-[#BBF246] rounded-full h-full" />
                        </Slider.Track>
                        <Slider.Thumb
                          aria-label={t(lang, "duration")}
                          className="block w-3.5 h-3.5 rounded-full bg-[var(--primary)] border-2 border-[var(--bg)] shadow focus:outline-none"
                        />
                      </Slider.Root>
                    </div>
                  </Popover.Content>
                </Popover.Portal>
              </Popover.Root>

              {/* Seed Lock */}
              <button
                type="button"
                onClick={() => setVideoOptions({ seedLock: !videoSeedLock })}
                className={`h-6 inline-flex items-center gap-1 px-2 rounded-md border transition-colors cursor-pointer tabular-nums ${
                  videoSeedLock
                    ? "bg-[var(--secondary)] text-[var(--text)] border-[var(--border-strong)]"
                    : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {videoSeedLock ? <LockSimple size={12} /> : <LockSimpleOpen size={12} />}
                <span>
                  {t(lang, "seedLock")}
                  {videoSeedLock ? ` · ${videoSeed}` : ""}
                </span>
              </button>

              {/* Narrator Voice Selector (Single-Voice Broadcast Neural TTS) */}
              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <button
                    type="button"
                    className="h-6 inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-2 text-[11.5px] text-[var(--text)] hover:border-[var(--border-strong)] transition-colors cursor-pointer"
                  >
                    <Microphone size={12} className="text-[var(--text-muted)]" />
                    <span>
                      {(() => {
                        const v = NARRATOR_VOICES.find((nv) => nv.id === videoVoiceId) ?? NARRATOR_VOICES[0];
                        return lang === "ar" ? v.labelAr : v.labelEn;
                      })()}
                    </span>
                    <CaretDown size={10} className="text-[var(--text-muted)]" />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Portal>
                  <DropdownMenu.Content
                    side="top"
                    align="start"
                    sideOffset={6}
                    className="z-50 min-w-[170px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-1 shadow-xl text-[12px]"
                  >
                    {NARRATOR_VOICES.map((nv) => (
                      <DropdownMenu.Item
                        key={nv.id}
                        onSelect={() => setVideoOptions({ voiceId: nv.id })}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded-lg outline-none hover:bg-[var(--surface-subtle)] text-[var(--text)] cursor-pointer"
                      >
                        <span>{lang === "ar" ? nv.labelAr : nv.labelEn}</span>
                        {videoVoiceId === nv.id && <Check size={12} weight="bold" />}
                      </DropdownMenu.Item>
                    ))}
                  </DropdownMenu.Content>
                </DropdownMenu.Portal>
              </DropdownMenu.Root>

              {/* Scene Beats Toggle Pill (visible whenever duration >= 15s) */}
              {videoDuration >= 15 && (
                <button
                  type="button"
                  onClick={() => setBeatsOpen(!beatsOpen)}
                  className={`h-6 inline-flex items-center gap-1 px-2 rounded-md border transition-colors cursor-pointer tabular-nums ${
                    beatsOpen || videoSceneBeats.length > 0
                      ? "bg-[#15171E] text-[#BBF246] border-[#BBF246]/40"
                      : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text)]"
                  }`}
                >
                  <FilmSlate size={12} />
                  <span>
                    {t(lang, "sceneBeats")}
                    {videoSceneBeats.length > 0 ? ` (${videoSceneBeats.length})` : ""}
                  </span>
                  <CaretDown size={10} className={beatsOpen ? "rotate-180 transition-transform" : "transition-transform"} />
                </button>
              )}
            </div>

            {/* Collapsible Scene Beats Director (for durations >= 15s) */}
            {videoDuration >= 15 && (
              <Collapsible.Root open={beatsOpen} onOpenChange={setBeatsOpen}>
                <Collapsible.Content className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-2.5 space-y-2 text-[12px]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 font-medium text-[var(--text)]">
                      <FilmSlate size={14} />
                      <span>{t(lang, "sceneBeats")}</span>
                      <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
                        0:00–{fmtClock(videoDuration)}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setVideoOptions({ sceneBeats: buildAutoBeats(videoDuration) })}
                        className="h-6 px-2 rounded-md bg-[var(--secondary)] text-[var(--text)] text-[11px] font-medium inline-flex items-center gap-1 hover:opacity-90 cursor-pointer"
                      >
                        <Sparkle size={11} />
                        <span>{t(lang, "autoSplitBeats")}</span>
                      </button>
                      <button
                        type="button"
                        onClick={handleAddBeat}
                        className="h-6 px-2 rounded-md border border-[var(--border-strong)] text-[11px] inline-flex items-center gap-1 hover:bg-[var(--surface-subtle)] cursor-pointer"
                      >
                        <Plus size={11} />
                        <span>{t(lang, "addBeat")}</span>
                      </button>
                      {videoSceneBeats.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setVideoOptions({ sceneBeats: [] })}
                          className="h-6 px-2 rounded-md text-[11px] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                        >
                          {t(lang, "clearBeats")}
                        </button>
                      )}
                    </div>
                  </div>

                  {videoSceneBeats.length === 0 ? (
                    <div className="text-[11.5px] text-[var(--text-muted)] py-1">
                      0:00–0:15 Zoom In → 0:15–{fmtClock(Math.min(40, videoDuration))} Orbit →{" "}
                      {videoDuration > 40 ? `0:40–${fmtClock(videoDuration)} Pan Left` : ""}
                    </div>
                  ) : (
                    <div className="space-y-1.5 max-h-44 overflow-y-auto">
                      {videoSceneBeats.map((beat) => (
                        <div
                          key={beat.id}
                          className="flex flex-wrap sm:flex-nowrap items-center gap-1.5 rounded-lg bg-[var(--bg)] border border-[var(--border-hairline)] px-2 py-1.5"
                        >
                          <div className="inline-flex items-center gap-1 font-mono text-[11px] tabular-nums shrink-0">
                            <input
                              type="number"
                              min={0}
                              max={Math.max(0, beat.end_sec - 1)}
                              value={beat.start_sec}
                              onChange={(e) =>
                                updateBeat(beat.id, {
                                  start_sec: Math.max(0, Math.min(Number(e.target.value) || 0, beat.end_sec - 1)),
                                })
                              }
                              className="w-11 h-6 rounded border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-1 text-center focus:outline-none"
                            />
                            <span className="text-[var(--text-muted)]">–</span>
                            <input
                              type="number"
                              min={beat.start_sec + 1}
                              max={videoDuration}
                              value={beat.end_sec}
                              onChange={(e) =>
                                updateBeat(beat.id, {
                                  end_sec: Math.max(beat.start_sec + 1, Math.min(Number(e.target.value) || videoDuration, videoDuration)),
                                })
                              }
                              className="w-11 h-6 rounded border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-1 text-center focus:outline-none"
                            />
                            <span className="text-[10.5px] text-[var(--text-muted)]">
                              ({fmtClock(beat.start_sec)}–{fmtClock(beat.end_sec)})
                            </span>
                          </div>

                          <input
                            type="text"
                            value={beat.prompt}
                            onChange={(e) => updateBeat(beat.id, { prompt: e.target.value })}
                            placeholder={t(lang, "beatNotePlaceholder")}
                            className="flex-1 min-w-[130px] h-6 bg-transparent px-1.5 text-[12px] focus:outline-none bidi-auto"
                          />

                          <DropdownMenu.Root>
                            <DropdownMenu.Trigger asChild>
                              <button
                                type="button"
                                className="h-6 px-2 rounded border border-[var(--border-hairline)] bg-[var(--surface-subtle)] text-[11px] inline-flex items-center gap-1 shrink-0 cursor-pointer"
                              >
                                <span>{cameraLabel(beat.camera)}</span>
                                <CaretDown size={9} />
                              </button>
                            </DropdownMenu.Trigger>
                            <DropdownMenu.Portal>
                              <DropdownMenu.Content
                                side="top"
                                align="end"
                                sideOffset={4}
                                className="z-50 min-w-[136px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-1 shadow-xl text-[11.5px]"
                              >
                                {(["static", "zoom_in", "pan_left", "orbit"] as VideoCamera[]).map((cam) => (
                                  <DropdownMenu.Item
                                    key={cam}
                                    onSelect={() => updateBeat(beat.id, { camera: cam })}
                                    className="flex items-center justify-between px-2 py-1 rounded-md outline-none hover:bg-[var(--surface-subtle)] cursor-pointer"
                                  >
                                    <span>{cameraLabel(cam)}</span>
                                    {beat.camera === cam && <Check size={11} weight="bold" />}
                                  </DropdownMenu.Item>
                                ))}
                              </DropdownMenu.Content>
                            </DropdownMenu.Portal>
                          </DropdownMenu.Root>

                          <button
                            type="button"
                            onClick={() => removeBeat(beat.id)}
                            className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer shrink-0"
                          >
                            <Trash size={12} />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </Collapsible.Content>
              </Collapsible.Root>
            )}
          </div>
        )}

        {/* Composer Footer */}
        <div className="px-2.5 pb-2.5 pt-1 flex items-center justify-between gap-2">
          {/* Start: Mode Switcher + Tools Popover */}
          <div className="flex items-center gap-1">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".txt,.md,.csv,.json,.yaml,.yml,.toml,.py,.cpp,.c,.h,.hpp,.ts,.tsx,.js,.jsx,.swift,.rs,.go,.sql,.sh,.docx,.pdf,.png,.jpg,.jpeg,.webp"
              className="hidden"
              onChange={(e) => void handleFileUpload(e.target.files)}
            />

            <Popover.Root open={toolsOpen} onOpenChange={setToolsOpen}>
              <Popover.Trigger asChild>
                <button
                  type="button"
                  title="Tools"
                  className="h-8 w-8 flex items-center justify-center rounded-full text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                >
                  <Plus size={16} />
                </button>
              </Popover.Trigger>
              <Popover.Portal>
                <Popover.Content
                  side="top"
                  align="start"
                  sideOffset={8}
                  className="z-50 w-56 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-1.5 shadow-xl text-[13px]"
                >
                  {!hiddenTools.has("attach") && (
                    <button
                      type="button"
                      onClick={triggerAttachPicker}
                      className="w-full flex items-center gap-2.5 px-2.5 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
                    >
                      <Paperclip size={15} />
                      <span>{t(lang, "attachFiles")}</span>
                    </button>
                  )}
                  {!hiddenTools.has("voice") && (
                    <button
                      type="button"
                      onClick={toggleVoice}
                      className="w-full flex items-center gap-2.5 px-2.5 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
                    >
                      <Microphone size={15} weight={listening ? "fill" : "regular"} />
                      <span>{listening ? t(lang, "voiceListening") : t(lang, "voiceDictation")}</span>
                    </button>
                  )}
                  {!hiddenTools.has("cited_mode") && (
                    <button
                      type="button"
                      onClick={() => {
                        setCitedMode(!citedMode);
                        setToolsOpen(false);
                      }}
                      className="w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
                    >
                      <span className="flex items-center gap-2.5">
                        <BookOpenText size={15} />
                        <span>{t(lang, "citedMode")}</span>
                      </span>
                      <span className="text-[11px] text-[var(--text-muted)]">{citedMode ? "On" : "Off"}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setWebSearchMode(!webSearchMode);
                      setToolsOpen(false);
                    }}
                    className="w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
                  >
                    <span className="flex items-center gap-2.5">
                      <Globe size={15} />
                      <span>{lang === "ar" ? "بحث الويب المباشر" : "Web Search"}</span>
                    </span>
                    <span className="text-[11px] text-[var(--text-muted)]">{webSearchMode ? "On" : "Off"}</span>
                  </button>
                  {!hiddenTools.has("project_context") && projects.length > 0 && (
                    <div className="mt-1 pt-1 border-t border-[var(--border-hairline)]">
                      <div className="px-2.5 py-1 text-[11px] font-medium text-[var(--text-muted)]">
                        {t(lang, "projectContext")}
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setActiveProjectId(null);
                          setToolsOpen(false);
                        }}
                        className={`w-full flex items-center px-2.5 py-1 rounded-lg text-[12.5px] hover:bg-[var(--surface-subtle)] text-start cursor-pointer ${
                          !activeProjectId ? "font-medium" : "text-[var(--text-muted)]"
                        }`}
                      >
                        {t(lang, "noProject")}
                      </button>
                      {projects.map((p) => (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => {
                            setActiveProjectId(p.id);
                            setToolsOpen(false);
                          }}
                          className={`w-full flex items-center justify-between px-2.5 py-1 rounded-lg text-[12.5px] hover:bg-[var(--surface-subtle)] text-start cursor-pointer ${
                            activeProjectId === p.id ? "font-medium bg-[var(--surface-subtle)]" : ""
                          }`}
                        >
                          <span className="truncate">{p.name}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </Popover.Content>
              </Popover.Portal>
            </Popover.Root>

            {/* Compact Mode Switcher */}
            <div className="inline-flex items-center rounded-full bg-[var(--surface-subtle)] p-0.5">
              {(
                [
                  { id: "chat", label: t(lang, "modeChat"), icon: ChatCircle },
                  { id: "video", label: t(lang, "modeVideo"), icon: FilmStrip },
                  { id: "image", label: t(lang, "modeImage"), icon: ImageIcon },
                ] as { id: ComposerMode; label: string; icon: typeof ChatCircle }[]
              ).map((m) => {
                const Icon = m.icon;
                const active = composerMode === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setComposerMode(m.id)}
                    className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] font-medium transition-colors cursor-pointer ${
                      active
                        ? "bg-[var(--bg)] text-[var(--text)] shadow-xs"
                        : "text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    <Icon size={13} />
                    <span>{m.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* End: Model Picker Pill + Effort Pill + Circular Submit/Stop */}
          <div className="flex items-center gap-1.5">
            {composerMode === "video" && (
              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                  >
                    <span className="truncate max-w-[150px]">{activeVideoModel.label}</span>
                    <CaretDown size={11} className="shrink-0" />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Portal>
                  <DropdownMenu.Content
                    side="top"
                    align="end"
                    sideOffset={8}
                    className="z-50 w-60 rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-1.5 shadow-xl text-[12.5px]"
                  >
                    {catalogVideoModels.map((vm) => (
                      <DropdownMenu.Item
                        key={vm.id}
                        onSelect={() => setVideoOptions({ modelId: vm.id })}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded-lg outline-none hover:bg-[var(--surface-subtle)] cursor-pointer"
                      >
                        <div>
                          <div className="font-medium text-[var(--text)]">{vm.label}</div>
                          <div className="text-[11px] text-[var(--text-muted)] tabular-nums">
                            {vm.installed ? t(lang, "installed") : t(lang, "notInstalled")} · ~{vm.ram}
                          </div>
                        </div>
                        {videoModelId === vm.id && <Check size={13} weight="bold" />}
                      </DropdownMenu.Item>
                    ))}
                    <div className="mt-1 pt-1 border-t border-[var(--border-hairline)]">
                      <DropdownMenu.Item
                        onSelect={() => openSettings("models")}
                        className="px-2.5 py-1.5 rounded-lg text-[11.5px] text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] outline-none cursor-pointer"
                      >
                        {t(lang, "openModelManager")} →
                      </DropdownMenu.Item>
                    </div>
                  </DropdownMenu.Content>
                </DropdownMenu.Portal>
              </DropdownMenu.Root>
            )}

            {composerMode === "image" && (
              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                  >
                    <span className="truncate max-w-[165px]">{activeImageModel.label}</span>
                    <CaretDown size={11} className="shrink-0" />
                  </button>
                </DropdownMenu.Trigger>
                <DropdownMenu.Portal>
                  <DropdownMenu.Content
                    side="top"
                    align="end"
                    sideOffset={8}
                    className="z-50 w-60 rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-1.5 shadow-xl text-[12.5px]"
                  >
                    {catalogImageModels.map((im) => (
                      <DropdownMenu.Item
                        key={im.id}
                        onSelect={() => setImageModelId(im.id)}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded-lg outline-none hover:bg-[var(--surface-subtle)] cursor-pointer"
                      >
                        <div>
                          <div className="font-medium text-[var(--text)]">{im.label}</div>
                          <div className="text-[11px] text-[var(--text-muted)] tabular-nums">
                            {im.installed ? t(lang, "installed") : t(lang, "notInstalled")} · ~{im.ram}
                          </div>
                        </div>
                        {imageModelId === im.id && <Check size={13} weight="bold" />}
                      </DropdownMenu.Item>
                    ))}
                  </DropdownMenu.Content>
                </DropdownMenu.Portal>
              </DropdownMenu.Root>
            )}

            {composerMode === "chat" && (
              <>
                <Popover.Root open={modelOpen} onOpenChange={setModelOpen}>
                  <Popover.Trigger asChild>
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer max-w-[195px]"
                    >
                      <span className="truncate">{activeModel ? activeModel.name : t(lang, "noLocalModel")}</span>
                      <CaretDown size={11} className="shrink-0" />
                    </button>
                  </Popover.Trigger>
                  <Popover.Portal>
                    <Popover.Content
                      side="top"
                      align="end"
                      sideOffset={8}
                      className="z-50 w-80 max-h-[420px] overflow-y-auto rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-2 shadow-xl space-y-1.5"
                    >
                      {liveChatModels.length === 0 ? (
                        <div className="p-2 text-[12.5px] text-[var(--text-muted)] space-y-2">
                          <div>
                            <div className="font-medium text-[var(--text)] mb-0.5">{t(lang, "offlineTitle")}</div>
                            <div>{t(lang, "offlineHint")}</div>
                          </div>
                          <button
                            type="button"
                            disabled={startingModels}
                            onClick={() => void startOrRefreshLocalModels()}
                            className="w-full h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center justify-center gap-1.5 hover:opacity-90 disabled:opacity-50 cursor-pointer"
                          >
                            <ArrowsClockwise size={13} className={startingModels ? "animate-spin" : ""} />
                            <span>
                              {startingModels ? t(lang, "startingModels") : t(lang, "startRefreshModels")}
                            </span>
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setModelOpen(false);
                              openSettings("models");
                            }}
                            className="w-full h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12px] font-medium inline-flex items-center justify-center gap-1.5 hover:bg-[var(--surface-subtle)] cursor-pointer"
                          >
                            <Plus size={13} />
                            <span>{lang === "ar" ? "اكتشاف وتثبيت النماذج" : "Discover & Install Models"}</span>
                          </button>
                          {modelStatusNote && (
                            <div className="text-[11px] text-[var(--text-muted)]">{modelStatusNote}</div>
                          )}
                        </div>
                      ) : (
                        <>
                          {liveChatModels.map((m) => (
                            <button
                              key={m.id}
                              type="button"
                              onClick={() => {
                                setSelectedModelId(m.id);
                                setModelOpen(false);
                              }}
                              className={`w-full flex flex-col items-start px-2.5 py-1.5 rounded-lg text-start hover:bg-[var(--surface-subtle)] cursor-pointer ${
                                activeModel?.id === m.id ? "bg-[var(--surface-subtle)]" : ""
                              }`}
                            >
                              <div className="w-full flex items-center justify-between gap-2">
                                <span className="text-[13px] font-medium text-[var(--text)] truncate">{m.name}</span>
                                {m.arabic_badge && (
                                  <span className="shrink-0 rounded-full bg-[var(--secondary)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text)]">
                                    {m.arabic_badge}
                                  </span>
                                )}
                              </div>
                              <span className="text-[11px] text-[var(--text-muted)] tabular-nums">
                                {m.provider}
                                {m.ram_gb > 0 ? ` · ${m.ram_gb} GB` : ""}
                              </span>
                            </button>
                          ))}
                          <div className="pt-1 border-t border-[var(--border-hairline)] space-y-1">
                            <button
                              type="button"
                              onClick={() => {
                                setModelOpen(false);
                                openSettings("models");
                              }}
                              className="w-full flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[var(--secondary)] text-[11.5px] font-medium text-[var(--text)] hover:opacity-90 cursor-pointer"
                            >
                              <Plus size={12} weight="bold" />
                              <span>{lang === "ar" ? "اكتشاف وتثبيت النماذج (2026 Hub)" : "Discover & Install Models"}</span>
                            </button>
                            <button
                              type="button"
                              disabled={startingModels}
                              onClick={() => void startOrRefreshLocalModels()}
                              className="w-full flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11.5px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
                            >
                              <ArrowsClockwise size={12} className={startingModels ? "animate-spin" : ""} />
                              <span>
                                {startingModels ? t(lang, "startingModels") : t(lang, "startRefreshModels")}
                              </span>
                            </button>
                          </div>
                        </>
                      )}
                    </Popover.Content>
                  </Popover.Portal>
                </Popover.Root>

                <Popover.Root open={effortOpen} onOpenChange={setEffortOpen}>
                  <Popover.Trigger asChild>
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                    >
                      <span>{effortLabel(effort)}</span>
                      <CaretDown size={11} />
                    </button>
                  </Popover.Trigger>
                  <Popover.Portal>
                    <Popover.Content
                      side="top"
                      align="end"
                      sideOffset={8}
                      className="z-50 w-36 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-1 shadow-xl"
                    >
                      {(["low", "medium", "high", "xhigh", "max"] as EffortLevel[]).map((lvl) => (
                        <button
                          key={lvl}
                          type="button"
                          onClick={() => {
                            setEffort(lvl);
                            setEffortOpen(false);
                          }}
                          className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-[12.5px] hover:bg-[var(--surface-subtle)] cursor-pointer ${
                            effort === lvl ? "font-semibold text-[var(--text)] bg-[var(--surface-subtle)]" : "text-[var(--text-muted)]"
                          }`}
                        >
                          <span>{effortLabel(lvl)}</span>
                        </button>
                      ))}
                    </Popover.Content>
                  </Popover.Portal>
                </Popover.Root>
              </>
            )}

            <button
              type="button"
              onClick={() => void handleSubmit()}
              disabled={!isStreaming && !hasDraft}
              aria-label={isStreaming ? t(lang, "scStop") : "Send"}
              className={`h-8 w-8 flex items-center justify-center rounded-full transition-all cursor-pointer ${
                isStreaming
                  ? "bg-[var(--primary)] text-[var(--primary-fg)]"
                  : isVideoReady
                  ? "bg-[#BBF246] text-[#060709] shadow-[0_0_14px_rgba(187,242,70,0.45)] hover:brightness-105"
                  : hasDraft
                  ? "bg-[var(--primary)] text-[var(--primary-fg)] hover:opacity-90"
                  : "bg-[var(--secondary)] text-[var(--text-muted)] cursor-not-allowed"
              }`}
            >
              {isStreaming ? (
                <Stop size={14} weight="fill" />
              ) : (
                <ArrowUp size={15} weight="bold" color={isVideoReady ? "#060709" : undefined} />
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
