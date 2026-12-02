import { useEffect, useMemo, useRef, useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import {
  ArrowUp,
  BookOpenText,
  CaretDown,
  ChatCircle,
  FilmStrip,
  FolderSimple,
  Image as ImageIcon,
  LockSimple,
  LockSimpleOpen,
  Microphone,
  Paperclip,
  Plus,
  Quotes,
  Stop,
  X,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson } from "../lib/api";
import { detectDominantDirection } from "../lib/bidi";
import { useStore } from "../store";
import type { ComposerMode, EffortLevel, VideoAspect, VideoCamera } from "../types";

interface Props {
  centered?: boolean;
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
    activeProjectId,
    setActiveProjectId,
    projects,
    modelsInfo,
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
    videoAspect,
    videoCamera,
    videoDuration,
    videoSeedLock,
    videoSeed,
    setVideoOptions,
  } = useStore();

  const [attachments, setAttachments] = useState<{ name: string; url: string; contentType?: string }[]>([]);
  const [listening, setListening] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const [effortOpen, setEffortOpen] = useState(false);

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

  // Slash command autocomplete when typing "/"
  const slashMatches = useMemo(() => {
    const trimmed = composerDraft.trimStart();
    if (!trimmed.startsWith("/") || trimmed.includes(" ")) return [];
    const q = trimmed.toLowerCase();
    const builtIn = [{ name: "/dev", description: t(lang, "customize"), template: "" }];
    return [...builtIn, ...customCommands].filter((c) => c.name.startsWith(q));
  }, [composerDraft, customCommands, lang]);

  // Auto-resize textarea cleanly
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [composerDraft]);

  const inputDir = composerDraft ? detectDominantDirection(composerDraft) : lang === "ar" ? "rtl" : "ltr";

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
        const res = await apiJson<{ original_name: string; url: string; content_type?: string }>("/api/uploads", {
          method: "POST",
          body: fd,
        });
        setAttachments((prev) => [...prev, { name: res.original_name, url: res.url, contentType: res.content_type }]);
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
      : t(lang, "effortMax");

  const activeProject = projects.find((p) => p.id === activeProjectId);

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

      {/* Main Claude-style floating composer */}
      <div className="rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-[0_2px_16px_rgba(0,0,0,0.04)] transition-shadow focus-within:shadow-[0_4px_24px_rgba(0,0,0,0.07)]">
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

        {/* Active context chips (Project / Cited / Attachments) */}
        {(activeProject || citedMode || attachments.length > 0) && (
          <div className="px-3.5 pt-2.5 flex flex-wrap items-center gap-1.5">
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

        {/* Inline Video Controls when in Video mode */}
        {composerMode === "video" && (
          <div className="px-3.5 pb-2 flex flex-wrap items-center gap-1.5 text-[11.5px]">
            {(["16:9", "9:16", "1:1"] as VideoAspect[]).map((asp) => (
              <button
                key={asp}
                type="button"
                onClick={() => setVideoOptions({ aspect: asp })}
                className={`px-2 py-0.5 rounded-md border transition-colors cursor-pointer tabular-nums ${
                  videoAspect === asp
                    ? "bg-[var(--primary)] text-[var(--primary-fg)] border-transparent"
                    : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {asp}
              </button>
            ))}

            <select
              value={videoCamera}
              onChange={(e) => setVideoOptions({ camera: e.target.value as VideoCamera })}
              className="h-6 rounded-md border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-2 text-[11.5px] text-[var(--text)] focus:outline-none cursor-pointer"
            >
              <option value="static">{t(lang, "camStatic")}</option>
              <option value="zoom_in">{t(lang, "camZoomIn")}</option>
              <option value="pan_left">{t(lang, "camPanLeft")}</option>
              <option value="orbit">{t(lang, "camOrbit")}</option>
            </select>

            <button
              type="button"
              onClick={() => setVideoOptions({ seedLock: !videoSeedLock })}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border transition-colors cursor-pointer tabular-nums ${
                videoSeedLock
                  ? "bg-[var(--secondary)] text-[var(--text)] border-[var(--border-strong)]"
                  : "border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
            >
              {videoSeedLock ? <LockSimple size={12} /> : <LockSimpleOpen size={12} />}
              <span>{t(lang, "seedLock")}{videoSeedLock ? ` · ${videoSeed}` : ""}</span>
            </button>

            <select
              value={videoDuration}
              onChange={(e) => setVideoOptions({ duration: Number(e.target.value) })}
              className="h-6 rounded-md border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-2 text-[11.5px] text-[var(--text)] focus:outline-none cursor-pointer tabular-nums"
            >
              <option value={2}>2s</option>
              <option value={4}>4s</option>
              <option value={6}>6s</option>
              <option value={8}>8s</option>
            </select>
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
                      onClick={() => fileInputRef.current?.click()}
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
            {composerMode === "chat" && (
              <>
                <Popover.Root open={modelOpen} onOpenChange={setModelOpen}>
                  <Popover.Trigger asChild>
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer max-w-[190px]"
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
                      className="z-50 w-64 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg)] p-1.5 shadow-xl"
                    >
                      {liveChatModels.length === 0 ? (
                        <div className="p-2.5 text-[12.5px] text-[var(--text-muted)]">
                          <div className="font-medium text-[var(--text)] mb-1">{t(lang, "offlineTitle")}</div>
                          <div>{t(lang, "offlineHint")}</div>
                        </div>
                      ) : (
                        liveChatModels.map((m) => (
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
                            <span className="text-[13px] font-medium text-[var(--text)]">{m.name}</span>
                            <span className="text-[11px] text-[var(--text-muted)]">
                              {m.provider} · {m.ram_gb} GB
                            </span>
                          </button>
                        ))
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
                      {(["low", "medium", "high", "max"] as EffortLevel[]).map((lvl) => (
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
              disabled={!isStreaming && !composerDraft.trim()}
              aria-label={isStreaming ? t(lang, "scStop") : "Send"}
              className={`h-8 w-8 flex items-center justify-center rounded-full transition-all cursor-pointer ${
                isStreaming
                  ? "bg-[var(--primary)] text-[var(--primary-fg)]"
                  : composerDraft.trim()
                  ? "bg-[var(--primary)] text-[var(--primary-fg)] hover:opacity-90"
                  : "bg-[var(--secondary)] text-[var(--text-muted)] cursor-not-allowed"
              }`}
            >
              {isStreaming ? <Stop size={14} weight="fill" /> : <ArrowUp size={15} weight="bold" />}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
