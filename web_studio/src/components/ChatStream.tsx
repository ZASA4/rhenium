import { useEffect, useMemo, useRef, useState } from "react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { Streamdown } from "streamdown";
import {
  Archive,
  ArrowsClockwise,
  ArrowsLeftRight,
  Brain,
  CaretDown,
  CaretLeft,
  CaretRight,
  Check,
  Code,
  Copy,
  DownloadSimple,
  Eye,
  FileText,
  FolderOpen,
  GitBranch,
  ListNumbers,
  LockSimple,
  Pause,
  PencilSimple,
  Quotes,
  ShieldCheck,
  SpeakerHigh,
  Stop,
  TextAlignLeft,
  Trash,
  WarningCircle,
  Waveform,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, mediaUrl } from "../lib/api";
import { detectDominantDirection, segmentBidiRuns } from "../lib/bidi";
import { claimPlayback, registerMedia } from "../lib/mediaSessionController";
import { saveMediaToFolder } from "../lib/nativeSave";
import { downloadAuthenticatedZipBundle } from "./ContextPanel";
import { useStore } from "../store";
import type { ArtifactItem, ChatMessage, MediaItem } from "../types";

function ManagedChatVideo({ item }: { item: MediaItem }) {
  const ref = useRef<HTMLVideoElement>(null);
  const ownerId = `chat-video:${item.id}:${item.content_sha256 ?? ""}`;
  useEffect(() => registerMedia(ownerId, ref.current), [ownerId]);
  return (
    <video
      key={`${item.id}-${item.content_sha256 ?? item.created_at}`}
      ref={ref}
      controls
      playsInline
      preload="metadata"
      onPlay={() => claimPlayback(ownerId, { hardDetachOthers: false })}
      src={mediaUrl(item.url)}
      className="w-full h-full object-contain"
    />
  );
}

function ManagedChatAudio({ item }: { item: MediaItem }) {
  const ref = useRef<HTMLAudioElement>(null);
  const ownerId = `chat-audio:${item.id}:${item.content_sha256 ?? ""}`;
  useEffect(() => registerMedia(ownerId, ref.current), [ownerId]);
  return (
    <audio
      key={`${item.id}-${item.content_sha256 ?? item.created_at}`}
      ref={ref}
      controls
      onPlay={() => claimPlayback(ownerId, { hardDetachOthers: false })}
      src={mediaUrl(item.url)}
      className="w-full"
    />
  );
}

function formatMediaBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

const CODE_BLOCK_RE = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;

const EXT_MAP: Record<string, string> = {
  python: "py",
  py: "py",
  typescript: "ts",
  ts: "ts",
  tsx: "tsx",
  javascript: "js",
  js: "js",
  jsx: "jsx",
  cpp: "cpp",
  "c++": "cpp",
  c: "c",
  swift: "swift",
  rust: "rs",
  go: "go",
  html: "html",
  css: "css",
  svg: "svg",
  mermaid: "mmd",
  json: "json",
  sql: "sql",
  bash: "sh",
  sh: "sh",
};

function extractArtifacts(content: string, messageId: string): ArtifactItem[] {
  const out: ArtifactItem[] = [];
  let match: RegExpExecArray | null;
  let idx = 0;
  CODE_BLOCK_RE.lastIndex = 0;
  while ((match = CODE_BLOCK_RE.exec(content)) !== null) {
    const language = (match[1] || "text").toLowerCase();
    const code = match[2].trim();
    if (code.length >= 40 || ["html", "svg", "mermaid", "tsx", "jsx", "python", "typescript", "css"].includes(language)) {
      idx += 1;
      out.push({
        id: `${messageId}_art_${idx}`,
        title:
          language === "html"
            ? "HTML Live Preview"
            : language === "svg"
            ? "SVG Graphic"
            : language === "mermaid"
            ? "Mermaid Diagram"
            : `${language.toUpperCase()} Snippet #${idx}`,
        language,
        code,
      });
    }
  }
  return out;
}

type ContentSegment =
  | { kind: "markdown"; text: string }
  | { kind: "code"; language: string; code: string; index: number };

function splitMarkdownAndCodeBlocks(content: string): ContentSegment[] {
  const segments: ContentSegment[] = [];
  let lastIdx = 0;
  let blockIndex = 0;
  let match: RegExpExecArray | null;
  CODE_BLOCK_RE.lastIndex = 0;
  while ((match = CODE_BLOCK_RE.exec(content)) !== null) {
    if (match.index > lastIdx) {
      segments.push({ kind: "markdown", text: content.slice(lastIdx, match.index) });
    }
    blockIndex += 1;
    segments.push({
      kind: "code",
      language: (match[1] || "text").toLowerCase(),
      code: match[2].replace(/\n$/, ""),
      index: blockIndex,
    });
    lastIdx = match.index + match[0].length;
  }
  if (lastIdx < content.length) {
    segments.push({ kind: "markdown", text: content.slice(lastIdx) });
  }
  return segments;
}

function RichCodeBlock({
  messageId,
  language,
  code,
  index,
  onPreview,
}: {
  messageId: string;
  language: string;
  code: string;
  index: number;
  onPreview: (art: ArtifactItem) => void;
}) {
  const [copied, setCopied] = useState(false);
  const [showLines, setShowLines] = useState(true);
  const [wrapLines, setWrapLines] = useState(false);

  const lines = useMemo(() => code.split("\n"), [code]);
  const canPreview = ["html", "svg", "mermaid"].includes(language);

  const copyCode = async () => {
    await navigator.clipboard.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  const downloadCode = () => {
    const ext = EXT_MAP[language] || "txt";
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `rhenium_snippet_${index}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div dir="ltr" className="my-2.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] overflow-hidden text-left">
      <div className="h-8 px-3 bg-[var(--surface-subtle)] border-b border-[var(--border-hairline)] flex items-center justify-between gap-2 text-[11.5px] text-[var(--text-muted)]">
        <span className="font-mono font-semibold uppercase tracking-wide text-[var(--text)]">
          {language || "text"}
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setShowLines((v) => !v)}
            title="Toggle line numbers"
            className={`h-6 px-1.5 rounded inline-flex items-center gap-1 cursor-pointer ${
              showLines ? "bg-[var(--secondary)] text-[var(--text)]" : "hover:text-[var(--text)]"
            }`}
          >
            <ListNumbers size={13} />
          </button>
          <button
            type="button"
            onClick={() => setWrapLines((v) => !v)}
            title="Toggle line wrap"
            className={`h-6 px-1.5 rounded inline-flex items-center gap-1 cursor-pointer ${
              wrapLines ? "bg-[var(--secondary)] text-[var(--text)]" : "hover:text-[var(--text)]"
            }`}
          >
            <TextAlignLeft size={13} />
          </button>
          {canPreview && (
            <button
              type="button"
              onClick={() =>
                onPreview({
                  id: `${messageId}_art_${index}`,
                  title: `${language.toUpperCase()} Live Preview`,
                  language,
                  code,
                })
              }
              className="h-6 px-2 rounded bg-[var(--primary)] text-[var(--primary-fg)] inline-flex items-center gap-1 font-medium cursor-pointer"
            >
              <Eye size={12.5} />
              <span>Live Preview</span>
            </button>
          )}
          <button
            type="button"
            onClick={downloadCode}
            title="Download file"
            className="h-6 px-1.5 rounded hover:text-[var(--text)] inline-flex items-center gap-1 cursor-pointer"
          >
            <DownloadSimple size={13} />
          </button>
          <button
            type="button"
            onClick={() => void copyCode()}
            className="h-6 px-2 rounded hover:bg-[var(--secondary)] hover:text-[var(--text)] inline-flex items-center gap-1 cursor-pointer"
          >
            {copied ? <Check size={12.5} /> : <Copy size={12.5} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
      </div>

      <div className={`p-3 font-mono text-[12.5px] leading-relaxed overflow-x-auto ${wrapLines ? "whitespace-pre-wrap break-words" : "whitespace-pre"}`}>
        {showLines ? (
          <table className="w-full border-collapse">
            <tbody>
              {lines.map((ln, idx) => (
                <tr key={idx}>
                  <td className="select-none pe-3 text-right text-[11px] text-[var(--text-muted)] opacity-65 w-8 align-top tabular-nums">
                    {idx + 1}
                  </td>
                  <td className="text-[var(--text)] align-top">{ln || " "}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <code className="text-[var(--text)]">{code}</code>
        )}
      </div>
    </div>
  );
}

function BidiParagraph({ text }: { text: string }) {
  const dir = detectDominantDirection(text);
  const runs = useMemo(() => segmentBidiRuns(text, dir), [text, dir]);
  return (
    <p dir={dir} className="m-0 leading-relaxed whitespace-pre-wrap">
      {runs.map((r, i) =>
        r.isolate ? (
          <bdi key={i} dir={r.dir}>
            {r.text}
          </bdi>
        ) : (
          <span key={i}>{r.text}</span>
        )
      )}
    </p>
  );
}

export function ChatStream() {
  const {
    lang,
    messages,
    modelsInfo,
    incognitoMode,
    isStreaming,
    downloadMediaDirect,
    clearMessageSavedMedia,
    deleteMediaItem,
    refreshMedia,
    setActiveNav,
    setContextPanel,
    pauseAndSteer,
    selectMessageVariant,
    regenerateMessage,
    editAndResendUserMessage,
    openArtifact,
    setQuotedText,
  } = useStore();

  const bottomRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [expandedThinking, setExpandedThinking] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [editingUserId, setEditingUserId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [quotePopup, setQuotePopup] = useState<{ text: string; x: number; y: number } | null>(null);
  const [isolatingMediaId, setIsolatingMediaId] = useState<string | null>(null);
  const [isolateNote, setIsolateNote] = useState<Record<string, string>>({});

  const liveModels = useMemo(
    () => (modelsInfo?.chat_models ?? []).filter((m) => m.status === "live"),
    [modelsInfo]
  );

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, messages[messages.length - 1]?.content]);

  useEffect(() => {
    return () => {
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  // Select-to-Quote inside assistant replies
  useEffect(() => {
    const onMouseUp = () => {
      const sel = window.getSelection();
      const selected = sel?.toString().trim() ?? "";
      if (!selected || selected.length < 4 || !containerRef.current) {
        setQuotePopup(null);
        return;
      }
      const anchor = sel?.anchorNode;
      if (!anchor || !containerRef.current.contains(anchor)) {
        setQuotePopup(null);
        return;
      }
      const range = sel?.getRangeAt(0);
      if (!range) return;
      const rect = range.getBoundingClientRect();
      setQuotePopup({
        text: selected.slice(0, 400),
        x: Math.min(window.innerWidth - 160, Math.max(16, rect.left + rect.width / 2 - 64)),
        y: Math.max(56, rect.top - 38),
      });
    };
    document.addEventListener("mouseup", onMouseUp);
    return () => document.removeEventListener("mouseup", onMouseUp);
  }, []);

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text).catch(() => {});
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  };

  const handleReadAloud = (id: string, text: string, dir: "rtl" | "ltr") => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    if (speakingId === id) {
      window.speechSynthesis.cancel();
      setSpeakingId(null);
      return;
    }
    window.speechSynthesis.cancel();
    const cleanText = text.replace(/```[\s\S]*?```/g, " ").replace(/[#*_`>]/g, "").trim();
    if (!cleanText) return;
    const utter = new SpeechSynthesisUtterance(cleanText);
    utter.lang = dir === "rtl" ? "ar-SA" : "en-US";
    utter.onend = () => setSpeakingId((prev) => (prev === id ? null : prev));
    utter.onerror = () => setSpeakingId((prev) => (prev === id ? null : prev));
    setSpeakingId(id);
    window.speechSynthesis.speak(utter);
  };

  return (
    <div ref={containerRef} className="flex-1 overflow-y-auto px-4 sm:px-6 pt-6 pb-8">
      {/* Floating Select-to-Quote pill */}
      {quotePopup && (
        <button
          type="button"
          onMouseDown={(e) => {
            e.preventDefault();
            setQuotedText(quotePopup.text);
            setQuotePopup(null);
            window.getSelection()?.removeAllRanges();
          }}
          style={{ left: quotePopup.x, top: quotePopup.y }}
          className="fixed z-50 inline-flex items-center gap-1.5 rounded-full bg-[var(--primary)] text-[var(--primary-fg)] px-3 py-1.5 text-[12px] font-medium shadow-lg cursor-pointer"
        >
          <Quotes size={13} />
          <span>{t(lang, "askAboutThis")}</span>
        </button>
      )}

      <div
        className="mx-auto flex flex-col"
        style={{ maxWidth: "var(--reading-width)", gap: "var(--density-gap)" }}
      >
        {incognitoMode && (
          <div className="flex items-center justify-center gap-1.5 text-[12px] text-[var(--text-muted)] pb-1">
            <LockSimple size={13} />
            <span>{t(lang, "incognitoHint")}</span>
          </div>
        )}
        {messages.map((msg: ChatMessage) => {
          if (msg.role === "user") {
            const isEditing = editingUserId === msg.id;
            const userDir = detectDominantDirection(msg.content);
            return (
              <div key={msg.id} className="group flex flex-col items-end gap-1">
                {isEditing ? (
                  <div className="w-full max-w-[85%] rounded-2xl border border-[var(--border-strong)] bg-[var(--surface-elevated)] p-3 space-y-2">
                    <textarea
                      dir={detectDominantDirection(editDraft || msg.content)}
                      value={editDraft}
                      onChange={(e) => setEditDraft(e.target.value)}
                      rows={3}
                      className="w-full resize-none rounded-lg bg-[var(--bg)] border border-[var(--border-hairline)] p-2 text-[13.5px] text-[var(--text)] focus:outline-none"
                    />
                    <div className="flex items-center justify-end gap-1.5 text-[12px]">
                      <button
                        type="button"
                        onClick={() => setEditingUserId(null)}
                        className="h-7 px-2.5 rounded-lg border border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
                      >
                        {t(lang, "cancel")}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          const next = editDraft.trim();
                          setEditingUserId(null);
                          if (next) void editAndResendUserMessage(msg.id, next);
                        }}
                        className="h-7 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] font-medium cursor-pointer"
                      >
                        {lang === "ar" ? "تعديل وإعادة إرسال" : "Save & Resend"}
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="max-w-[82%] rounded-2xl bg-[var(--secondary)] px-4 py-2.5 text-[var(--text)]">
                      {msg.quotedText && (
                        <div className="mb-1.5 border-s-2 border-[var(--user-accent)] ps-2 text-[12px] text-[var(--text-muted)] line-clamp-2 bidi-auto">
                          {msg.quotedText}
                        </div>
                      )}
                      {msg.attachments && msg.attachments.length > 0 && (
                        <div className="mb-1.5 flex flex-wrap gap-1">
                          {msg.attachments.map((att, idx) => (
                            <span
                              key={idx}
                              className="inline-flex items-center gap-1 rounded-md bg-[var(--bg)] px-2 py-0.5 text-[11px] font-mono text-[var(--text-muted)]"
                            >
                              {att.name}
                            </span>
                          ))}
                        </div>
                      )}
                      <BidiParagraph text={msg.content} />
                    </div>
                    <div
                      dir={userDir}
                      className="opacity-0 group-hover:opacity-100 focus-within:opacity-100 transition-opacity flex items-center gap-2 px-1 text-[11px] text-[var(--text-muted)]"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setEditingUserId(msg.id);
                          setEditDraft(msg.content);
                        }}
                        className="inline-flex items-center gap-1 hover:text-[var(--text)] cursor-pointer"
                      >
                        <PencilSimple size={12} />
                        <span>{lang === "ar" ? "تعديل" : "Edit & Resend"}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleCopy(msg.id, msg.content)}
                        className="inline-flex items-center gap-1 hover:text-[var(--text)] cursor-pointer"
                      >
                        {copiedId === msg.id ? <Check size={12} /> : <Copy size={12} />}
                        <span>{copiedId === msg.id ? t(lang, "copied") : t(lang, "copy")}</span>
                      </button>
                    </div>
                  </>
                )}
              </div>
            );
          }

          const variants = msg.variants ?? [];
          const activeIdx = msg.activeVariant ?? 0;
          const variant = variants[activeIdx];
          const content = variant?.content ?? msg.content;
          const steps = variant?.thinkingSteps ?? [];
          const elapsedSec = variant?.thinkingElapsedMs
            ? (variant.thinkingElapsedMs / 1000).toFixed(1)
            : null;
          const hasThinking = msg.isThinking || steps.length > 0 || Boolean(variant?.thinkingRaw);
          const isThoughtOpen = Boolean(expandedThinking[msg.id]);
          const artifacts = !msg.isStreaming ? extractArtifacts(content, msg.id) : [];
          const dir = detectDominantDirection(content || steps.join(" "));
          const segments = !msg.isStreaming && content.includes("```") ? splitMarkdownAndCodeBlocks(content) : null;

          return (
            <div key={msg.id} className="flex flex-col gap-2">
              {/* Quiet Live Thinking Pill + Pause & Steer (BiDi-aligned to message reading direction) */}
              {hasThinking && (
                <div dir={dir} className="flex flex-wrap items-center justify-start gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      setExpandedThinking((prev) => ({ ...prev, [msg.id]: !prev[msg.id] }))
                    }
                    className="inline-flex items-center gap-1.5 h-7 px-2.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border-hairline)] text-[12px] text-[var(--text-muted)] hover:text-[var(--text)] transition-colors cursor-pointer tabular-nums"
                  >
                    <Brain size={13} className={msg.isThinking ? "animate-pulse" : ""} />
                    <span>
                      {msg.isThinking
                        ? t(lang, "thinking")
                        : elapsedSec
                        ? `${t(lang, "thoughtFor")} ${elapsedSec}s`
                        : t(lang, "thinking")}
                    </span>
                    <CaretDown
                      size={11}
                      className={`transition-transform ${isThoughtOpen ? "rotate-180" : ""}`}
                    />
                  </button>

                  {msg.isStreaming ? (
                    <button
                      type="button"
                      onClick={() => pauseAndSteer(msg.id)}
                      className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg)] text-[12px] font-medium text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                    >
                      <Pause size={12} weight="fill" />
                      <span>{t(lang, "pauseAndSteer")}</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setContextPanel({ kind: "thought", messageId: msg.id })}
                      className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                    >
                      <GitBranch size={12} />
                      <span>{t(lang, "thoughtMap")}</span>
                    </button>
                  )}
                </div>
              )}

              {/* Expanded inline thinking preview */}
              {isThoughtOpen && hasThinking && (
                <div
                  dir={dir}
                  className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3.5 py-2.5 text-[12.5px] text-[var(--text-muted)] space-y-1"
                >
                  {steps.length > 0 ? (
                    steps.map((s, i) => (
                      <div key={i} className="bidi-auto leading-relaxed">
                        {s}
                      </div>
                    ))
                  ) : (
                    <div className="bidi-auto whitespace-pre-wrap">{variant?.thinkingRaw || "…"}</div>
                  )}
                </div>
              )}

              {/* Honest offline runtime card */}
              {variant?.offlineInfo && (
                <div className="rounded-xl border border-[var(--border-strong)] bg-[var(--surface-elevated)] p-4 space-y-2">
                  <div className="flex items-center gap-2 text-[13.5px] font-medium text-[var(--text)]">
                    <WarningCircle size={16} />
                    <span>{t(lang, "offlineTitle")}</span>
                  </div>
                  <p className="text-[13px] text-[var(--text-muted)] m-0">{variant.offlineInfo.message}</p>
                  {variant.offlineInfo.commands && variant.offlineInfo.commands.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {variant.offlineInfo.commands.map((cmd) => (
                        <code
                          key={cmd}
                          className="rounded-md bg-[var(--secondary)] px-2 py-1 text-[12px] font-mono text-[var(--text)]"
                        >
                          {cmd}
                        </code>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Live Tool/Phase Execution Chips */}
              {variant?.toolChips && variant.toolChips.length > 0 && (
                <div dir="ltr" className="flex flex-wrap items-center gap-1.5 pb-1">
                  {variant.toolChips.map((chip) => (
                    <span
                      key={chip.id}
                      title={chip.detail}
                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-mono ${
                        chip.status === "error"
                          ? "border-red-400/50 text-red-500 bg-red-500/5"
                          : chip.status === "running"
                          ? "border-[var(--border-strong)] text-[var(--text)] bg-[var(--surface-subtle)] animate-pulse"
                          : "border-[var(--border-hairline)] text-[var(--text-muted)] bg-[var(--surface-elevated)]"
                      }`}
                    >
                      <span>{chip.name}</span>
                      {chip.detail ? <span className="opacity-70 truncate max-w-[140px]">· {chip.detail}</span> : null}
                    </span>
                  ))}
                </div>
              )}

              {/* Rendered assistant reply with interactive code blocks */}
              {content && (
                <div dir="auto" className="rhenium-prose">
                  {segments ? (
                    segments.map((seg, idx) =>
                      seg.kind === "code" ? (
                        <RichCodeBlock
                          key={idx}
                          messageId={msg.id}
                          language={seg.language}
                          code={seg.code}
                          index={seg.index}
                          onPreview={openArtifact}
                        />
                      ) : seg.text.trim() ? (
                        <Streamdown key={idx} dir="auto" isAnimating={false}>
                          {seg.text}
                        </Streamdown>
                      ) : null
                    )
                  ) : (
                    <Streamdown dir="auto" isAnimating={Boolean(msg.isStreaming)}>{content}</Streamdown>
                  )}
                </div>
              )}

              {/* Interactive Video Downloader Quality Picker Pills (Direct Execution, Bypassing Ollama) */}
              {!msg.isStreaming && variant?.downloadOptions && variant.downloadOptions.qualities.length > 0 && (
                <div dir={dir} className="flex flex-wrap items-center gap-1.5 pt-1">
                  {variant.downloadOptions.qualities.map((q) => (
                    <button
                      key={q.format_id}
                      type="button"
                      disabled={isStreaming || Boolean(variant.activeDownload)}
                      onClick={() =>
                        void downloadMediaDirect(
                          msg.id,
                          variant.downloadOptions!.url,
                          q.format_id,
                          q.label
                        )
                      }
                      className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--surface-elevated)] hover:bg-[var(--secondary)] px-3 py-1 text-[12px] font-medium text-[var(--text)] transition-colors cursor-pointer disabled:opacity-50"
                    >
                      <DownloadSimple size={12} />
                      <span>{q.label}</span>
                      {q.filesize_label && q.filesize_label !== "—" && (
                        <span className="text-[11px] text-[var(--text-muted)] tabular-nums">({q.filesize_label})</span>
                      )}
                    </button>
                  ))}
                </div>
              )}

              {/* Live % Download Progress Bar inside Chat Bubble */}
              {variant?.activeDownload && (
                <div dir={dir} className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3 space-y-1.5 max-w-md">
                  <div className="flex items-center justify-between text-[12px] font-medium tabular-nums">
                    <span>
                      {dir === "rtl"
                        ? variant.activeDownload.status === "remuxing"
                          ? "جاري تجهيز ملف MP4..."
                          : `جاري التحميل (${variant.activeDownload.label || ""})...`
                        : variant.activeDownload.status === "remuxing"
                        ? "Remuxing playable MP4…"
                        : `Downloading (${variant.activeDownload.label || ""})…`}
                    </span>
                    <span className="font-mono">{variant.activeDownload.percent ?? 0}%</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[var(--secondary)] overflow-hidden">
                    <div
                      className="h-full bg-[var(--primary)] transition-all"
                      style={{ width: `${Math.max(4, variant.activeDownload.percent ?? 8)}%` }}
                    />
                  </div>
                </div>
              )}

              {/* Download Error + 1-Click Safari Cookie Retry */}
              {!msg.isStreaming && variant?.downloadError && (
                <div dir={dir} className="rounded-xl border border-red-500/30 bg-[var(--surface-elevated)] p-3 space-y-2 max-w-lg">
                  <div className="flex items-center gap-2 text-[12.5px] text-red-500">
                    <WarningCircle size={15} className="shrink-0" />
                    <span className="break-words">{variant.downloadError.message}</span>
                  </div>
                  {variant.downloadError.url && (
                    <button
                      type="button"
                      onClick={() =>
                        void downloadMediaDirect(
                          msg.id,
                          variant.downloadError!.url,
                          variant.downloadError!.format_id || "best",
                          variant.downloadError!.format_id || "best",
                          true
                        )
                      }
                      className="inline-flex items-center gap-1.5 h-7 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer"
                    >
                      <ArrowsClockwise size={13} />
                      <span>
                        {dir === "rtl"
                          ? "إعادة المحاولة بملفات Safari / Retry with Safari Cookies"
                          : "Retry with Safari Cookies / إعادة المحاولة بملفات Safari"}
                      </span>
                    </button>
                  )}
                </div>
              )}

              {/* Immediate Inline Playable Chat Media Card (MIME-safe, never mounts <img> for .html/.txt and never duplicates liveArtifact) */}
              {!msg.isStreaming && variant?.savedMedia && !(variant?.liveArtifact && variant.savedMedia.kind === "file") && (
                <div dir={dir} className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] overflow-hidden max-w-lg space-y-2.5 p-3">
                  {variant.savedMedia.kind === "file" ? (
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-subtle)] p-3 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <FileText size={18} className="text-[var(--text-muted)] shrink-0" />
                        <span className="text-[12.5px] font-mono font-medium truncate">
                          {variant.savedMedia.meta.display_filename || variant.savedMedia.file_name}
                        </span>
                      </div>
                      <span className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums shrink-0">
                        {formatMediaBytes(variant.savedMedia.meta.size_bytes)}
                      </span>
                    </div>
                  ) : variant.savedMedia.meta.media_subkind === "audio" ? (
                    <ManagedChatAudio item={variant.savedMedia} />
                  ) : variant.savedMedia.kind === "video" ? (
                    <div className="rounded-xl overflow-hidden bg-[var(--surface-subtle)] aspect-video">
                      <ManagedChatVideo item={variant.savedMedia} />
                    </div>
                  ) : variant.savedMedia.kind === "image" && /\.(png|jpe?g|webp|gif|svg)$/i.test(variant.savedMedia.file_name) ? (
                    <img
                      key={`${variant.savedMedia.id}-${variant.savedMedia.content_sha256 ?? variant.savedMedia.created_at}`}
                      src={mediaUrl(variant.savedMedia.url)}
                      alt={variant.savedMedia.prompt}
                      className="w-full max-h-[320px] rounded-xl object-contain bg-[var(--surface-subtle)]"
                    />
                  ) : (
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-subtle)] p-3 flex items-center gap-2">
                      <FileText size={16} className="text-[var(--text-muted)]" />
                      <span className="text-[12px] font-mono truncate">{variant.savedMedia.file_name}</span>
                    </div>
                  )}
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
                    <span className="font-medium truncate bidi-auto">{variant.savedMedia.prompt}</span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {variant.savedMedia.meta.pq_verified && (
                        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 px-2 py-0.5 text-[10.5px] font-mono">
                          <ShieldCheck size={11} weight="fill" />
                          <span>PQ Verified ✓</span>
                        </span>
                      )}
                      <span className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                        {variant.savedMedia.meta.quality ? `${variant.savedMedia.meta.quality} · ` : ""}
                        {formatMediaBytes(variant.savedMedia.meta.size_bytes)}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {variant.savedMedia.kind === "file" && (
                      <button
                        type="button"
                        onClick={() =>
                          void downloadAuthenticatedZipBundle(
                            variant.savedMedia!.id,
                            `${variant.savedMedia!.meta.display_filename || variant.savedMedia!.file_name}_bundle.zip`
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg)] hover:bg-[var(--secondary)] px-3 py-1 text-[12px] font-medium text-[var(--text)] cursor-pointer"
                      >
                        <Archive size={13} />
                        <span>Export Bundle (.zip)</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => void saveMediaToFolder(variant.savedMedia!)}
                      className="inline-flex items-center gap-1.5 rounded-full bg-[var(--primary)] text-[var(--primary-fg)] px-3 py-1 text-[12px] font-medium cursor-pointer"
                    >
                      <FolderOpen size={13} />
                      <span>{dir === "rtl" ? "حفظ في مجلد..." : "Save to Folder…"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setActiveNav("library");
                      }}
                      className="inline-flex items-center gap-1.5 rounded-full bg-[var(--secondary)] px-3 py-1 text-[12px] font-medium text-[var(--text)] cursor-pointer"
                    >
                      <Eye size={13} />
                      <span>{dir === "rtl" ? "فتح في المكتبة / Open in Library" : "Open in Library / فتح في المكتبة"}</span>
                    </button>
                    {variant.savedMedia.kind === "video" && variant.savedMedia.meta.media_subkind !== "audio" && (
                      <button
                        type="button"
                        disabled={isolatingMediaId === variant.savedMedia.id}
                        onClick={async () => {
                          const mid = variant.savedMedia!.id;
                          setIsolatingMediaId(mid);
                          try {
                            const res = await apiJson<{ media: { file_name: string; id: string }; tier_label: string }>("/api/media/remove-music", {
                              method: "POST",
                              body: JSON.stringify({ media_id: mid, prefer_neural: true }),
                            });
                            await refreshMedia();
                            setIsolateNote((prev) => ({ ...prev, [mid]: `${res.tier_label} · ${res.media.file_name}` }));
                          } finally {
                            setIsolatingMediaId(null);
                          }
                        }}
                        className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--bg)] hover:bg-[var(--secondary)] px-3 py-1 text-[12px] font-medium text-[var(--text)] cursor-pointer disabled:opacity-50"
                      >
                        <Waveform size={13} />
                        <span>
                          {isolatingMediaId === variant.savedMedia.id
                            ? (dir === "rtl" ? "جاري حذف الموسيقى..." : "Removing music…")
                            : (dir === "rtl" ? "حذف الموسيقى / Remove Music" : "Remove Music / حذف الموسيقى")}
                        </span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={async () => {
                        const mid = variant.savedMedia!.id;
                        await deleteMediaItem(mid);
                        clearMessageSavedMedia(msg.id);
                      }}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] hover:text-red-500 px-3 py-1 text-[12px] font-medium text-[var(--text-muted)] cursor-pointer"
                    >
                      <Trash size={13} />
                      <span>{dir === "rtl" ? "حذف نهائي / Delete Permanently" : "Delete Permanently / حذف نهائي"}</span>
                    </button>
                  </div>
                  {isolateNote[variant.savedMedia.id] && (
                    <div className="text-[11.5px] font-mono text-[var(--text-muted)]">{isolateNote[variant.savedMedia.id]}</div>
                  )}
                </div>
              )}

              {/* Live Stateful Artifact Card (single crisp card with Preview, Zip Export & PQ Verified badge) */}
              {variant?.liveArtifact && (
                <div
                  dir={dir}
                  className="rounded-xl border border-[var(--border-strong)] bg-[var(--surface-elevated)] p-3 flex flex-wrap items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-[13px] font-semibold truncate">{variant.liveArtifact.title}</span>
                      {variant.liveArtifact.pqVerified && (
                        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 px-2 py-0.5 text-[10.5px] font-mono shrink-0">
                          <ShieldCheck size={11} weight="fill" />
                          <span>PQ Verified ✓</span>
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">
                      {variant.liveArtifact.filename} · {formatMediaBytes(variant.liveArtifact.bytes) || `${variant.liveArtifact.bytes.toLocaleString()} B`}
                      {variant.liveArtifact.version ? ` · v${variant.liveArtifact.version}` : ""}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        openArtifact({
                          id: variant.liveArtifact!.artifactId,
                          artifactId: variant.liveArtifact!.artifactId,
                          mediaId: variant.liveArtifact!.mediaId,
                          version: variant.liveArtifact!.version,
                          pqVerified: variant.liveArtifact!.pqVerified,
                          title: variant.liveArtifact!.title,
                          filename: variant.liveArtifact!.filename,
                          language: variant.liveArtifact!.filename.endsWith(".svg") ? "svg" : "html",
                          code: variant.liveArtifact!.code || "",
                          previewUrl: variant.liveArtifact!.previewUrl,
                          storageUrl: variant.liveArtifact!.storageUrl,
                        })
                      }
                      className="h-7 px-2.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[11.5px] font-medium cursor-pointer"
                    >
                      {t(lang, "preview")}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void downloadAuthenticatedZipBundle(
                          variant.liveArtifact!.mediaId || variant.liveArtifact!.artifactId,
                          `${variant.liveArtifact!.filename}_bundle.zip`
                        )
                      }
                      className="h-7 px-2.5 rounded-lg border border-[var(--border-hairline)] text-[11.5px] text-[var(--text)] hover:bg-[var(--surface-subtle)] inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Archive size={12} />
                      <span>Export Bundle (.zip)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveNav("library")}
                      className="h-7 px-2.5 rounded-lg border border-[var(--border-hairline)] text-[11.5px] text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
                    >
                      {t(lang, "library")}
                    </button>
                  </div>
                </div>
              )}

              {/* Clickable Preview Artifact Cards (only when no liveArtifact is already shown) */}
              {!variant?.liveArtifact && artifacts.length > 0 && (
                <div dir={dir} className="flex flex-wrap justify-start gap-2 pt-1">
                  {artifacts.map((art) => (
                    <button
                      key={art.id}
                      type="button"
                      onClick={() => openArtifact(art)}
                      className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] hover:bg-[var(--surface-subtle)] px-3 py-2 text-[12.5px] transition-colors cursor-pointer"
                    >
                      <Code size={15} className="text-[var(--text-muted)]" />
                      <span className="font-medium text-[var(--text)]">{art.title}</span>
                      <span className="text-[11px] text-[var(--text-muted)]">{t(lang, "openArtifact")}</span>
                    </button>
                  ))}
                </div>
              )}

              {/* Inline Project Citations */}
              {variant?.citations && variant.citations.length > 0 && (
                <div dir={dir} className="pt-1 flex flex-wrap items-center justify-start gap-1.5">
                  <span className="text-[11.5px] text-[var(--text-muted)]">{t(lang, "sources")}:</span>
                  {variant.citations.map((cit) => (
                    <span
                      key={cit.n}
                      title={cit.snippet}
                      className="inline-flex items-center gap-1 rounded-full bg-[var(--surface-subtle)] border border-[var(--border-hairline)] px-2 py-0.5 text-[11.5px] text-[var(--text)]"
                    >
                      <span className="font-mono font-semibold">[{cit.n}]</span>
                      <span className="truncate max-w-[160px]">{cit.file}</span>
                    </span>
                  ))}
                </div>
              )}

              {/* BiDi-Aligned Full Message Action Bar (`rtl` -> right, `ltr` -> left) */}
              {!msg.isStreaming && content && (
                <div
                  dir={dir}
                  className="flex flex-wrap items-center justify-start gap-2.5 pt-1 text-[11.5px] text-[var(--text-muted)]"
                >
                  {variants.length > 1 && (
                    <div dir="ltr" className="inline-flex items-center gap-1 rounded-md bg-[var(--surface-subtle)] px-1.5 py-0.5 tabular-nums">
                      <button
                        type="button"
                        disabled={activeIdx === 0}
                        onClick={() => selectMessageVariant(msg.id, activeIdx - 1)}
                        className="disabled:opacity-30 cursor-pointer"
                      >
                        <CaretLeft size={12} />
                      </button>
                      <span>
                        {activeIdx + 1} / {variants.length}
                      </span>
                      <button
                        type="button"
                        disabled={activeIdx === variants.length - 1}
                        onClick={() => selectMessageVariant(msg.id, activeIdx + 1)}
                        className="disabled:opacity-30 cursor-pointer"
                      >
                        <CaretRight size={12} />
                      </button>
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => void handleCopy(msg.id, content)}
                    className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors cursor-pointer"
                  >
                    {copiedId === msg.id ? <Check size={13} /> : <Copy size={13} />}
                    <span>{copiedId === msg.id ? t(lang, "copied") : t(lang, "copy")}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => void regenerateMessage(msg.id)}
                    className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors cursor-pointer"
                  >
                    <ArrowsClockwise size={13} />
                    <span>{dir === "rtl" ? "إعادة التوليد" : "Regenerate"}</span>
                  </button>

                  {liveModels.length > 0 && (
                    <DropdownMenu.Root>
                      <DropdownMenu.Trigger asChild>
                        <button
                          type="button"
                          className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors cursor-pointer"
                        >
                          <ArrowsLeftRight size={13} />
                          <span>{dir === "rtl" ? "تبديل النموذج" : "Switch Model"}</span>
                        </button>
                      </DropdownMenu.Trigger>
                      <DropdownMenu.Portal>
                        <DropdownMenu.Content
                          side="top"
                          align="start"
                          sideOffset={6}
                          className="z-50 w-64 rounded-xl border border-[var(--border-strong)] bg-[var(--bg)] p-1.5 shadow-xl text-[12px]"
                        >
                          {liveModels.map((m) => (
                            <DropdownMenu.Item
                              key={m.id}
                              onSelect={() => void regenerateMessage(msg.id, m.id)}
                              className="flex flex-col items-start px-2.5 py-1.5 rounded-lg outline-none hover:bg-[var(--surface-subtle)] cursor-pointer"
                            >
                              <span className="font-medium text-[var(--text)]">{m.name}</span>
                              <span className="text-[10.5px] text-[var(--text-muted)]">{m.provider}</span>
                            </DropdownMenu.Item>
                          ))}
                        </DropdownMenu.Content>
                      </DropdownMenu.Portal>
                    </DropdownMenu.Root>
                  )}

                  <button
                    type="button"
                    onClick={() => setContextPanel({ kind: "thought", messageId: msg.id })}
                    className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors cursor-pointer"
                  >
                    <GitBranch size={13} />
                    <span>{dir === "rtl" ? "خريطة التفكير" : t(lang, "thoughtMap")}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => handleReadAloud(msg.id, content, dir)}
                    className="inline-flex items-center gap-1 hover:text-[var(--text)] transition-colors cursor-pointer"
                  >
                    {speakingId === msg.id ? <Stop size={13} weight="fill" /> : <SpeakerHigh size={13} />}
                    <span>{speakingId === msg.id ? (dir === "rtl" ? "إيقاف" : "Stop") : dir === "rtl" ? "قراءة صوتية" : "Read Aloud"}</span>
                  </button>

                  {variant?.tokensPerSec ? (
                    <span dir="ltr" className="font-mono tabular-nums text-[11px]">
                      · {variant.tokensPerSec.toFixed(1)} tok/s
                    </span>
                  ) : null}

                  {variant?.modelName && <span dir="ltr">· {variant.modelName}</span>}
                </div>
              )}
            </div>
          );
        })}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
