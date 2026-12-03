import { useEffect, useMemo, useRef, useState } from "react";
import { Streamdown } from "streamdown";
import {
  Brain,
  CaretDown,
  CaretLeft,
  CaretRight,
  Check,
  Code,
  Copy,
  GitBranch,
  LockSimple,
  Pause,
  Quotes,
  WarningCircle,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { detectDominantDirection, segmentBidiRuns } from "../lib/bidi";
import { useStore } from "../store";
import type { ArtifactItem, ChatMessage } from "../types";

const CODE_BLOCK_RE = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;

function extractArtifacts(content: string, messageId: string): ArtifactItem[] {
  const out: ArtifactItem[] = [];
  let match: RegExpExecArray | null;
  let idx = 0;
  CODE_BLOCK_RE.lastIndex = 0;
  while ((match = CODE_BLOCK_RE.exec(content)) !== null) {
    const language = (match[1] || "text").toLowerCase();
    const code = match[2].trim();
    if (code.length >= 60 || ["html", "svg", "mermaid", "tsx", "jsx", "python", "typescript", "css"].includes(language)) {
      idx += 1;
      out.push({
        id: `${messageId}_art_${idx}`,
        title:
          language === "html"
            ? "HTML Preview"
            : language === "svg"
            ? "SVG Graphic"
            : language === "mermaid"
            ? "Mermaid Diagram"
            : `${language.toUpperCase()} Artifact #${idx}`,
        language,
        code,
      });
    }
  }
  return out;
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
    incognitoMode,
    pauseAndSteer,
    setContextPanel,
    selectMessageVariant,
    openArtifact,
    setQuotedText,
  } = useStore();

  const bottomRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [expandedThinking, setExpandedThinking] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [quotePopup, setQuotePopup] = useState<{ text: string; x: number; y: number } | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, messages[messages.length - 1]?.content]);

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
            return (
              <div key={msg.id} className="flex justify-end">
                <div className="max-w-[82%] rounded-2xl bg-[var(--secondary)] px-4 py-2.5 text-[var(--text)]">
                  {msg.quotedText && (
                    <div className="mb-1.5 border-s-2 border-[var(--user-accent)] ps-2 text-[12px] text-[var(--text-muted)] line-clamp-2 bidi-auto">
                      {msg.quotedText}
                    </div>
                  )}
                  <BidiParagraph text={msg.content} />
                </div>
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

          return (
            <div key={msg.id} className="flex flex-col gap-2">
              {/* Quiet Live Thinking Pill + Pause & Steer */}
              {hasThinking && (
                <div className="flex flex-wrap items-center gap-2">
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
                    steps.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setContextPanel({ kind: "thought", messageId: msg.id })}
                        className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-[12px] text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
                      >
                        <GitBranch size={12} />
                        <span>{t(lang, "thoughtMap")}</span>
                      </button>
                    )
                  )}
                </div>
              )}

              {/* Expanded inline thinking preview */}
              {isThoughtOpen && hasThinking && (
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3.5 py-2.5 text-[12.5px] text-[var(--text-muted)] space-y-1">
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

              {/* Streamdown rendered assistant reply */}
              {content && (
                <div dir={dir} className="rhenium-prose">
                  <Streamdown isAnimating={Boolean(msg.isStreaming)}>{content}</Streamdown>
                </div>
              )}

              {/* Clickable Artifact Cards (auto-open organic contextual side panel) */}
              {artifacts.length > 0 && (
                <div className="flex flex-wrap gap-2 pt-1">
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
                <div className="pt-1 flex flex-wrap items-center gap-1.5">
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

              {/* Subtle message footer: branch navigator < 1 / 2 > + copy + model name */}
              {!msg.isStreaming && content && (
                <div className="flex items-center gap-2 pt-0.5 text-[11.5px] text-[var(--text-muted)]">
                  {variants.length > 1 && (
                    <div className="inline-flex items-center gap-1 rounded-md bg-[var(--surface-subtle)] px-1.5 py-0.5 tabular-nums">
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

                  {variant?.modelName && <span>· {variant.modelName}</span>}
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
