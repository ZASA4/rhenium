import * as Collapsible from "@radix-ui/react-collapsible";
import {
  ArrowCounterClockwise,
  CaretDown,
  CaretLeft,
  CaretRight,
  Check,
  Code,
  Copy,
  FilmStrip,
  PencilSimpleLine,
  Play,
  Sparkle,
  Paperclip,
} from "@phosphor-icons/react";
import { motion } from "framer-motion";
import Lenis from "lenis";
import { useEffect, useRef, useState } from "react";
import { Streamdown } from "streamdown";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { AssistantVariant, ChatMessage } from "../types";

function ThinkingBlock({
  messageId,
  variant,
  isStreaming,
}: {
  messageId: string;
  variant: AssistantVariant;
  isStreaming: boolean;
}) {
  const { lang, reRunFromEditedThought } = useRheniumStore();
  const copy = t(lang);
  const [open, setOpen] = useState(isStreaming);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");

  useEffect(() => {
    if (isStreaming) setOpen(true);
  }, [isStreaming]);

  if (variant.thinkingSteps.length === 0 && !isStreaming) return null;

  const startEdit = () => {
    setDraft(variant.thinkingSteps.join("\n"));
    setEditing(true);
    setOpen(true);
  };

  const submitSteer = async () => {
    if (!draft.trim()) return;
    setEditing(false);
    await reRunFromEditedThought(messageId, draft.trim());
  };

  return (
    <Collapsible.Root
      open={open}
      onOpenChange={setOpen}
      className="mb-3 rounded-xl border overflow-hidden transition-colors"
      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
    >
      <div className="px-3 py-2 flex items-center justify-between gap-2">
        <Collapsible.Trigger className="flex items-center gap-2 text-xs font-medium cursor-pointer flex-1 text-start">
          <Sparkle size={14} weight="duotone" style={{ color: "var(--accent)" }} />
          <span>{isStreaming && !variant.content ? copy.thinkingStreaming : copy.thinkingProcess}</span>
          <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
            ({variant.thinkingSteps.length})
          </span>
          {variant.steered && (
            <span
              className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              {copy.steeredBadge}
            </span>
          )}
          {variant.thinkingElapsedMs ? (
            <span className="text-[11px] font-mono" style={{ color: "var(--text-muted)" }}>
              · {(variant.thinkingElapsedMs / 1000).toFixed(2)}s
            </span>
          ) : null}
          <CaretDown
            size={12}
            className={`ms-1 transition-transform ${open ? "rotate-0" : "-rotate-90"}`}
            style={{ color: "var(--text-muted)" }}
          />
        </Collapsible.Trigger>

        {!isStreaming && !editing && (
          <button
            type="button"
            onClick={startEdit}
            className="px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 border transition-colors hover:opacity-80"
            style={{
              backgroundColor: "var(--bg)",
              borderColor: "var(--border-hairline)",
              color: "var(--text)",
            }}
          >
            <PencilSimpleLine size={12} />
            <span>{copy.editThinkingSteer}</span>
          </button>
        )}
      </div>

      <Collapsible.Content className="px-3 pb-3 pt-1 border-t" style={{ borderColor: "var(--border-hairline)" }}>
        {editing ? (
          <div className="space-y-2 pt-1">
            <textarea
              rows={5}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              className="w-full rounded-lg border p-2.5 text-xs font-mono leading-relaxed bg-transparent outline-none resize-y"
              style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-strong)", color: "var(--text)" }}
              placeholder="Edit reasoning steps, decisions, or constraints..."
            />
            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setEditing(false)}
                className="px-2.5 py-1.5 rounded-lg text-xs border"
                style={{ borderColor: "var(--border-hairline)", color: "var(--text-muted)" }}
              >
                {copy.cancel}
              </button>
              <button
                type="button"
                onClick={() => void submitSteer()}
                className="px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5"
                style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
              >
                <ArrowCounterClockwise size={13} />
                <span>{copy.reRunFromThought}</span>
              </button>
            </div>
          </div>
        ) : (
          <ol className="space-y-1.5 ps-4 m-0 text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
            {variant.thinkingSteps.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
        )}
      </Collapsible.Content>
    </Collapsible.Root>
  );
}

function VideoProgressCard({ variant }: { variant: AssistantVariant }) {
  const { lang, openVideoInCanvas } = useRheniumStore();
  const copy = t(lang);
  const job = variant.videoJob;
  if (!job) return null;

  return (
    <div
      className="my-2 rounded-2xl border p-4 space-y-3"
      style={{
        backgroundColor: "var(--vs-bg)",
        color: "var(--vs-text)",
        borderColor: "rgba(255,255,255,0.1)",
      }}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-medium">
          <FilmStrip size={16} style={{ color: "var(--vs-primary)" }} />
          <span>{variant.modelId}</span>
          <span
            className="font-mono text-[10px] px-1.5 py-0.5 rounded"
            style={{ backgroundColor: "var(--vs-secondary)", color: "var(--vs-accent)" }}
          >
            {job.aspect} · {job.camera}
          </span>
        </div>
        <span className="font-mono text-xs" style={{ color: "var(--vs-primary)" }}>
          {job.progress}%
        </span>
      </div>

      {/* Progress Bar */}
      <div className="h-1.5 w-full rounded-full overflow-hidden" style={{ backgroundColor: "var(--vs-secondary)" }}>
        <motion.div
          className="h-full rounded-full"
          style={{ backgroundColor: "var(--vs-primary)" }}
          initial={{ width: "4%" }}
          animate={{ width: `${Math.max(job.progress, 4)}%` }}
          transition={{ duration: 0.25 }}
        />
      </div>

      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="opacity-75 truncate">{job.stage}</span>
        {job.status === "completed" && job.media && (
          <button
            type="button"
            onClick={() => openVideoInCanvas(job.media!)}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 shrink-0"
            style={{ backgroundColor: "var(--vs-primary)", color: "#060709" }}
          >
            <Play size={12} weight="fill" />
            <span>{copy.openInCanvas}</span>
          </button>
        )}
      </div>
    </div>
  );
}

function AssistantMessageRow({ msg, isLast }: { msg: ChatMessage; isLast: boolean }) {
  const { lang, streaming, switchVariant, openCodeArtifact } = useRheniumStore();
  const copy = t(lang);
  const [copied, setCopied] = useState(false);

  const variants = msg.variants ?? [];
  const activeIdx = msg.activeVariantIndex ?? 0;
  const variant = variants[activeIdx];
  if (!variant) return null;

  const activeStreaming = streaming && isLast;

  const handleCopy = () => {
    void navigator.clipboard.writeText(variant.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18 }}
      className="w-full"
    >
      <ThinkingBlock messageId={msg.id} variant={variant} isStreaming={activeStreaming} />

      {variant.videoJob && <VideoProgressCard variant={variant} />}

      {variant.imageMedia && (
        <div className="my-2 rounded-xl overflow-hidden border max-w-md" style={{ borderColor: "var(--border-hairline)" }}>
          <img src={variant.imageMedia.url} alt={variant.imageMedia.prompt} className="w-full h-auto block" />
        </div>
      )}

      {variant.content && (
        <div className="rhenium-prose">
          <Streamdown isAnimating={activeStreaming}>{variant.content}</Streamdown>
        </div>
      )}

      {/* Action footer: Copy, Open in Code Canvas, Branch switcher < 1 / 2 > */}
      {!activeStreaming && (variant.content || variant.artifact) && (
        <div className="mt-2.5 flex items-center gap-2 text-xs" style={{ color: "var(--text-muted)" }}>
          <button
            type="button"
            onClick={handleCopy}
            className="px-2 py-1 rounded-md flex items-center gap-1 hover:opacity-80 transition-opacity"
            style={{ backgroundColor: "var(--surface-subtle)" }}
          >
            {copied ? <Check size={12} /> : <Copy size={12} />}
            <span>{copied ? copy.copied : copy.copy}</span>
          </button>

          {variant.artifact && (
            <button
              type="button"
              onClick={() => openCodeArtifact(variant.artifact!)}
              className="px-2 py-1 rounded-md flex items-center gap-1 hover:opacity-80 transition-opacity"
              style={{ backgroundColor: "var(--surface-subtle)", color: "var(--text)" }}
            >
              <Code size={12} />
              <span>{copy.openInCanvas}</span>
            </button>
          )}

          {variants.length > 1 && (
            <div
              className="flex items-center gap-1 px-1.5 py-0.5 rounded-md font-mono text-[11px]"
              style={{ backgroundColor: "var(--surface-subtle)" }}
            >
              <button
                type="button"
                disabled={activeIdx === 0}
                onClick={() => switchVariant(msg.id, -1)}
                className="p-0.5 disabled:opacity-30"
              >
                <CaretLeft size={12} />
              </button>
              <span>
                {activeIdx + 1} / {variants.length}
              </span>
              <button
                type="button"
                disabled={activeIdx === variants.length - 1}
                onClick={() => switchVariant(msg.id, 1)}
                className="p-0.5 disabled:opacity-30"
              >
                <CaretRight size={12} />
              </button>
            </div>
          )}

          <span className="ms-auto font-mono text-[11px] opacity-70">{variant.modelId}</span>
        </div>
      )}
    </motion.div>
  );
}

export function ChatStream() {
  const { lang, messages, setDraftPrompt, setDockMode, openLab, uiCompact } = useRheniumStore();
  const copy = t(lang);
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Lenis smooth scroll on the chat viewport
  useEffect(() => {
    const wrapper = scrollRef.current;
    if (!wrapper) return;
    const lenis = new Lenis({
      wrapper,
      content: wrapper.firstElementChild as HTMLElement,
      duration: 0.7,
      smoothWheel: true,
    });
    let rafId = 0;
    const raf = (time: number) => {
      lenis.raf(time);
      rafId = requestAnimationFrame(raf);
    };
    rafId = requestAnimationFrame(raf);
    return () => {
      cancelAnimationFrame(rafId);
      lenis.destroy();
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, messages[messages.length - 1]?.content]);

  const starters = [
    {
      title: "Architecture & Code",
      prompt: "Write a clean Python pipeline for local task orchestration and open it in Code Canvas.",
      action: () => {
        setDockMode("chat");
        setDraftPrompt("Write a clean Python pipeline for local task orchestration and open it in Code Canvas.");
      },
    },
    {
      title: "Generate Local Video",
      prompt: "Architectural glass pavilion in golden dawn light, subtle camera orbit",
      action: () => {
        setDockMode("video");
        setDraftPrompt("Architectural glass pavilion in golden dawn light, subtle camera orbit");
      },
    },
    {
      title: "Run Repo X-Ray",
      prompt: "Live-scan RHENIUM/ on disk for LOC, languages, and file layout.",
      action: () => openLab("repo-xray"),
    },
  ];

  return (
    <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 pt-6 pb-44">
      <div className={`mx-auto max-w-[820px] ${uiCompact ? "space-y-4" : "space-y-7"}`}>
        {messages.length === 0 ? (
          <div className="pt-16 pb-8 text-center space-y-6">
            <div className="space-y-2">
              <div
                className="mx-auto h-11 w-11 rounded-2xl flex items-center justify-center text-base font-bold tracking-tight"
                style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
              >
                Re
              </div>
              <h1 className="text-2xl font-semibold tracking-tight m-0">{copy.welcomeTitle}</h1>
              <p className="text-sm max-w-lg mx-auto m-0" style={{ color: "var(--text-muted)" }}>
                {copy.welcomeSubtitle}
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 max-w-2xl mx-auto text-start">
              {starters.map((s) => (
                <button
                  key={s.title}
                  type="button"
                  onClick={s.action}
                  className="p-3.5 rounded-xl border transition-colors hover:opacity-90 space-y-1"
                  style={{
                    backgroundColor: "var(--surface-elevated)",
                    borderColor: "var(--border-hairline)",
                  }}
                >
                  <div className="text-xs font-semibold">{s.title}</div>
                  <div className="text-xs line-clamp-2" style={{ color: "var(--text-muted)" }}>
                    {s.prompt}
                  </div>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg, idx) =>
            msg.role === "user" ? (
              <div key={msg.id} className="flex flex-col items-end">
                <div
                  className="max-w-[80%] rounded-2xl px-4 py-2.5 text-start whitespace-pre-wrap"
                  style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
                >
                  {msg.attachments && msg.attachments.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 mb-2">
                      {msg.attachments.map((att, i) => (
                        <span
                          key={i}
                          className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md border"
                          style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
                        >
                          <Paperclip size={11} />
                          <span className="truncate max-w-[160px]">{att.name}</span>
                        </span>
                      ))}
                    </div>
                  )}
                  {msg.content}
                </div>
              </div>
            ) : (
              <AssistantMessageRow key={msg.id} msg={msg} isLast={idx === messages.length - 1} />
            )
          )
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
