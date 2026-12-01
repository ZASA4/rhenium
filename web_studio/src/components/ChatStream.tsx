import {
  ArrowsClockwise,
  CaretLeft,
  CaretRight,
  Check,
  Code,
  Copy,
  FilmStrip,
  Paperclip,
  Play,
  Terminal,
  WarningCircle,
} from "@phosphor-icons/react";
import { motion } from "framer-motion";
import Lenis from "lenis";
import { useEffect, useRef, useState } from "react";
import { Streamdown } from "streamdown";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { AssistantVariant, ChatMessage, OfflineNotice } from "../types";
import { LiveMindMapPanel } from "./LiveMindMapPanel";

function OfflineStatusCard({ notice }: { notice?: OfflineNotice }) {
  const { lang, refreshModels } = useRheniumStore();
  const copy = t(lang);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);
  const commands = notice?.commands ?? ["ollama serve", "ollama pull qwen3:8b", "ollama pull deepseek-r1:8b"];

  return (
    <div
      className="rounded-2xl border p-4 space-y-3 text-start"
      style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-strong)" }}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <WarningCircle size={20} weight="fill" className="text-amber-500 shrink-0 mt-0.5" />
          <div className="space-y-0.5">
            <div className="text-sm font-semibold">{copy.offlineTitle}</div>
            <p className="text-xs m-0 leading-relaxed" style={{ color: "var(--text-muted)" }}>
              {notice?.message ?? copy.offlineDesc}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void refreshModels()}
          className="px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 shrink-0"
          style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
        >
          <ArrowsClockwise size={13} />
          <span>{copy.refreshModels}</span>
        </button>
      </div>

      <div className="space-y-1.5">
        {commands.map((cmd) => (
          <div
            key={cmd}
            className="px-3 py-1.5 rounded-lg border flex items-center justify-between gap-2 font-mono text-xs"
            style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
          >
            <span className="flex items-center gap-2 truncate">
              <Terminal size={13} style={{ color: "var(--text-muted)" }} />
              <span>{cmd}</span>
            </span>
            <button
              type="button"
              onClick={() => {
                void navigator.clipboard.writeText(cmd);
                setCopiedCmd(cmd);
                setTimeout(() => setCopiedCmd(null), 1300);
              }}
              className="px-2 py-0.5 rounded text-[11px]"
              style={{ backgroundColor: "var(--secondary)" }}
            >
              {copiedCmd === cmd ? copy.copied : copy.copy}
            </button>
          </div>
        ))}
      </div>
    </div>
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
      <div className="flex items-center justify-between gap-2 flex-wrap">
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
      <LiveMindMapPanel messageId={msg.id} variant={variant} isStreaming={activeStreaming} />

      {variant.offlineNotice && <OfflineStatusCard notice={variant.offlineNotice} />}

      {variant.videoJob && <VideoProgressCard variant={variant} />}

      {variant.imageMedia && (
        <div className="my-2 rounded-xl overflow-hidden border max-w-md" style={{ borderColor: "var(--border-hairline)" }}>
          <img src={variant.imageMedia.url} alt={variant.imageMedia.prompt} className="w-full h-auto block" />
        </div>
      )}

      {variant.content && (
        <div dir="auto" className="rhenium-prose bidi-auto">
          <Streamdown isAnimating={activeStreaming}>{variant.content}</Streamdown>
        </div>
      )}

      {!activeStreaming && (variant.content || variant.artifact || variants.length > 1) && (
        <div className="mt-2.5 flex items-center gap-2 text-xs" style={{ color: "var(--text-muted)" }}>
          {variant.content && (
            <button
              type="button"
              onClick={handleCopy}
              className="px-2 py-1 rounded-md flex items-center gap-1 hover:opacity-80"
              style={{ backgroundColor: "var(--surface-subtle)" }}
            >
              {copied ? <Check size={12} /> : <Copy size={12} />}
              <span>{copied ? copy.copied : copy.copy}</span>
            </button>
          )}

          {variant.artifact && (
            <button
              type="button"
              onClick={() => openCodeArtifact(variant.artifact!)}
              className="px-2 py-1 rounded-md flex items-center gap-1 hover:opacity-80"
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
  const { lang, messages, anyLiveLlm, setDraftPrompt, setDockMode, setMainView, uiCompact } = useRheniumStore();
  const copy = t(lang);
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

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

  // Balanced 2x2 starter grid — complete concise descriptions, ZERO truncation
  const starters = [
    {
      title: copy.starter1Title,
      desc: copy.starter1Desc,
      action: () => {
        setDockMode("chat");
        setDraftPrompt(
          lang === "ar"
            ? "حلّل خطوة بخطوة الفارق بين التكميم ثنائي البت و FP16 على Apple Silicon."
            : "Analyze step-by-step the trade-offs between 2-bit bit-plane quantization and FP16 on Apple Silicon."
        );
      },
    },
    {
      title: copy.starter2Title,
      desc: copy.starter2Desc,
      action: () => {
        setDockMode("video");
        setDraftPrompt(
          lang === "ar"
            ? "مبنى زجاجي معماري عند الفجر مع حركة كاميرا دائرية هادئة"
            : "Architectural glass pavilion at dawn with slow orbital camera motion"
        );
      },
    },
    {
      title: copy.starter3Title,
      desc: copy.starter3Desc,
      action: () => setMainView("self-edit"),
    },
    {
      title: copy.starter4Title,
      desc: copy.starter4Desc,
      action: () => setMainView("benchmarks"),
    },
  ];

  return (
    <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 pt-6 pb-44">
      <div className={`mx-auto max-w-[820px] ${uiCompact ? "space-y-4" : "space-y-7"}`}>
        {messages.length === 0 ? (
          <div className="pt-10 pb-8 space-y-6">
            <div className="text-center space-y-2">
              <div
                className="mx-auto h-11 w-11 rounded-2xl flex items-center justify-center text-base font-bold tracking-tight"
                style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
              >
                Re
              </div>
              <h1 className="text-2xl font-semibold tracking-tight m-0">{copy.welcomeTitle}</h1>
              <p className="text-sm max-w-xl mx-auto m-0" style={{ color: "var(--text-muted)" }}>
                {copy.welcomeSubtitle}
              </p>
            </div>

            {!anyLiveLlm && <OfflineStatusCard />}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-start">
              {starters.map((s) => (
                <button
                  key={s.title}
                  type="button"
                  onClick={s.action}
                  className="p-4 rounded-xl border transition-colors hover:opacity-90 space-y-1.5"
                  style={{
                    backgroundColor: "var(--surface-elevated)",
                    borderColor: "var(--border-hairline)",
                  }}
                >
                  <div className="text-xs font-semibold">{s.title}</div>
                  <div className="text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
                    {s.desc}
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
                  dir="auto"
                  className="max-w-[80%] rounded-2xl px-4 py-2.5 text-start whitespace-pre-wrap bidi-auto"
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
