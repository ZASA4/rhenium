import * as Popover from "@radix-ui/react-popover";
import {
  BookOpen,
  CaretDown,
  Check,
  Cpu,
  FilmStrip,
  Image as ImageIcon,
  SidebarSimple,
  Columns,
  Sparkle,
} from "@phosphor-icons/react";
import { useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { ReasoningEffort } from "../types";

export function Header() {
  const {
    lang,
    sidebarOpen,
    setSidebarOpen,
    models,
    ollamaOnline,
    selectedModelId,
    selectedVideoModelId,
    selectedImageModelId,
    dockMode,
    setSelectedModelId,
    effort,
    setEffort,
    citedResearch,
    setCitedResearch,
    canvasOpen,
    setCanvasOpen,
  } = useRheniumStore();

  const [open, setOpen] = useState(false);
  const copy = t(lang);

  const activeId =
    dockMode === "video"
      ? selectedVideoModelId
      : dockMode === "image"
      ? selectedImageModelId
      : selectedModelId;

  const activeModel = models.find((m) => m.id === activeId) ?? {
    id: activeId,
    name: "RHENIUM-1 Core",
    ram_gb: 1.4,
    provider: "RHENIUM Local Engine",
  };

  const chatModels = models.filter((m) => m.category === "chat");
  const videoModels = models.filter((m) => m.category === "video");
  const imageModels = models.filter((m) => m.category === "image");

  const efforts: { id: ReasoningEffort; label: string }[] = [
    { id: "low", label: copy.effortLow },
    { id: "medium", label: copy.effortMedium },
    { id: "high", label: copy.effortHigh },
    { id: "max", label: copy.effortMax },
  ];

  return (
    <header
      className="h-[52px] shrink-0 border-b flex items-center justify-between px-3 gap-2 select-none"
      style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
    >
      {/* Start: Sidebar toggle + Model Popover */}
      <div className="flex items-center gap-2 min-w-0">
        {!sidebarOpen && (
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            className="h-8 w-8 rounded-lg flex items-center justify-center transition-colors hover:opacity-80"
            style={{ backgroundColor: "var(--secondary)", color: "var(--text)" }}
            title="Toggle Sidebar"
          >
            <SidebarSimple size={17} weight="regular" />
          </button>
        )}

        <Popover.Root open={open} onOpenChange={setOpen}>
          <Popover.Trigger asChild>
            <button
              type="button"
              className="h-8 px-2.5 rounded-lg flex items-center gap-2 text-sm font-medium transition-colors border"
              style={{
                backgroundColor: "var(--surface-elevated)",
                borderColor: "var(--border-hairline)",
                color: "var(--text)",
              }}
            >
              {dockMode === "video" ? (
                <FilmStrip size={15} weight="duotone" />
              ) : dockMode === "image" ? (
                <ImageIcon size={15} weight="duotone" />
              ) : (
                <Sparkle size={15} weight="duotone" />
              )}
              <span className="truncate max-w-[180px]">{activeModel.name}</span>
              <span
                className="text-[11px] font-mono px-1.5 py-0.5 rounded-md"
                style={{ backgroundColor: "var(--secondary)", color: "var(--text-muted)" }}
              >
                {activeModel.ram_gb}GB
              </span>
              <CaretDown size={13} style={{ color: "var(--text-muted)" }} />
            </button>
          </Popover.Trigger>

          <Popover.Portal>
            <Popover.Content
              align="start"
              sideOffset={6}
              className="z-50 w-[340px] max-h-[460px] overflow-y-auto rounded-xl border p-2 shadow-xl"
              style={{
                backgroundColor: "var(--bg)",
                borderColor: "var(--border-strong)",
                color: "var(--text)",
              }}
            >
              <div className="px-2 py-1 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
                  RHENIUM-1 & Local LLMs
                </span>
                <span
                  className="text-[10px] font-mono px-1.5 py-0.5 rounded"
                  style={{ backgroundColor: "var(--secondary)", color: "var(--text-muted)" }}
                >
                  {ollamaOnline ? "Ollama Live" : "Local Ready"}
                </span>
              </div>

              <div className="space-y-0.5 mb-2">
                {chatModels.map((m) => {
                  const selected = m.id === activeId;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => {
                        setSelectedModelId(m.id);
                        setOpen(false);
                      }}
                      className="w-full text-start px-2.5 py-2 rounded-lg flex items-start justify-between gap-2 transition-colors"
                      style={{
                        backgroundColor: selected ? "var(--secondary)" : "transparent",
                      }}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 text-sm font-medium">
                          <Cpu size={14} style={{ color: "var(--accent)" }} />
                          <span className="truncate">{m.name}</span>
                        </div>
                        <div className="text-xs truncate mt-0.5" style={{ color: "var(--text-muted)" }}>
                          {m.provider} · {m.license}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <span
                          className="text-[11px] font-mono px-1.5 py-0.5 rounded"
                          style={{ backgroundColor: "var(--surface-subtle)", color: "var(--text-muted)" }}
                        >
                          {m.ram_gb}GB
                        </span>
                        {selected && <Check size={14} weight="bold" />}
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="px-2 py-1 border-t mt-1 pt-2" style={{ borderColor: "var(--border-hairline)" }}>
                <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
                  RHENIUM-Video (Apache 2.0)
                </span>
              </div>
              <div className="space-y-0.5 mb-2">
                {videoModels.map((m) => {
                  const selected = m.id === activeId;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => {
                        setSelectedModelId(m.id);
                        setOpen(false);
                      }}
                      className="w-full text-start px-2.5 py-2 rounded-lg flex items-start justify-between gap-2"
                      style={{ backgroundColor: selected ? "var(--secondary)" : "transparent" }}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 text-sm font-medium">
                          <FilmStrip size={14} style={{ color: "var(--accent)" }} />
                          <span className="truncate">{m.name}</span>
                        </div>
                        <div className="text-xs truncate mt-0.5" style={{ color: "var(--text-muted)" }}>
                          {m.description}
                        </div>
                      </div>
                      <span
                        className="text-[11px] font-mono px-1.5 py-0.5 rounded shrink-0"
                        style={{ backgroundColor: "var(--surface-subtle)", color: "var(--text-muted)" }}
                      >
                        {m.ram_gb}GB
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="px-2 py-1 border-t mt-1 pt-2" style={{ borderColor: "var(--border-hairline)" }}>
                <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
                  Local Image Engines
                </span>
              </div>
              <div className="space-y-0.5">
                {imageModels.map((m) => {
                  const selected = m.id === activeId;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => {
                        setSelectedModelId(m.id);
                        setOpen(false);
                      }}
                      className="w-full text-start px-2.5 py-2 rounded-lg flex items-start justify-between gap-2"
                      style={{ backgroundColor: selected ? "var(--secondary)" : "transparent" }}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 text-sm font-medium">
                          <ImageIcon size={14} style={{ color: "var(--accent)" }} />
                          <span className="truncate">{m.name}</span>
                        </div>
                        <div className="text-xs truncate mt-0.5" style={{ color: "var(--text-muted)" }}>
                          {m.provider}
                        </div>
                      </div>
                      <span
                        className="text-[11px] font-mono px-1.5 py-0.5 rounded shrink-0"
                        style={{ backgroundColor: "var(--surface-subtle)", color: "var(--text-muted)" }}
                      >
                        {m.ram_gb}GB
                      </span>
                    </button>
                  );
                })}
              </div>
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
      </div>

      {/* Center: Segmented Reasoning Effort Pill */}
      <div
        className="hidden md:flex items-center p-0.5 rounded-full border text-xs"
        style={{ backgroundColor: "var(--surface-subtle)", borderColor: "var(--border-hairline)" }}
      >
        {efforts.map((item) => {
          const active = effort === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setEffort(item.id)}
              className="px-2.5 py-1 rounded-full font-medium transition-all"
              style={{
                backgroundColor: active ? "var(--primary)" : "transparent",
                color: active ? "var(--primary-fg)" : "var(--text-muted)",
              }}
            >
              {item.label}
            </button>
          );
        })}
      </div>

      {/* End: Cited Research toggle + Split-View Canvas toggle */}
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => setCitedResearch(!citedResearch)}
          className="h-8 px-2.5 rounded-lg text-xs font-medium flex items-center gap-1.5 border transition-colors"
          style={{
            backgroundColor: citedResearch ? "var(--primary)" : "var(--surface-elevated)",
            color: citedResearch ? "var(--primary-fg)" : "var(--text)",
            borderColor: citedResearch ? "var(--primary)" : "var(--border-hairline)",
          }}
        >
          <BookOpen size={14} weight={citedResearch ? "fill" : "regular"} />
          <span className="hidden sm:inline">{copy.citedResearch}</span>
        </button>

        <button
          type="button"
          onClick={() => setCanvasOpen(!canvasOpen)}
          className="h-8 px-2.5 rounded-lg text-xs font-medium flex items-center gap-1.5 border transition-colors"
          style={{
            backgroundColor: canvasOpen ? "var(--secondary)" : "var(--surface-elevated)",
            color: "var(--text)",
            borderColor: canvasOpen ? "var(--border-strong)" : "var(--border-hairline)",
          }}
        >
          <Columns size={14} weight={canvasOpen ? "fill" : "regular"} />
          <span className="hidden sm:inline">{copy.canvas}</span>
        </button>
      </div>
    </header>
  );
}
