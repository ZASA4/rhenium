import {
  ArrowUp,
  Camera,
  ChatCircleText,
  FilmStrip,
  Image as ImageIcon,
  LinkSimple,
  Paperclip,
  Stop,
  X,
} from "@phosphor-icons/react";
import { useRef, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";
import type { AspectRatio, CameraMove, ChatAttachment, DockMode } from "../types";

export function PromptDock() {
  const {
    lang,
    dockMode,
    setDockMode,
    draftPrompt,
    setDraftPrompt,
    streaming,
    sendPrompt,
    stopStreaming,
    videoAspect,
    setVideoAspect,
    videoCamera,
    setVideoCamera,
    videoAnchorName,
    setVideoAnchorName,
  } = useRheniumStore();

  const copy = t(lang);
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const anchorInputRef = useRef<HTMLInputElement>(null);

  const modes: { id: DockMode; label: string; icon: typeof ChatCircleText }[] = [
    { id: "chat", label: copy.modeChat, icon: ChatCircleText },
    { id: "video", label: copy.modeVideo, icon: FilmStrip },
    { id: "image", label: copy.modeImage, icon: ImageIcon },
  ];

  const aspects: AspectRatio[] = ["16:9", "9:16", "1:1"];
  const cameras: { id: CameraMove; label: string }[] = [
    { id: "static", label: copy.camStatic },
    { id: "zoom_in", label: copy.camZoomIn },
    { id: "pan_left", label: copy.camPanLeft },
    { id: "orbit", label: copy.camOrbit },
  ];

  const uploadFile = async (file: File, asAnchor = false) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/uploads", { method: "POST", body: fd });
    if (res.ok) {
      const data = await res.json();
      if (asAnchor) {
        setVideoAnchorName(data.original_name || file.name);
      } else {
        setAttachments((prev) => [
          ...prev,
          {
            name: data.original_name || file.name,
            kind: file.type.startsWith("image/") ? "image" : "file",
            url: data.url,
            sizeBytes: file.size,
          },
        ]);
      }
    }
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const pasted = e.clipboardData.getData("text");
    const urlMatch = pasted.match(/https?:\/\/[^\s]+/);
    if (urlMatch && !attachments.some((a) => a.url === urlMatch[0])) {
      setAttachments((prev) => [...prev, { name: urlMatch[0], kind: "url", url: urlMatch[0] }]);
    }
  };

  const handleSubmit = () => {
    if (streaming) {
      stopStreaming();
      return;
    }
    if (!draftPrompt.trim()) return;
    const currentAttachments = [...attachments];
    setAttachments([]);
    void sendPrompt(draftPrompt, currentAttachments);
  };

  const placeholder =
    dockMode === "video"
      ? copy.describeVideo
      : dockMode === "image"
      ? copy.describeImage
      : copy.askAnything;

  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-0 px-4 pb-4 pt-6 flex justify-center">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const files = Array.from(e.dataTransfer.files);
          for (const f of files) void uploadFile(f, false);
        }}
        className="pointer-events-auto w-full max-w-[820px] rounded-2xl border shadow-lg transition-colors"
        style={{
          backgroundColor: "var(--bg)",
          borderColor: dragOver ? "var(--primary)" : "var(--border-strong)",
        }}
      >
        {/* Inline Video Quick Controls (shown in Video Mode) */}
        {dockMode === "video" && (
          <div
            className="px-3 py-2 border-b flex flex-wrap items-center gap-2 text-xs rounded-t-2xl"
            style={{
              backgroundColor: "var(--vs-bg)",
              color: "var(--vs-text)",
              borderColor: "rgba(255,255,255,0.1)",
            }}
          >
            {/* Aspect Ratio */}
            <div className="flex items-center gap-1">
              <span className="opacity-60 text-[11px]">{copy.aspectRatio}:</span>
              {aspects.map((a) => (
                <button
                  key={a}
                  type="button"
                  onClick={() => setVideoAspect(a)}
                  className="px-2 py-0.5 rounded font-mono text-[11px] transition-colors"
                  style={{
                    backgroundColor: videoAspect === a ? "var(--vs-primary)" : "var(--vs-secondary)",
                    color: videoAspect === a ? "#060709" : "var(--vs-text)",
                  }}
                >
                  {a}
                </button>
              ))}
            </div>

            {/* Camera Movement */}
            <div className="flex items-center gap-1">
              <Camera size={12} className="opacity-70" />
              {cameras.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setVideoCamera(c.id)}
                  className="px-2 py-0.5 rounded text-[11px] transition-colors"
                  style={{
                    backgroundColor: videoCamera === c.id ? "var(--vs-accent)" : "var(--vs-secondary)",
                    color: videoCamera === c.id ? "#060709" : "var(--vs-text)",
                  }}
                >
                  {c.label}
                </button>
              ))}
            </div>

            {/* Image-to-Video Anchor drop slot */}
            <button
              type="button"
              onClick={() => anchorInputRef.current?.click()}
              className="ms-auto px-2 py-0.5 rounded text-[11px] flex items-center gap-1 border border-dashed"
              style={{ borderColor: "rgba(255,255,255,0.25)", color: "var(--vs-accent)" }}
            >
              <ImageIcon size={12} />
              <span className="truncate max-w-[120px]">{videoAnchorName ?? copy.anchorSlot}</span>
              {videoAnchorName && (
                <X
                  size={10}
                  onClick={(e) => {
                    e.stopPropagation();
                    setVideoAnchorName(null);
                  }}
                />
              )}
            </button>
            <input
              ref={anchorInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void uploadFile(f, true);
              }}
            />
          </div>
        )}

        {/* Attachment & URL Chips */}
        {attachments.length > 0 && (
          <div className="px-3 pt-2.5 flex flex-wrap gap-1.5">
            {attachments.map((att, idx) => (
              <span
                key={idx}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border"
                style={{ backgroundColor: "var(--secondary)", borderColor: "var(--border-hairline)" }}
              >
                {att.kind === "url" ? <LinkSimple size={12} /> : <Paperclip size={12} />}
                <span className="truncate max-w-[200px]">{att.name}</span>
                <button
                  type="button"
                  onClick={() => setAttachments((prev) => prev.filter((_, i) => i !== idx))}
                  className="opacity-60 hover:opacity-100"
                >
                  <X size={11} />
                </button>
              </span>
            ))}
          </div>
        )}

        {/* Textarea */}
        <div className="px-3.5 pt-3 pb-2">
          <textarea
            rows={2}
            value={draftPrompt}
            onChange={(e) => setDraftPrompt(e.target.value)}
            onPaste={handlePaste}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder={placeholder}
            className="w-full bg-transparent outline-none resize-none text-sm leading-relaxed"
            style={{ color: "var(--text)" }}
          />
        </div>

        {/* Bottom Control Row: Far-start Mode Switcher + File Attach + Circular Submit/Stop */}
        <div className="px-3 pb-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <div
              className="flex items-center p-0.5 rounded-full text-xs"
              style={{ backgroundColor: "var(--secondary)" }}
            >
              {modes.map((m) => {
                const Icon = m.icon;
                const active = dockMode === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setDockMode(m.id)}
                    className="px-2.5 py-1 rounded-full font-medium flex items-center gap-1 transition-colors"
                    style={{
                      backgroundColor: active ? "var(--bg)" : "transparent",
                      color: active ? "var(--text)" : "var(--text-muted)",
                    }}
                  >
                    <Icon size={13} weight={active ? "fill" : "regular"} />
                    <span>{m.label}</span>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="h-8 w-8 rounded-full flex items-center justify-center transition-colors hover:opacity-80"
              style={{ backgroundColor: "var(--surface-subtle)", color: "var(--text-muted)" }}
              title="Attach file or image"
            >
              <Paperclip size={15} />
            </button>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              className="hidden"
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                for (const f of files) void uploadFile(f, false);
              }}
            />
          </div>

          {/* Crisp Circular Submit / Stop Button */}
          <button
            type="button"
            onClick={handleSubmit}
            disabled={!streaming && !draftPrompt.trim()}
            className="h-9 w-9 rounded-full flex items-center justify-center transition-opacity disabled:opacity-35"
            style={{
              backgroundColor: dockMode === "video" && !streaming ? "var(--vs-primary)" : "var(--primary)",
              color: dockMode === "video" && !streaming ? "#060709" : "var(--primary-fg)",
            }}
            title={streaming ? "Stop" : "Send"}
          >
            {streaming ? <Stop size={15} weight="fill" /> : <ArrowUp size={16} weight="bold" />}
          </button>
        </div>
      </div>
    </div>
  );
}
