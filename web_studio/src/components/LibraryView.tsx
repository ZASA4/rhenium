import { useEffect, useRef, useState } from "react";
import {
  DownloadSimple,
  FilmStrip,
  Image as ImageIcon,
  Play,
  Shuffle,
  Star,
  Trash,
  UploadSimple,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, mediaUrl } from "../lib/api";
import { useStore } from "../store";
import type { MediaItem } from "../types";

export function LibraryView() {
  const {
    lang,
    mediaItems,
    refreshMedia,
    importMediaFile,
    toggleFavoriteMedia,
    deleteMediaItem,
    exportVideo,
    setContextPanel,
    setActiveNav,
  } = useStore();

  const [filter, setFilter] = useState<"all" | "video" | "image" | "favorites">("all");
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void refreshMedia();
  }, [refreshMedia]);

  const filtered = mediaItems.filter((item) => {
    if (filter === "video") return item.kind === "video";
    if (filter === "image") return item.kind === "image";
    if (filter === "favorites") return item.favorite;
    return true;
  });

  const handleOpen = (item: MediaItem) => {
    setActiveNav("chats");
    setContextPanel({ kind: "video", mediaId: item.id });
  };

  const handleExport = async (item: MediaItem) => {
    if (item.kind === "video") {
      const res = await exportVideo(item.id, { resolution: "720p" });
      if (res) {
        const a = document.createElement("a");
        a.href = mediaUrl(res.download_url);
        a.download = res.file_name;
        a.click();
      }
    } else {
      const a = document.createElement("a");
      a.href = mediaUrl(item.url);
      a.download = item.file_name;
      a.click();
    }
  };

  const handleRemix = async (item: MediaItem) => {
    await apiJson("/api/video/remix", {
      method: "POST",
      body: JSON.stringify({ media_id: item.id }),
    }).catch(() => {});
  };

  return (
    <div className="flex-1 overflow-y-auto p-6 bg-[var(--bg)]">
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1.5 rounded-xl bg-[var(--surface-subtle)] p-1">
            {(
              [
                { id: "all", label: t(lang, "allMedia") },
                { id: "video", label: t(lang, "videos") },
                { id: "image", label: t(lang, "images") },
                { id: "favorites", label: t(lang, "favorites") },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`px-3 py-1 rounded-lg text-[12.5px] font-medium transition-colors cursor-pointer ${
                  filter === tab.id
                    ? "bg-[var(--bg)] text-[var(--text)] shadow-xs"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {filtered.length > 0 && (
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="h-8 px-3.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12.5px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <UploadSimple size={14} />
              <span>{t(lang, "importMedia")}</span>
            </button>
          )}
          <input
            ref={fileRef}
            type="file"
            accept="video/mp4,video/quicktime,image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void importMediaFile(file);
              e.target.value = "";
            }}
          />
        </div>

        {filtered.length === 0 ? (
          <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-12 text-center space-y-4">
            <p className="text-[13.5px] text-[var(--text-muted)] m-0 max-w-md mx-auto">
              {t(lang, "noMediaYet")}
            </p>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="h-9 px-4 rounded-xl bg-[var(--primary)] text-[var(--primary-fg)] text-[13px] font-medium inline-flex items-center gap-1.5 hover:opacity-90 transition-opacity cursor-pointer"
            >
              <UploadSimple size={15} />
              <span>{t(lang, "importMedia")}</span>
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {filtered.map((item) => (
              <div
                key={item.id}
                className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] overflow-hidden flex flex-col"
              >
                <div
                  onClick={() => handleOpen(item)}
                  className="relative aspect-video bg-black flex items-center justify-center overflow-hidden cursor-pointer group"
                >
                  {item.kind === "video" ? (
                    <video
                      src={mediaUrl(item.url)}
                      muted
                      playsInline
                      preload="metadata"
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <img
                      src={mediaUrl(item.url)}
                      alt={item.prompt}
                      className="w-full h-full object-cover"
                    />
                  )}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void toggleFavoriteMedia(item.id, !item.favorite);
                    }}
                    className="absolute top-2 end-2 h-7 w-7 rounded-full bg-black/55 text-white flex items-center justify-center cursor-pointer"
                  >
                    <Star size={14} weight={item.favorite ? "fill" : "regular"} />
                  </button>
                  <span className="absolute bottom-2 start-2 rounded-md bg-black/60 text-white px-1.5 py-0.5 text-[10.5px] inline-flex items-center gap-1">
                    {item.kind === "video" ? <FilmStrip size={11} /> : <ImageIcon size={11} />}
                    <span>{item.kind === "video" ? "MP4" : "PNG"}</span>
                    {item.meta.tier_label ? <span className="opacity-75">· {item.meta.tier_label}</span> : null}
                  </span>
                </div>

                <div className="p-3 flex-1 flex flex-col justify-between gap-2.5">
                  <div className="text-[13px] font-medium line-clamp-2 bidi-auto">{item.prompt}</div>

                  {/* Uniform Open, Remix, MP4, Delete actions */}
                  <div className="grid grid-cols-4 gap-1 text-[11.5px]">
                    <button
                      type="button"
                      onClick={() => handleOpen(item)}
                      className="h-7 rounded-md bg-[var(--secondary)] hover:opacity-85 inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Play size={11} weight="fill" />
                      <span>{t(lang, "open")}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleRemix(item)}
                      className="h-7 rounded-md border border-[var(--border-hairline)] hover:bg-[var(--surface-subtle)] inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Shuffle size={11} />
                      <span>{t(lang, "remix")}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExport(item)}
                      className="h-7 rounded-md border border-[var(--border-hairline)] hover:bg-[var(--surface-subtle)] inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <DownloadSimple size={11} />
                      <span>{item.kind === "video" ? "MP4" : "PNG"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void deleteMediaItem(item.id)}
                      className="h-7 rounded-md border border-[var(--border-hairline)] hover:text-red-500 hover:bg-[var(--surface-subtle)] inline-flex items-center justify-center gap-1 cursor-pointer"
                    >
                      <Trash size={11} />
                      <span>{t(lang, "delete")}</span>
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
