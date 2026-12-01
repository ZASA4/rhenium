import { DownloadSimple, FilmStrip, Image as ImageIcon, Play, Repeat, Trash } from "@phosphor-icons/react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";

export function MediaVaultView() {
  const { lang, mediaVault, openVideoInCanvas, remixMedia, deleteMediaItem } = useRheniumStore();
  const copy = t(lang);

  const handleExport = async (mediaId: string) => {
    const res = await fetch("/api/video/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ media_id: mediaId, resolution: "720p" }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.download_url) window.open(data.download_url, "_blank");
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold m-0">{copy.mediaVault}</h2>
            <p className="text-xs m-0 mt-0.5" style={{ color: "var(--text-muted)" }}>
              {mediaVault.length} local assets persisted in `backend/data/media_vault/`
            </p>
          </div>
        </div>

        {mediaVault.length === 0 ? (
          <div
            className="rounded-2xl border p-12 text-center text-sm"
            style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)", color: "var(--text-muted)" }}
          >
            {copy.noMediaYet}
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {mediaVault.map((item) => (
              <div
                key={item.id}
                className="rounded-2xl border overflow-hidden flex flex-col"
                style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
              >
                <div className="relative aspect-video bg-black overflow-hidden">
                  {item.kind === "video" ? (
                    <video
                      src={item.url}
                      muted
                      loop
                      playsInline
                      className="w-full h-full object-cover"
                      onMouseEnter={(e) => void e.currentTarget.play()}
                      onMouseLeave={(e) => e.currentTarget.pause()}
                    />
                  ) : (
                    <img src={item.url} alt={item.prompt} className="w-full h-full object-cover" />
                  )}
                  <span
                    className="absolute top-2 start-2 text-[10px] font-mono px-2 py-0.5 rounded-full bg-black/80 flex items-center gap-1"
                    style={{ color: item.meta.is_neural ? "#BBF246" : "#F59E0B" }}
                  >
                    {item.kind === "video" ? <FilmStrip size={10} /> : <ImageIcon size={10} />}
                    <span>{item.meta.is_neural ? "NEURAL LOCAL" : "PROCEDURAL TEST CLIP"}</span>
                  </span>
                </div>

                <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                  <p dir="auto" className="text-xs m-0 line-clamp-2 bidi-auto">
                    {item.prompt}
                  </p>
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {item.kind === "video" && (
                      <button
                        type="button"
                        onClick={() => openVideoInCanvas(item)}
                        className="px-2.5 py-1 rounded-lg text-xs font-medium flex items-center gap-1"
                        style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
                      >
                        <Play size={11} weight="fill" />
                        <span>{copy.openInCanvas}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => remixMedia(item)}
                      className="px-2.5 py-1 rounded-lg text-xs flex items-center gap-1"
                      style={{ backgroundColor: "var(--secondary)" }}
                    >
                      <Repeat size={11} />
                      <span>{copy.remix}</span>
                    </button>
                    {item.kind === "video" && (
                      <button
                        type="button"
                        onClick={() => void handleExport(item.id)}
                        className="px-2.5 py-1 rounded-lg text-xs flex items-center gap-1"
                        style={{ backgroundColor: "var(--secondary)" }}
                      >
                        <DownloadSimple size={11} />
                        <span>MP4</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => void deleteMediaItem(item.id)}
                      className="ms-auto p-1.5 rounded-lg opacity-60 hover:opacity-100"
                      title={copy.delete}
                    >
                      <Trash size={13} />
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
