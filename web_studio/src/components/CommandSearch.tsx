import * as Dialog from "@radix-ui/react-dialog";
import { ChatCircleText, FilmStrip, Flask, MagnifyingGlass, Plus } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";

export function CommandSearch() {
  const {
    lang,
    searchOpen,
    setSearchOpen,
    conversations,
    loadConversation,
    newChat,
    openLab,
    setCanvasMode,
  } = useRheniumStore();

  const copy = t(lang);
  const [query, setQuery] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen(!searchOpen);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [searchOpen, setSearchOpen]);

  const q = query.trim().toLowerCase();
  const filteredChats = conversations.filter((c) => !q || c.title.toLowerCase().includes(q));

  return (
    <Dialog.Root open={searchOpen} onOpenChange={setSearchOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]" />
        <Dialog.Content
          className="fixed z-50 top-[18%] start-1/2 -translate-x-1/2 w-[90vw] max-w-[520px] rounded-2xl border shadow-2xl overflow-hidden"
          style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-strong)", color: "var(--text)" }}
        >
          <div className="px-3.5 py-3 border-b flex items-center gap-2" style={{ borderColor: "var(--border-hairline)" }}>
            <MagnifyingGlass size={16} style={{ color: "var(--text-muted)" }} />
            <input
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={copy.searchPlaceholder}
              className="flex-1 bg-transparent outline-none text-sm"
            />
          </div>

          <div className="max-h-[340px] overflow-y-auto p-2 space-y-1 text-xs">
            <button
              type="button"
              onClick={() => {
                newChat();
                setSearchOpen(false);
              }}
              className="w-full text-start px-3 py-2 rounded-lg flex items-center gap-2 hover:bg-[var(--secondary)]"
            >
              <Plus size={14} />
              <span>{copy.newChat}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setCanvasMode("video");
                setSearchOpen(false);
              }}
              className="w-full text-start px-3 py-2 rounded-lg flex items-center gap-2 hover:bg-[var(--secondary)]"
            >
              <FilmStrip size={14} />
              <span>Open {copy.videoStudio}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                openLab("repo-xray");
                setSearchOpen(false);
              }}
              className="w-full text-start px-3 py-2 rounded-lg flex items-center gap-2 hover:bg-[var(--secondary)]"
            >
              <Flask size={14} />
              <span>Run {copy.labRepoXray}</span>
            </button>

            {filteredChats.length > 0 && (
              <div className="pt-2 mt-1 border-t" style={{ borderColor: "var(--border-hairline)" }}>
                <div className="px-3 py-1 text-[10px] font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
                  {copy.chats}
                </div>
                {filteredChats.slice(0, 8).map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => {
                      void loadConversation(c.id);
                      setSearchOpen(false);
                    }}
                    className="w-full text-start px-3 py-2 rounded-lg flex items-center gap-2 hover:bg-[var(--secondary)]"
                  >
                    <ChatCircleText size={14} style={{ color: "var(--text-muted)" }} />
                    <span className="truncate">{c.title}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
