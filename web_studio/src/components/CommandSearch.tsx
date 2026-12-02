import { useMemo, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { ChatCircleText, FolderSimple, MagnifyingGlass, Plus, SlidersHorizontal } from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";

export function CommandSearch() {
  const {
    lang,
    searchOpen,
    setSearchOpen,
    conversations,
    projects,
    selectConversation,
    selectProject,
    setActiveNav,
    newChat,
  } = useStore();

  const [q, setQ] = useState("");

  const filteredChats = useMemo(() => {
    const low = q.trim().toLowerCase();
    return low ? conversations.filter((c) => c.title.toLowerCase().includes(low)) : conversations.slice(0, 6);
  }, [conversations, q]);

  const filteredProjects = useMemo(() => {
    const low = q.trim().toLowerCase();
    return low ? projects.filter((p) => p.name.toLowerCase().includes(low)) : projects.slice(0, 4);
  }, [projects, q]);

  return (
    <Dialog.Root
      open={searchOpen}
      onOpenChange={(o) => {
        setSearchOpen(o);
        if (!o) setQ("");
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]" />
        <Dialog.Content className="fixed left-1/2 top-[18%] z-50 -translate-x-1/2 w-[92vw] max-w-[520px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-2xl overflow-hidden focus:outline-none">
          <Dialog.Title className="sr-only">{t(lang, "search")}</Dialog.Title>
          <div className="flex items-center gap-2.5 px-4 h-12 border-b border-[var(--border-hairline)]">
            <MagnifyingGlass size={16} className="text-[var(--text-muted)]" />
            <input
              autoFocus
              type="text"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder={`${t(lang, "search")}…`}
              className="flex-1 bg-transparent text-[14px] focus:outline-none"
            />
          </div>

          <div className="max-h-[340px] overflow-y-auto p-2 space-y-2 text-[13px]">
            <div className="space-y-0.5">
              <button
                type="button"
                onClick={() => {
                  newChat(false);
                  setSearchOpen(false);
                }}
                className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
              >
                <Plus size={15} />
                <span>{t(lang, "newChat")}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setActiveNav("customize");
                  setSearchOpen(false);
                }}
                className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
              >
                <SlidersHorizontal size={15} />
                <span>{t(lang, "customize")} (/dev)</span>
              </button>
            </div>

            {filteredChats.length > 0 && (
              <div className="pt-1 border-t border-[var(--border-hairline)] space-y-0.5">
                <div className="px-3 py-1 text-[11px] font-medium uppercase text-[var(--text-muted)]">
                  {t(lang, "chats")}
                </div>
                {filteredChats.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => {
                      void selectConversation(c.id);
                      setSearchOpen(false);
                    }}
                    className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
                  >
                    <ChatCircleText size={15} className="text-[var(--text-muted)]" />
                    <span className="truncate bidi-auto">{c.title}</span>
                  </button>
                ))}
              </div>
            )}

            {filteredProjects.length > 0 && (
              <div className="pt-1 border-t border-[var(--border-hairline)] space-y-0.5">
                <div className="px-3 py-1 text-[11px] font-medium uppercase text-[var(--text-muted)]">
                  {t(lang, "projects")}
                </div>
                {filteredProjects.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setActiveNav("projects");
                      void selectProject(p.id);
                      setSearchOpen(false);
                    }}
                    className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg hover:bg-[var(--surface-subtle)] text-start cursor-pointer"
                  >
                    <FolderSimple size={15} className="text-[var(--text-muted)]" />
                    <span className="truncate">{p.name}</span>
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
