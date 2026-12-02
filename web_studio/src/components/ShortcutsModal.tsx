import * as Dialog from "@radix-ui/react-dialog";
import { X } from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";

export function ShortcutsModal() {
  const { lang, shortcutsOpen, setShortcutsOpen } = useStore();

  const items = [
    { keys: "⌘ N", label: t(lang, "scNewChat") },
    { keys: "⌘ K", label: t(lang, "scSearch") },
    { keys: "⌘ .", label: t(lang, "scStop") },
    { keys: "⌘ ,", label: t(lang, "scSettings") },
    { keys: "⌘ /", label: t(lang, "scShortcuts") },
    { keys: "↑", label: t(lang, "scEditLast") },
  ];

  return (
    <Dialog.Root open={shortcutsOpen} onOpenChange={setShortcutsOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 -translate-x-1/2 -translate-y-1/2 w-[90vw] max-w-[400px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-2xl overflow-hidden focus:outline-none">
          <div className="h-12 px-4 border-b border-[var(--border-hairline)] flex items-center justify-between">
            <Dialog.Title className="text-[14px] font-semibold m-0">{t(lang, "shortcuts")}</Dialog.Title>
            <button
              type="button"
              onClick={() => setShortcutsOpen(false)}
              className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
            >
              <X size={15} />
            </button>
          </div>
          <div className="p-4 space-y-2.5 text-[13px]">
            {items.map((item) => (
              <div key={item.keys} className="flex items-center justify-between">
                <span className="text-[var(--text)]">{item.label}</span>
                <kbd className="font-mono text-[11.5px] px-2 py-0.5 rounded-md bg-[var(--secondary)] border border-[var(--border-hairline)]">
                  {item.keys}
                </kbd>
              </div>
            ))}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
