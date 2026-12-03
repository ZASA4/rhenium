import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import {
  ArrowsClockwise,
  ChatCircleText,
  Cpu,
  FolderSimple,
  GearSix,
  Images,
  LockKey,
  LockSimple,
  MagnifyingGlass,
  Moon,
  Plus,
  ShieldCheck,
  SlidersHorizontal,
  Sparkle,
  Sun,
  Terminal,
  Translate,
  UserCircle,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";

interface PaletteItem {
  id: string;
  group: string;
  label: string;
  sub?: string;
  badge?: string;
  shortcut?: string;
  keywords: string;
  icon: ReactNode;
  run: () => void;
}

export function CommandSearch() {
  const {
    lang,
    theme,
    searchOpen,
    setSearchOpen,
    conversations,
    projects,
    personalize,
    selectConversation,
    selectProject,
    setActiveNav,
    newChat,
    openSettings,
    toggleTheme,
    toggleLang,
    switchProfile,
    setComposerDraft,
    startOrRefreshLocalModels,
  } = useStore();

  const [q, setQ] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const listRef = useRef<HTMLDivElement>(null);

  const close = () => {
    setSearchOpen(false);
    setQ("");
    setActiveIndex(0);
  };

  const allItems = useMemo<PaletteItem[]>(() => {
    const navGroup = t(lang, "cmdNavigation");
    const quickGroup = t(lang, "cmdQuickActions");
    const profGroup = t(lang, "cmdProfiles");
    const cmdGroup = t(lang, "cmdSlashCommands");
    const chatGroup = t(lang, "chats");
    const projGroup = t(lang, "projects");

    const items: PaletteItem[] = [
      // Direct Navigation
      {
        id: "nav:new-chat",
        group: navGroup,
        label: t(lang, "newChat"),
        shortcut: "⌘N",
        keywords: "new chat conversation محادثة جديدة",
        icon: <Plus size={15} />,
        run: () => {
          newChat(false);
          close();
        },
      },
      {
        id: "nav:private-chat",
        group: navGroup,
        label: t(lang, "privateChatCmd"),
        badge: t(lang, "incognitoShort"),
        keywords: "private chat incognito ephemeral محادثة خاصة",
        icon: <LockSimple size={15} />,
        run: () => {
          newChat(true);
          close();
        },
      },
      {
        id: "nav:projects",
        group: navGroup,
        label: t(lang, "projects"),
        keywords: "projects folders citations المشاريع",
        icon: <FolderSimple size={15} />,
        run: () => {
          setActiveNav("projects");
          close();
        },
      },
      {
        id: "nav:library",
        group: navGroup,
        label: t(lang, "library"),
        keywords: "library media video image vault المكتبة فيديوهات صور",
        icon: <Images size={15} />,
        run: () => {
          setActiveNav("library");
          close();
        },
      },
      {
        id: "nav:customize",
        group: navGroup,
        label: `${t(lang, "customize")} (/dev)`,
        keywords: "customize dev personalizer profile theme font تخصيص نسختي",
        icon: <SlidersHorizontal size={15} />,
        run: () => {
          setActiveNav("customize");
          close();
        },
      },
      // Every Settings Tab
      {
        id: "settings:general",
        group: navGroup,
        label: `${t(lang, "settings")} → ${t(lang, "generalAppearance")}`,
        shortcut: "⌘,",
        keywords: "settings general appearance language shortcuts الإعدادات عام والمظهر",
        icon: <GearSix size={15} />,
        run: () => {
          openSettings("general");
          close();
        },
      },
      {
        id: "settings:models",
        group: navGroup,
        label: `${t(lang, "settings")} → ${t(lang, "localModelsMedia")}`,
        keywords: "settings local models media ollama weights ltx wan flux النماذج والوسائط المحلية",
        icon: <Cpu size={15} />,
        run: () => {
          openSettings("models");
          close();
        },
      },
      {
        id: "settings:skills",
        group: navGroup,
        label: `${t(lang, "settings")} → ${t(lang, "skillsMemory")}`,
        keywords: "settings skills memory instructions المهارات والذاكرة",
        icon: <Sparkle size={15} />,
        run: () => {
          openSettings("skills");
          close();
        },
      },
      {
        id: "settings:privacy",
        group: navGroup,
        label: `${t(lang, "settings")} → ${t(lang, "privacySecurity")}`,
        keywords: "settings privacy security encryption erase aes keychain الخصوصية والأمان",
        icon: <LockKey size={15} />,
        run: () => {
          openSettings("privacy");
          close();
        },
      },
      {
        id: "settings:system",
        group: navGroup,
        label: `${t(lang, "settings")} → ${t(lang, "systemVerification")}`,
        keywords: "settings system verification metal benchmark lut nvme rhen-verify النظام والتحقق",
        icon: <ShieldCheck size={15} />,
        run: () => {
          openSettings("system");
          close();
        },
      },
      // Quick Toggles & Engine Actions
      {
        id: "toggle:theme",
        group: quickGroup,
        label: t(lang, "toggleThemeCmd"),
        badge: theme === "light" ? t(lang, "lightMode") : t(lang, "darkMode"),
        keywords: "toggle theme light dark mode appearance فاتح داكن المظهر",
        icon: theme === "light" ? <Moon size={15} /> : <Sun size={15} />,
        run: () => {
          toggleTheme();
          close();
        },
      },
      {
        id: "toggle:lang",
        group: quickGroup,
        label: t(lang, "toggleLangCmd"),
        badge: lang === "en" ? "EN" : "AR",
        keywords: "language english arabic rtl ltr اللغة عربي انجليزي",
        icon: <Translate size={15} />,
        run: () => {
          toggleLang();
          close();
        },
      },
      {
        id: "engine:refresh-models",
        group: quickGroup,
        label: t(lang, "startRefreshModels"),
        keywords: "refresh start local models ollama serve محرك النماذج تشغيل تحديث",
        icon: <ArrowsClockwise size={15} />,
        run: () => {
          void startOrRefreshLocalModels();
          close();
        },
      },
    ];

    // Named /dev Personal Profiles
    for (const profName of personalize?.profiles ?? ["Default"]) {
      const isCurrent = personalize?.active_profile === profName;
      items.push({
        id: `profile:${profName}`,
        group: profGroup,
        label: profName,
        badge: isCurrent ? "Active" : "/dev",
        keywords: `profile switch personalizer /dev ${profName} ملف شخصي`,
        icon: <UserCircle size={15} />,
        run: () => {
          void switchProfile(profName, false);
          close();
        },
      });
    }

    // User-defined /slash Custom Commands
    for (const cmd of personalize?.profile.commands ?? []) {
      items.push({
        id: `cmd:${cmd.name}`,
        group: cmdGroup,
        label: cmd.name,
        sub: cmd.description || cmd.template,
        keywords: `slash command ${cmd.name} ${cmd.description} ${cmd.template}`,
        icon: <Terminal size={15} />,
        run: () => {
          setActiveNav("chats");
          setComposerDraft(`${cmd.name} `);
          close();
        },
      });
    }

    // Encrypted Conversations
    for (const conv of conversations) {
      items.push({
        id: `chat:${conv.id}`,
        group: chatGroup,
        label: conv.title,
        badge: conv.pinned ? t(lang, "pin") : undefined,
        keywords: `chat conversation ${conv.title}`,
        icon: <ChatCircleText size={15} />,
        run: () => {
          void selectConversation(conv.id);
          close();
        },
      });
    }

    // Projects
    for (const proj of projects) {
      items.push({
        id: `proj:${proj.id}`,
        group: projGroup,
        label: proj.name,
        badge: `${proj.file_count} ${t(lang, "files")}`,
        keywords: `project ${proj.name}`,
        icon: <FolderSimple size={15} />,
        run: () => {
          setActiveNav("projects");
          void selectProject(proj.id);
          close();
        },
      });
    }

    return items;
  }, [
    lang,
    theme,
    conversations,
    projects,
    personalize,
    newChat,
    setActiveNav,
    openSettings,
    toggleTheme,
    toggleLang,
    startOrRefreshLocalModels,
    switchProfile,
    setComposerDraft,
    selectConversation,
    selectProject,
  ]);

  const filtered = useMemo(() => {
    const query = q.trim().toLowerCase();
    if (!query) {
      // Curated concise initial view while still exposing every category
      const byGroup = new Map<string, PaletteItem[]>();
      for (const item of allItems) {
        const arr = byGroup.get(item.group) ?? [];
        if (arr.length < 6) arr.push(item);
        byGroup.set(item.group, arr);
      }
      return Array.from(byGroup.values()).flat();
    }
    const tokens = query.split(/\s+/).filter(Boolean);
    return allItems.filter((item) => {
      const hay = `${item.label} ${item.sub ?? ""} ${item.keywords} ${item.group}`.toLowerCase();
      return tokens.every((tok) => hay.includes(tok));
    });
  }, [allItems, q]);

  useEffect(() => {
    setActiveIndex(0);
  }, [q, searchOpen]);

  useEffect(() => {
    const container = listRef.current;
    if (!container) return;
    const el = container.querySelector<HTMLElement>(`[data-palette-idx="${activeIndex}"]`);
    el?.scrollIntoView({ block: "nearest" });
  }, [activeIndex]);

  // Group filtered items while preserving flat index for keyboard navigation
  const groupedSections = useMemo(() => {
    const sections: { group: string; entries: { item: PaletteItem; flatIndex: number }[] }[] = [];
    const map = new Map<string, { item: PaletteItem; flatIndex: number }[]>();
    filtered.forEach((item, idx) => {
      let bucket = map.get(item.group);
      if (!bucket) {
        bucket = [];
        map.set(item.group, bucket);
        sections.push({ group: item.group, entries: bucket });
      }
      bucket.push({ item, flatIndex: idx });
    });
    return sections;
  }, [filtered]);

  return (
    <Dialog.Root
      open={searchOpen}
      onOpenChange={(o) => {
        if (!o) close();
        else setSearchOpen(true);
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]" />
        <Dialog.Content
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActiveIndex((i) => (filtered.length ? (i + 1) % filtered.length : 0));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActiveIndex((i) => (filtered.length ? (i - 1 + filtered.length) % filtered.length : 0));
            } else if (e.key === "Enter" && filtered[activeIndex]) {
              e.preventDefault();
              filtered[activeIndex].run();
            }
          }}
          className="fixed left-1/2 top-[14%] z-50 -translate-x-1/2 w-[92vw] max-w-[580px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-2xl overflow-hidden focus:outline-none"
        >
          <Dialog.Title className="sr-only">{t(lang, "search")}</Dialog.Title>
          <div className="flex items-center gap-2.5 px-4 h-12 border-b border-[var(--border-hairline)]">
            <MagnifyingGlass size={16} className="text-[var(--text-muted)] shrink-0" />
            <input
              autoFocus
              type="text"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder={t(lang, "cmdPalettePlaceholder")}
              className="flex-1 bg-transparent text-[14px] text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-none bidi-auto"
            />
            <kbd className="rounded border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--text-muted)]">
              ESC
            </kbd>
          </div>

          <div ref={listRef} className="max-h-[420px] overflow-y-auto p-2 pb-3 space-y-2 text-[13px]">
            {groupedSections.length === 0 ? (
              <div className="py-8 text-center text-[13px] text-[var(--text-muted)]">
                {t(lang, "noResults")}
              </div>
            ) : (
              groupedSections.map((sec, sIdx) => (
                <div
                  key={sec.group}
                  className={sIdx > 0 ? "pt-1.5 border-t border-[var(--border-hairline)] space-y-0.5" : "space-y-0.5"}
                >
                  <div className="px-3 py-1 text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                    {sec.group}
                  </div>
                  {sec.entries.map(({ item, flatIndex }) => {
                    const selected = flatIndex === activeIndex;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        data-palette-idx={flatIndex}
                        onMouseEnter={() => setActiveIndex(flatIndex)}
                        onClick={item.run}
                        className={`w-full flex items-center justify-between gap-3 px-3 py-2 rounded-xl text-start transition-colors cursor-pointer ${
                          selected
                            ? "bg-[var(--secondary)] text-[var(--text)] font-medium"
                            : "text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                        }`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <span className="text-[var(--text-muted)] shrink-0">{item.icon}</span>
                          <div className="min-w-0">
                            <div className="truncate bidi-auto">{item.label}</div>
                            {item.sub && (
                              <div className="text-[11.5px] text-[var(--text-muted)] truncate bidi-auto">
                                {item.sub}
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          {item.badge && (
                            <span className="rounded-md bg-[var(--surface-subtle)] border border-[var(--border-hairline)] px-1.5 py-0.5 text-[10.5px] font-mono text-[var(--text-muted)] tabular-nums">
                              {item.badge}
                            </span>
                          )}
                          {item.shortcut && (
                            <kbd className="rounded border border-[var(--border-hairline)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--text-muted)]">
                              {item.shortcut}
                            </kbd>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              ))
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
