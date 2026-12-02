import { Detective, SidebarSimple } from "@phosphor-icons/react";
import { t } from "../i18n";
import { useStore } from "../store";

export function Header() {
  const {
    lang,
    sidebarOpen,
    setSidebarOpen,
    activeNav,
    activeConversationId,
    conversations,
    messages,
    incognitoMode,
    toggleIncognito,
  } = useStore();

  const activeConv = conversations.find((c) => c.id === activeConversationId);
  const showTitle =
    activeNav === "chats" && (messages.length > 0 || Boolean(activeConv))
      ? incognitoMode
        ? t(lang, "incognito")
        : activeConv?.title ?? ""
      : "";

  return (
    <header
      className="h-12 shrink-0 flex items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg)] select-none"
      style={{
        paddingLeft: sidebarOpen ? "1rem" : "calc(1rem + var(--macos-tl-left))",
        paddingRight: sidebarOpen ? "1rem" : "calc(1rem + var(--macos-tl-right))",
      }}
    >
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          type="button"
          onClick={() => setSidebarOpen(!sidebarOpen)}
          title={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
          className="h-8 w-8 flex items-center justify-center rounded-lg text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] transition-colors cursor-pointer"
        >
          <SidebarSimple size={17} />
        </button>

        {showTitle && (
          <h1 className="text-[13.5px] font-medium truncate bidi-auto text-[var(--text)] m-0">
            {showTitle}
          </h1>
        )}
      </div>

      {/* Subtle Incognito (RAM-Only) toggle ONLY */}
      {activeNav === "chats" && (
        <button
          type="button"
          onClick={toggleIncognito}
          title={t(lang, "incognitoHint")}
          className={`flex items-center gap-1.5 h-7 px-2.5 rounded-full text-[12px] font-medium transition-colors cursor-pointer ${
            incognitoMode
              ? "bg-[var(--primary)] text-[var(--primary-fg)]"
              : "text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)]"
          }`}
        >
          <Detective size={14} weight={incognitoMode ? "fill" : "regular"} />
          <span>{incognitoMode ? t(lang, "incognitoShort") : t(lang, "incognito")}</span>
        </button>
      )}
    </header>
  );
}
