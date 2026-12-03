import { LockSimple, SidebarSimple } from "@phosphor-icons/react";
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

  // Sidebar covers physical left in LTR and physical right in RTL.
  // Any exposed window edge in Header receives the physical macOS traffic-light safe inset.
  const touchesPhysicalLeft = !sidebarOpen || lang === "ar";
  const touchesPhysicalRight = !sidebarOpen || lang !== "ar";

  return (
    <header
      className="h-14 pt-2.5 pb-1.5 shrink-0 flex items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg)] select-none"
      style={{
        paddingLeft: touchesPhysicalLeft ? "calc(1rem + var(--macos-tl-left))" : "1rem",
        paddingRight: touchesPhysicalRight ? "calc(1rem + var(--macos-tl-right))" : "1rem",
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

      {/* Private Chat toggle */}
      {activeNav === "chats" && (
        <button
          type="button"
          onClick={toggleIncognito}
          title={t(lang, "incognitoHint")}
          className={`flex items-center gap-1.5 h-7 px-3 rounded-full text-[12px] font-medium transition-colors cursor-pointer ${
            incognitoMode
              ? "bg-[var(--secondary)] text-[var(--text)] border border-[var(--border-strong)]"
              : "text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)]"
          }`}
        >
          <LockSimple size={13.5} weight={incognitoMode ? "fill" : "regular"} />
          <span>{incognitoMode ? t(lang, "incognitoShort") : t(lang, "incognito")}</span>
        </button>
      )}
    </header>
  );
}
