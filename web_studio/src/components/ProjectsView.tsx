import { useEffect, useState } from "react";
import {
  ChatCircleText,
  CheckCircle,
  FileText,
  FolderPlus,
  MagnifyingGlass,
  Plus,
  ShieldCheck,
  Trash,
  Warning,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, ApiError } from "../lib/api";
import { useStore } from "../store";
import type { ProjectSearchHit } from "../types";

export function ProjectsView() {
  const {
    lang,
    projects,
    activeProjectDetail,
    activeProjectInsights,
    refreshProjects,
    selectProject,
    createProject,
    updateProject,
    deleteProject,
    importProjectPaths,
    deleteProjectFile,
    setActiveProjectId,
    setActiveNav,
  } = useStore();

  const [newName, setNewName] = useState("");
  const [creating, setCreating] = useState(false);
  const [editName, setEditName] = useState("");
  const [editInstructions, setEditInstructions] = useState("");
  const [importPath, setImportPath] = useState("");
  const [importNotice, setImportNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchHits, setSearchHits] = useState<ProjectSearchHit[]>([]);

  useEffect(() => {
    void refreshProjects();
  }, [refreshProjects]);

  useEffect(() => {
    if (activeProjectDetail) {
      setEditName(activeProjectDetail.name);
      setEditInstructions(activeProjectDetail.instructions);
      setSearchHits([]);
      setImportNotice(null);
    }
  }, [activeProjectDetail?.id]);

  const handleCreate = async () => {
    if (!newName.trim()) return;
    await createProject(newName.trim(), "");
    setNewName("");
    setCreating(false);
  };

  const handleImport = async () => {
    if (!activeProjectDetail || !importPath.trim()) return;
    setImportNotice(null);
    try {
      const res = await importProjectPaths(activeProjectDetail.id, [importPath.trim()]);
      setImportPath("");
      setImportNotice({
        ok: true,
        text: `Imported ${res.imported.length} file(s)${res.skipped.length ? `, skipped ${res.skipped.length}` : ""}.`,
      });
    } catch (err) {
      setImportNotice({
        ok: false,
        text: err instanceof ApiError ? err.message : "Could not import path.",
      });
    }
  };

  const handleSearch = async () => {
    if (!activeProjectDetail || !searchQuery.trim()) return;
    const res = await apiJson<{ results: ProjectSearchHit[] }>(
      `/api/projects/${activeProjectDetail.id}/search`,
      { method: "POST", body: JSON.stringify({ query: searchQuery.trim(), k: 5 }) }
    ).catch(() => ({ results: [] }));
    setSearchHits(res.results);
  };

  return (
    <div className="flex-1 flex min-h-0 overflow-hidden bg-[var(--bg)]">
      {/* Left project list */}
      <div className="w-64 shrink-0 border-e border-[var(--border-hairline)] p-4 flex flex-col gap-3 overflow-y-auto">
        <div className="flex items-center justify-between">
          <h2 className="text-[14px] font-semibold m-0">{t(lang, "projects")}</h2>
          <button
            type="button"
            onClick={() => setCreating(!creating)}
            className="h-7 px-2 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1 cursor-pointer"
          >
            <Plus size={13} weight="bold" />
            <span>{t(lang, "newProject")}</span>
          </button>
        </div>

        {creating && (
          <div className="p-2.5 rounded-xl border border-[var(--border-strong)] bg-[var(--surface-elevated)] space-y-2">
            <input
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && void handleCreate()}
              placeholder={t(lang, "projectName")}
              className="w-full h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[13px] focus:outline-none"
            />
            <button
              type="button"
              onClick={() => void handleCreate()}
              className="w-full h-7 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer"
            >
              {t(lang, "create")}
            </button>
          </div>
        )}

        <div className="space-y-1">
          {projects.map((p) => {
            const active = activeProjectDetail?.id === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => void selectProject(p.id)}
                className={`w-full text-start rounded-xl px-3 py-2 transition-colors cursor-pointer ${
                  active
                    ? "bg-[var(--secondary)] text-[var(--text)] font-medium"
                    : "hover:bg-[var(--surface-subtle)] text-[var(--text)]/80"
                }`}
              >
                <div className="text-[13.5px] truncate">{p.name}</div>
                <div className="text-[11.5px] text-[var(--text-muted)] tabular-nums">
                  {p.file_count} {t(lang, "files")}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right detail pane */}
      <div className="flex-1 overflow-y-auto p-6">
        {activeProjectDetail ? (
          <div className="max-w-3xl mx-auto space-y-6">
            <div className="flex items-center justify-between gap-3">
              <input
                type="text"
                value={editName}
                onChange={(e) => setEditName(e.target.value)}
                className="text-[20px] font-semibold bg-transparent focus:outline-none flex-1 min-w-0"
              />
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    setActiveProjectId(activeProjectDetail.id);
                    setActiveNav("chats");
                  }}
                  className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12.5px] font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <ChatCircleText size={14} />
                  <span>{t(lang, "useInChat")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => void updateProject(activeProjectDetail.id, editName, editInstructions)}
                  className="h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12.5px] font-medium hover:bg-[var(--surface-subtle)] cursor-pointer"
                >
                  {t(lang, "save")}
                </button>
                <button
                  type="button"
                  onClick={() => void deleteProject(activeProjectDetail.id)}
                  title={t(lang, "delete")}
                  className="h-8 w-8 flex items-center justify-center rounded-lg border border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                >
                  <Trash size={14} />
                </button>
              </div>
            </div>

            {/* Custom Instructions */}
            <div className="space-y-1.5">
              <label className="text-[12.5px] font-medium text-[var(--text-muted)]">
                {t(lang, "projectInstructions")}
              </label>
              <textarea
                rows={4}
                value={editInstructions}
                onChange={(e) => setEditInstructions(e.target.value)}
                placeholder={t(lang, "projectInstructionsPlaceholder")}
                className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3 text-[13.5px] focus:outline-none focus:border-[var(--border-strong)] bidi-auto"
              />
            </div>

            {/* Import external folder/file */}
            <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
              <div className="flex items-center gap-2 text-[13px] font-medium">
                <FolderPlus size={16} />
                <span>{t(lang, "importFolder")}</span>
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  dir="ltr"
                  value={importPath}
                  onChange={(e) => setImportPath(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && void handleImport()}
                  placeholder={t(lang, "importPathPlaceholder")}
                  className="flex-1 h-9 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-3 text-[13px] font-mono focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void handleImport()}
                  className="h-9 px-4 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[13px] font-medium cursor-pointer"
                >
                  {t(lang, "importBtn")}
                </button>
              </div>
              <div className="flex items-center gap-1.5 text-[11.5px] text-[var(--text-muted)]">
                <ShieldCheck size={14} />
                <span>{t(lang, "importSecurityNote")}</span>
              </div>
              {importNotice && (
                <div
                  className={`text-[12.5px] px-3 py-1.5 rounded-lg ${
                    importNotice.ok
                      ? "bg-[var(--secondary)] text-[var(--text)]"
                      : "bg-red-500/10 text-red-600 dark:text-red-400"
                  }`}
                >
                  {importNotice.text}
                </div>
              )}

              {/* Attached files */}
              {activeProjectDetail.files.length > 0 && (
                <div className="pt-2 space-y-1">
                  {activeProjectDetail.files.map((f) => (
                    <div
                      key={f.id}
                      className="flex items-center justify-between rounded-lg bg-[var(--bg)] border border-[var(--border-hairline)] px-3 py-1.5 text-[12.5px]"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <FileText size={14} className="text-[var(--text-muted)] shrink-0" />
                        <span className="truncate font-medium">{f.name}</span>
                        <span className="text-[11px] text-[var(--text-muted)] tabular-nums">
                          {f.chunks} {t(lang, "chunks")}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => void deleteProjectFile(activeProjectDetail.id, f.id)}
                        className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                      >
                        <Trash size={13} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Hybrid BM25 Search with [1] Citations */}
            <div className="space-y-3">
              <div className="flex gap-2">
                <div className="relative flex-1">
                  <MagnifyingGlass
                    size={15}
                    className="absolute top-1/2 -translate-y-1/2 start-3 text-[var(--text-muted)]"
                  />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && void handleSearch()}
                    placeholder={t(lang, "searchProject")}
                    className="w-full h-9 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-elevated)] ps-9 pe-3 text-[13px] focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => void handleSearch()}
                  className="h-9 px-3.5 rounded-lg border border-[var(--border-strong)] text-[13px] font-medium hover:bg-[var(--surface-subtle)] cursor-pointer"
                >
                  {t(lang, "search")}
                </button>
              </div>

              {searchHits.length > 0 && (
                <div className="space-y-2">
                  {searchHits.map((h) => (
                    <div
                      key={`${h.file}-${h.chunk}`}
                      className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3 text-[12.5px] space-y-1"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-medium">
                          <span className="font-mono me-1.5">[{h.n}]</span>
                          {h.file}
                        </span>
                        <span className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                          {h.score}
                        </span>
                      </div>
                      <p className="text-[var(--text-muted)] m-0 bidi-auto">{h.snippet}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Project Insights & Policy Conflict Check */}
            {activeProjectInsights && (
              <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                <div className="text-[13px] font-semibold">{t(lang, "projectInsights")}</div>
                <div className="grid grid-cols-3 gap-3 tabular-nums">
                  <div className="rounded-xl bg-[var(--bg)] border border-[var(--border-hairline)] p-3">
                    <div className="text-[11px] text-[var(--text-muted)]">{t(lang, "files")}</div>
                    <div className="text-[18px] font-semibold">{activeProjectInsights.files}</div>
                  </div>
                  <div className="rounded-xl bg-[var(--bg)] border border-[var(--border-hairline)] p-3">
                    <div className="text-[11px] text-[var(--text-muted)]">{t(lang, "chunks")}</div>
                    <div className="text-[18px] font-semibold">{activeProjectInsights.chunks}</div>
                  </div>
                  <div className="rounded-xl bg-[var(--bg)] border border-[var(--border-hairline)] p-3">
                    <div className="text-[11px] text-[var(--text-muted)]">KB</div>
                    <div className="text-[18px] font-semibold">
                      {(activeProjectInsights.total_bytes / 1024).toFixed(1)}
                    </div>
                  </div>
                </div>

                <div className="pt-1">
                  <div className="text-[12px] font-medium text-[var(--text-muted)] mb-1.5">
                    {t(lang, "policyConflicts")}
                  </div>
                  {activeProjectInsights.policy_conflicts && activeProjectInsights.policy_conflicts.length > 0 ? (
                    <div className="space-y-1">
                      {activeProjectInsights.policy_conflicts.map((c, i) => (
                        <div
                          key={i}
                          className="flex items-center gap-2 text-[12.5px] text-amber-600 dark:text-amber-400"
                        >
                          <Warning size={14} />
                          <span>
                            Conflicting instructions detected ({c.a} vs {c.b})
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5 text-[12.5px] text-[var(--text-muted)]">
                      <CheckCircle size={14} />
                      <span>{t(lang, "noConflicts")}</span>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="h-full flex items-center justify-center p-6">
            <div className="max-w-sm text-center space-y-4">
              <div className="mx-auto h-11 w-11 rounded-2xl bg-[var(--surface-subtle)] border border-[var(--border-hairline)] flex items-center justify-center text-[var(--text)]">
                <FolderPlus size={20} />
              </div>
              <p className="text-[13.5px] text-[var(--text-muted)] m-0 leading-relaxed">
                {t(lang, "noProjectsYet")}
              </p>
              <button
                type="button"
                onClick={() => setCreating(true)}
                className="h-9 px-4 rounded-xl bg-[var(--primary)] text-[var(--primary-fg)] text-[13px] font-medium inline-flex items-center gap-1.5 hover:opacity-90 transition-opacity cursor-pointer"
              >
                <Plus size={14} weight="bold" />
                <span>{t(lang, "newProject")}</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
