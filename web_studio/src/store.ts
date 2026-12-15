import { create } from "zustand";
import { apiJson, streamGetSSE, streamPostSSE, ApiError } from "./lib/api";
import { claimPlayback, stopAllRegisteredMedia } from "./lib/mediaSessionController";
import type {
  ArtifactItem,
  ChatMessage,
  ComposerMode,
  ContextPanelState,
  ConversationDetail,
  ConversationSummary,
  EffortLevel,
  EngineMetricsResponse,
  ImageModelId,
  Lang,
  LibraryItem,
  MediaItem,
  MemoryItem,
  MessageVariant,
  ModelInfo,
  ModelsResponse,
  NarratorVoiceId,
  NavSection,
  PersonalizeView,
  PrivacyStatus,
  ProjectDetail,
  ProjectInsights,
  ProjectSummary,
  SceneBeat,
  SkillItem,
  TelemetryData,
  ThemeMode,
  VideoAspect,
  VideoCamera,
  VideoExportPreset,
  VideoExportResult,
  VideoJobStatus,
  VideoModelId,
  VideoPreset,
} from "./types";

function extractApiErrorCode(err: unknown): string {
  if (err instanceof ApiError && err.detail && typeof err.detail === "object" && "code" in err.detail) {
    const raw = String((err.detail as { code: unknown }).code ?? "GENERATION_FAILED");
    return raw === "weights_missing" ? "MISSING_WEIGHTS" : raw;
  }
  return "GENERATION_FAILED";
}

function uid(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
}

function applyProfileToDom(view: PersonalizeView | null, theme: ThemeMode, lang: Lang) {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.dataset.theme = theme;
  root.lang = lang;
  root.dir = lang === "ar" ? "rtl" : "ltr";

  if (!view) return;
  const p = view.profile;
  root.dataset.density = p.density;
  root.dataset.fontPairing = p.font_pairing;
  root.style.setProperty("--reading-width", `${p.reading_width_px}px`);
  root.style.setProperty("--font-scale", String(p.font_scale));
  const preset = view.accent_presets[p.accent];
  if (preset) {
    root.style.setProperty("--user-accent", theme === "dark" ? preset.dark : preset.light);
  }
}

export interface CustomizeTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  isError?: boolean;
  changes?: { field: string; before: unknown; after: unknown }[];
}

interface DownloadProgress {
  percent: number | null;
  bytes: number;
  totalBytes: number;
  downloadedMb?: number;
  totalMb?: number | null;
  speedMbps?: number | null;
  file?: string;
  error?: string;
}

interface RheniumStore {
  // Core UI state
  theme: ThemeMode;
  lang: Lang;
  sidebarOpen: boolean;
  activeNav: NavSection;
  settingsOpen: boolean;
  settingsTab: string;
  searchOpen: boolean;
  shortcutsOpen: boolean;
  contextPanel: ContextPanelState;
  videoPreset: VideoPreset;

  // Chat state
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  messages: ChatMessage[];
  incognitoMode: boolean;
  composerMode: ComposerMode;
  effort: EffortLevel;
  citedMode: boolean;
  webSearchMode: boolean;
  activeProjectId: string | null;
  selectedModelId: string;
  quotedText: string;
  composerDraft: string;
  isStreaming: boolean;
  streamAbort: AbortController | null;

  // Video composer options
  videoModelId: VideoModelId;
  imageModelId: ImageModelId;
  videoVoiceId: NarratorVoiceId;
  lastMediaPrompt: string;
  videoAspect: VideoAspect;
  videoCamera: VideoCamera;
  videoDuration: number;
  videoSeedLock: boolean;
  videoSeed: number;
  videoSceneBeats: SceneBeat[];
  videoJobStatus: VideoJobStatus | null;

  // Single-Owner Media Playback FSM
  activeVideoItem: LibraryItem | null;
  activeImageItem: LibraryItem | null;
  activePlaybackToken: number;

  // Models & Media
  modelsInfo: ModelsResponse | null;
  startingModels: boolean;
  modelStatusNote: string | null;
  mediaItems: MediaItem[];
  downloads: Record<string, DownloadProgress>;
  ollamaPulls: Record<string, { status: string; percent: number | null; downloadedMb?: number; totalMb?: number | null; speedMbps?: number | null; error?: string }>;

  // Personalizer (/dev)
  personalize: PersonalizeView | null;
  customizeHistory: CustomizeTurn[];
  customizeBusy: boolean;

  // Projects
  projects: ProjectSummary[];
  activeProjectDetail: ProjectDetail | null;
  activeProjectInsights: ProjectInsights | null;

  // Settings data
  skills: SkillItem[];
  memories: MemoryItem[];
  privacyStatus: PrivacyStatus | null;
  telemetry: TelemetryData | null;
  engineMetrics: EngineMetricsResponse | null;

  // Actions
  bootstrap: () => Promise<void>;
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  setLang: (lang: Lang) => void;
  toggleLang: () => void;
  setSidebarOpen: (open: boolean) => void;
  setActiveNav: (nav: NavSection) => void;
  openSettings: (tab?: string) => void;
  closeSettings: () => void;
  setSearchOpen: (open: boolean) => void;
  setShortcutsOpen: (open: boolean) => void;
  setContextPanel: (panel: ContextPanelState) => void;
  setVideoPreset: (preset: VideoPreset) => void;

  // Chat actions
  newChat: (incognito?: boolean) => void;
  toggleIncognito: () => void;
  selectConversation: (id: string) => Promise<void>;
  deleteConversation: (id: string) => Promise<void>;
  togglePinConversation: (id: string) => Promise<void>;
  setComposerMode: (mode: ComposerMode) => void;
  setEffort: (effort: EffortLevel) => void;
  setCitedMode: (v: boolean) => void;
  setWebSearchMode: (v: boolean) => void;
  setImageModelId: (id: ImageModelId) => void;
  setActiveProjectId: (id: string | null) => void;
  setSelectedModelId: (id: string) => void;
  setQuotedText: (text: string) => void;
  setComposerDraft: (text: string) => void;
  setVideoOptions: (
    opts: Partial<{
      modelId: VideoModelId;
      voiceId: NarratorVoiceId;
      aspect: VideoAspect;
      camera: VideoCamera;
      duration: number;
      seedLock: boolean;
      seed: number;
      sceneBeats: SceneBeat[];
    }>
  ) => void;
  selectVideoStudioItem: (item: LibraryItem | null) => void;
  selectImageStudioItem: (item: LibraryItem | null) => void;
  stopAllMedia: () => void;
  freeSystemRam: (evictOllamaOnly?: boolean) => Promise<void>;
  cancelVideoJob: () => Promise<void>;
  generateInstantVideo: (promptOverride?: string) => Promise<void>;
  bootstrapAndGenerateVideo: (promptOverride?: string) => Promise<void>;
  sendMessage: (prompt: string, attachments?: { name: string; file_name?: string; staged_id?: string; url: string; contentType?: string }[]) => Promise<void>;
  downloadMediaDirect: (
    messageId: string,
    url: string,
    formatId: string,
    label?: string,
    useSafariCookies?: boolean
  ) => Promise<void>;
  clearMessageSavedMedia: (messageId: string) => void;
  stopStreaming: () => void;
  pauseAndSteer: (messageId: string) => void;
  continueFromThoughtMap: (messageId: string, editedSteps: string[], constraints: string[]) => Promise<void>;
  regenerateMessage: (messageId: string, overrideModelId?: string) => Promise<void>;
  editAndResendUserMessage: (userMessageId: string, newContent: string) => Promise<void>;
  selectMessageVariant: (messageId: string, index: number) => void;
  openArtifact: (artifact: ArtifactItem) => void;
  continueMediaInChat: (item: MediaItem) => Promise<void>;

  // Media & Model Hub actions
  pullOllamaModel: (tag: string) => Promise<void>;
  cancelOllamaPull: (tag: string) => Promise<void>;
  deleteOllamaModel: (tag: string) => Promise<void>;
  refreshMedia: () => Promise<void>;
  refreshTelemetry: () => Promise<void>;
  refreshModels: () => Promise<void>;
  startOrRefreshLocalModels: () => Promise<void>;
  importMediaFile: (file: File) => Promise<MediaItem | null>;
  toggleFavoriteMedia: (id: string, fav: boolean) => Promise<void>;
  deleteMediaItem: (id: string) => Promise<void>;
  exportVideo: (
    id: string,
    opts?: { resolution?: "480p" | "720p" | "1080p"; preset?: VideoExportPreset | null; fps?: number }
  ) => Promise<VideoExportResult | null>;
  startWeightDownload: (modelId: string) => Promise<void>;
  cancelWeightDownload: (modelId: string) => Promise<void>;
  removeWeights: (modelId: string) => Promise<void>;

  // Personalizer actions
  refreshPersonalize: () => Promise<void>;
  sendCustomizeDirective: (message: string) => Promise<void>;
  switchProfile: (name: string, create?: boolean) => Promise<void>;
  undoPersonalize: () => Promise<void>;
  resetPersonalize: () => Promise<void>;

  // Projects actions
  refreshProjects: () => Promise<void>;
  selectProject: (id: string) => Promise<void>;
  createProject: (name: string, instructions: string) => Promise<ProjectDetail | null>;
  updateProject: (id: string, name: string, instructions: string) => Promise<void>;
  deleteProject: (id: string) => Promise<void>;
  importProjectPaths: (id: string, paths: string[]) => Promise<{ imported: { id: string; name: string; chunks: number }[]; skipped: { name: string; reason: string }[] }>;
  deleteProjectFile: (pid: string, fid: string) => Promise<void>;

  // Skills, Memory, Privacy, System
  refreshSettingsData: () => Promise<void>;
  saveSkill: (name: string, instruction: string, id?: string, enabled?: boolean) => Promise<void>;
  deleteSkill: (id: string) => Promise<void>;
  addMemory: (content: string) => Promise<void>;
  deleteMemory: (id: string) => Promise<void>;
}

export const useStore = create<RheniumStore>((set, get) => ({
  theme: "light",
  lang: "en",
  sidebarOpen: true,
  activeNav: "chats",
  settingsOpen: false,
  settingsTab: "general",
  searchOpen: false,
  shortcutsOpen: false,
  contextPanel: null,
  videoPreset: 1,

  conversations: [],
  activeConversationId: null,
  messages: [],
  incognitoMode: false,
  composerMode: "chat",
  effort: "medium",
  citedMode: false,
  webSearchMode: false,
  activeProjectId: null,
  selectedModelId: "rhenium:auto",
  quotedText: "",
  composerDraft: "",
  isStreaming: false,
  streamAbort: null,

  videoModelId: "rhenium-cinema-stack",
  imageModelId: "z-image-turbo-mflux-4bit",
  videoVoiceId: "ar-SA-HamedNeural",
  lastMediaPrompt: "",
  videoAspect: "16:9",
  videoCamera: "static",
  videoDuration: 30,
  videoSeedLock: false,
  videoSeed: 4242,
  videoSceneBeats: [],
  videoJobStatus: null,

  activeVideoItem: null,
  activeImageItem: null,
  activePlaybackToken: 1,

  modelsInfo: null,
  startingModels: false,
  modelStatusNote: null,
  mediaItems: [],
  downloads: {},
  ollamaPulls: {},

  personalize: null,
  customizeHistory: [],
  customizeBusy: false,

  projects: [],
  activeProjectDetail: null,
  activeProjectInsights: null,

  skills: [],
  memories: [],
  privacyStatus: null,
  telemetry: null,
  engineMetrics: null,

  bootstrap: async () => {
    try {
      const [modelsRes, convRes, mediaRes, persRes, projRes, prefsRes] = await Promise.all([
        apiJson<ModelsResponse>("/api/models").catch(() => null),
        apiJson<{ conversations: ConversationSummary[] }>("/api/conversations").catch(() => ({ conversations: [] })),
        apiJson<{ items: MediaItem[] }>("/api/media/vault").catch(() => ({ items: [] })),
        apiJson<PersonalizeView>("/api/personalize/profile").catch(() => null),
        apiJson<{ projects: ProjectSummary[] }>("/api/projects").catch(() => ({ projects: [] })),
        apiJson<{ prefs: Record<string, unknown> }>("/api/prefs").catch(() => ({ prefs: {} })),
      ]);

      const prefs = (prefsRes.prefs ?? {}) as Record<string, unknown>;
      const savedLang: Lang = prefs.lang === "ar" ? "ar" : "en";
      let savedTheme: ThemeMode = prefs.theme === "dark" ? "dark" : "light";
      if (persRes?.profile.theme_schedule === "dark") savedTheme = "dark";
      if (persRes?.profile.theme_schedule === "light" && !prefs.theme) savedTheme = "light";

      const liveChat = modelsRes?.chat_models.filter((m) => m.status === "live") ?? [];
      const autoModel = liveChat.find((m) => m.id === "rhenium:auto")?.id ?? liveChat[0]?.id ?? "rhenium:auto";

      set({
        modelsInfo: modelsRes,
        selectedModelId: autoModel,
        conversations: convRes.conversations,
        mediaItems: mediaRes.items,
        personalize: persRes,
        projects: projRes.projects,
        lang: savedLang,
        theme: savedTheme,
        effort: persRes?.profile.default_effort ?? "medium",
      });
      applyProfileToDom(persRes, savedTheme, savedLang);
    } catch {
      applyProfileToDom(null, "light", "en");
    }
  },

  setTheme: (theme) => {
    set({ theme });
    applyProfileToDom(get().personalize, theme, get().lang);
    apiJson("/api/prefs", { method: "PUT", body: JSON.stringify({ theme }) }).catch(() => {});
  },

  toggleTheme: () => {
    get().setTheme(get().theme === "light" ? "dark" : "light");
  },

  setLang: (lang) => {
    set({ lang });
    applyProfileToDom(get().personalize, get().theme, lang);
    apiJson("/api/prefs", { method: "PUT", body: JSON.stringify({ lang }) }).catch(() => {});
  },

  toggleLang: () => {
    get().setLang(get().lang === "en" ? "ar" : "en");
  },

  setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),
  setActiveNav: (activeNav) => {
    claimPlayback(null);
    set((s) => ({ activeNav, activePlaybackToken: s.activePlaybackToken + 1 }));
    if (activeNav === "projects") void get().refreshProjects();
    if (activeNav === "library") void get().refreshMedia();
    if (activeNav === "customize") void get().refreshPersonalize();
  },

  openSettings: (tab = "general") => {
    set({ settingsOpen: true, settingsTab: tab });
    void get().refreshSettingsData();
  },
  closeSettings: () => set({ settingsOpen: false }),
  setSearchOpen: (searchOpen) => set({ searchOpen }),
  setShortcutsOpen: (shortcutsOpen) => set({ shortcutsOpen }),
  setContextPanel: (contextPanel) => {
    const prev = get().contextPanel;
    if (!contextPanel || contextPanel.kind !== "video" || prev?.kind !== contextPanel.kind) {
      claimPlayback(null);
    }
    const nextMediaId = contextPanel?.kind === "video" ? contextPanel.mediaId : undefined;
    const matched = nextMediaId ? get().mediaItems.find((m) => m.id === nextMediaId) ?? null : null;
    set((s) => ({
      contextPanel,
      activePlaybackToken: s.activePlaybackToken + 1,
      activeVideoItem: matched && matched.kind === "video" ? matched : s.activeVideoItem,
      activeImageItem: matched && matched.kind === "image" ? matched : s.activeImageItem,
    }));
  },
  setVideoPreset: (videoPreset) => {
    set({ videoPreset });
    if (typeof document !== "undefined") {
      document.documentElement.dataset.videoPreset = String(videoPreset);
    }
  },

  newChat: (incognito) => {
    get().stopStreaming();
    claimPlayback(null);
    const prevId = get().activeConversationId;
    if (prevId && prevId.startsWith("tmp_")) {
      apiJson(`/api/conversations/${prevId}`, { method: "DELETE" }).catch(() => {});
    }
    set((s) => ({
      activeNav: "chats",
      activeConversationId: null,
      messages: [],
      quotedText: "",
      contextPanel: null,
      incognitoMode: incognito ?? false,
      activePlaybackToken: s.activePlaybackToken + 1,
    }));
  },

  toggleIncognito: () => {
    const next = !get().incognitoMode;
    get().newChat(next);
  },

  selectConversation: async (id) => {
    get().stopStreaming();
    claimPlayback(null);
    try {
      const detail = await apiJson<ConversationDetail>(`/api/conversations/${id}`);
      set((s) => ({
        activeNav: "chats",
        activeConversationId: detail.id,
        messages: detail.tree?.messages ?? [],
        activeProjectId: detail.tree?.projectId ?? null,
        incognitoMode: Boolean(detail.incognito),
        contextPanel: null,
        activePlaybackToken: s.activePlaybackToken + 1,
      }));
    } catch {
      // ignore missing
    }
  },

  deleteConversation: async (id) => {
    await apiJson(`/api/conversations/${id}`, { method: "DELETE" }).catch(() => {});
    const remaining = get().conversations.filter((c) => c.id !== id);
    if (get().activeConversationId === id) {
      set({ conversations: remaining, activeConversationId: null, messages: [], contextPanel: null });
    } else {
      set({ conversations: remaining });
    }
  },

  togglePinConversation: async (id) => {
    const target = get().conversations.find((c) => c.id === id);
    if (!target) return;
    const detail = await apiJson<ConversationDetail>(`/api/conversations/${id}`).catch(() => null);
    if (!detail) return;
    await apiJson(`/api/conversations/${id}`, {
      method: "PUT",
      body: JSON.stringify({ title: detail.title, pinned: !detail.pinned, tree: detail.tree }),
    });
    const convRes = await apiJson<{ conversations: ConversationSummary[] }>("/api/conversations");
    set({ conversations: convRes.conversations });
  },

  setComposerMode: (composerMode) => {
    claimPlayback(null);
    set((s) => ({
      composerMode,
      activePlaybackToken: s.activePlaybackToken + 1,
      videoJobStatus: s.composerMode !== composerMode ? null : s.videoJobStatus,
    }));
    if (composerMode === "image" || composerMode === "video") {
      apiJson<{ telemetry?: TelemetryData }>("/api/system/free-ram", {
        method: "POST",
        body: JSON.stringify({ evict_ollama_only: true }),
      })
        .then((res) => {
          if (res?.telemetry) set({ telemetry: res.telemetry });
        })
        .catch(() => {});
    }
  },
  setEffort: (effort) => set({ effort }),
  setCitedMode: (citedMode) => set({ citedMode }),
  setWebSearchMode: (webSearchMode) => set({ webSearchMode }),
  setImageModelId: (imageModelId) => set({ imageModelId }),
  setActiveProjectId: (activeProjectId) => set({ activeProjectId }),
  setSelectedModelId: (selectedModelId) => set({ selectedModelId }),
  setQuotedText: (quotedText) => set({ quotedText }),
  setComposerDraft: (composerDraft) => set({ composerDraft }),
  setVideoOptions: (opts) =>
    set((s) => ({
      videoModelId: opts.modelId ?? s.videoModelId,
      videoVoiceId: opts.voiceId ?? s.videoVoiceId,
      videoAspect: opts.aspect ?? s.videoAspect,
      videoCamera: opts.camera ?? s.videoCamera,
      videoDuration: opts.duration ?? s.videoDuration,
      videoSeedLock: opts.seedLock ?? s.videoSeedLock,
      videoSeed: opts.seed ?? s.videoSeed,
      videoSceneBeats: opts.sceneBeats !== undefined ? opts.sceneBeats : s.videoSceneBeats,
    })),
  selectVideoStudioItem: (item) => {
    claimPlayback(null);
    set((s) => ({ activeVideoItem: item, activePlaybackToken: s.activePlaybackToken + 1 }));
  },
  selectImageStudioItem: (item) => {
    claimPlayback(null);
    set((s) => ({ activeImageItem: item, activePlaybackToken: s.activePlaybackToken + 1 }));
  },
  stopAllMedia: () => {
    stopAllRegisteredMedia();
    set((s) => ({ activePlaybackToken: s.activePlaybackToken + 1 }));
  },
  freeSystemRam: async (evictOllamaOnly = false) => {
    const res = await apiJson<{ telemetry?: TelemetryData }>("/api/system/free-ram", {
      method: "POST",
      body: JSON.stringify({ evict_ollama_only: evictOllamaOnly }),
    }).catch(() => null);
    if (res?.telemetry) {
      set({ telemetry: res.telemetry });
    } else {
      await get().refreshTelemetry();
    }
  },

  stopStreaming: () => {
    const abort = get().streamAbort;
    if (abort) abort.abort();
    set((s) => ({
      isStreaming: false,
      streamAbort: null,
      messages: s.messages.map((m) => (m.isStreaming ? { ...m, isStreaming: false, isThinking: false } : m)),
    }));
  },

  pauseAndSteer: (messageId) => {
    get().stopStreaming();
    set({ contextPanel: { kind: "thought", messageId } });
  },

  selectMessageVariant: (messageId, index) => {
    set((s) => ({
      messages: s.messages.map((m) => {
        if (m.id !== messageId || !m.variants || index < 0 || index >= m.variants.length) return m;
        return { ...m, activeVariant: index, content: m.variants[index].content };
      }),
    }));
  },

  openArtifact: (artifact) => {
    set({ contextPanel: { kind: "artifact", artifact } });
  },

  continueMediaInChat: async (item) => {
    if (item.conversation_id) {
      await get().selectConversation(item.conversation_id);
      set({
        activeNav: "chats",
        composerMode: item.kind === "video" ? "video" : item.kind === "image" ? "image" : "chat",
        activeVideoItem: item.kind === "video" ? item : get().activeVideoItem,
        activeImageItem: item.kind === "image" ? item : get().activeImageItem,
        contextPanel: { kind: "video", mediaId: item.id },
      });
      return;
    }
    set({
      activeNav: "chats",
      composerMode: item.kind === "video" ? "video" : item.kind === "image" ? "image" : "chat",
      composerDraft: item.user_prompt || item.prompt || "",
      contextPanel: { kind: "video", mediaId: item.id },
    });
  },

  cancelVideoJob: async () => {
    const jobId = get().videoJobStatus?.jobId;
    claimPlayback(null);
    if (jobId) {
      await apiJson(`/api/video/cancel/${jobId}`, { method: "POST" }).catch(() => {});
    }
    set((s) => ({
      videoJobStatus: null,
      activeVideoItem: s.composerMode === "video" ? null : s.activeVideoItem,
      activeImageItem: s.composerMode === "image" ? null : s.activeImageItem,
      activePlaybackToken: s.activePlaybackToken + 1,
    }));
  },

  generateInstantVideo: async (promptOverride) => {
    const p = (promptOverride || get().lastMediaPrompt || get().composerDraft || "Cinematic scene").trim();
    set({ videoModelId: "rhenium-cinema-stack", videoJobStatus: null });
    const prevMode = get().composerMode;
    set({ composerMode: "video" });
    await get().sendMessage(p);
    if (prevMode !== "video") set({ composerMode: prevMode });
  },

  bootstrapAndGenerateVideo: async (promptOverride) => {
    const state = get();
    const p = (promptOverride || state.lastMediaPrompt || state.composerDraft || "Cinematic scene").trim();
    claimPlayback(null);
    set((s) => ({
      activeVideoItem: s.composerMode === "video" ? null : s.activeVideoItem,
      activeImageItem: s.composerMode === "image" ? null : s.activeImageItem,
      activePlaybackToken: s.activePlaybackToken + 1,
    }));
    try {
      const job = await apiJson<{
        job_id: string;
        segment_count?: number;
        plan_label?: string;
        prompt_contract?: { era_classification?: string; era_tag?: string };
        grounded_entities?: string[];
      }>("/api/video/generate", {
        method: "POST",
        body: JSON.stringify({
          prompt: p,
          model_id: state.videoModelId,
          aspect: state.videoAspect,
          camera: state.videoCamera,
          voice_id: state.videoVoiceId,
          seed: state.videoSeedLock ? state.videoSeed : null,
          seed_lock: state.videoSeedLock,
          duration_sec: state.videoDuration,
          conversation_id: state.activeConversationId,
          auto_bootstrap: true,
        }),
      });
      const directorContract = job.prompt_contract?.era_classification
        ? {
            era_classification: String(job.prompt_contract.era_classification),
            era_tag: job.prompt_contract.era_tag ? String(job.prompt_contract.era_tag) : undefined,
            grounded_entities: job.grounded_entities ?? [],
          }
        : undefined;
      set({
        videoJobStatus: {
          jobId: job.job_id,
          progress: 5,
          stage: "Bootstrapping weights…",
          stageKey: "grounding",
          segmentCount: job.segment_count,
          planLabel: job.plan_label,
          directorContract,
        },
        contextPanel: { kind: "video", jobId: job.job_id },
      });
      await streamGetSSE(`/api/video/stream/${job.job_id}`, {
        onEvent: (ev, data) => {
          if (ev === "progress") {
            set((s) => ({
              videoJobStatus: {
                jobId: job.job_id,
                progress: Number(data.progress ?? 0),
                stage: String(data.stage ?? ""),
                stageKey: data.stage_key ? String(data.stage_key) : s.videoJobStatus?.stageKey,
                elapsedSec: data.elapsed_s != null ? Number(data.elapsed_s) : s.videoJobStatus?.elapsedSec,
                etaSec: data.eta_s != null ? Number(data.eta_s) : s.videoJobStatus?.etaSec,
                memoryUsedGb: data.memory_used_gb != null ? Number(data.memory_used_gb) : s.videoJobStatus?.memoryUsedGb,
                memoryTotalGb: data.memory_total_gb != null ? Number(data.memory_total_gb) : s.videoJobStatus?.memoryTotalGb,
                thermalLevel: data.thermal_level ? String(data.thermal_level) : s.videoJobStatus?.thermalLevel,
                directorContract: s.videoJobStatus?.directorContract,
                segmentCount: s.videoJobStatus?.segmentCount,
                planLabel: s.videoJobStatus?.planLabel,
              },
            }));
          } else if (ev === "done" && data.media) {
            const med = data.media as MediaItem;
            claimPlayback(null);
            set((s) => ({
              videoJobStatus: null,
              mediaItems: [med, ...s.mediaItems],
              activeVideoItem: med.kind === "video" ? med : s.activeVideoItem,
              activeImageItem: med.kind === "image" ? med : s.activeImageItem,
              activePlaybackToken: s.activePlaybackToken + 1,
              contextPanel: { kind: "video", mediaId: med.id },
            }));
          } else if (ev === "error") {
            claimPlayback(null);
            set((s) => ({
              activeVideoItem: s.composerMode === "video" ? null : s.activeVideoItem,
              activeImageItem: s.composerMode === "image" ? null : s.activeImageItem,
              videoJobStatus: {
                jobId: job.job_id,
                progress: 0,
                stage: "",
                errorCode: String(data.code ?? "GENERATION_FAILED"),
                error: String(data.message ?? "Bootstrap failed."),
              },
            }));
          }
        },
      });
    } catch (err) {
      claimPlayback(null);
      set((s) => ({
        activeVideoItem: s.composerMode === "video" ? null : s.activeVideoItem,
        activeImageItem: s.composerMode === "image" ? null : s.activeImageItem,
        videoJobStatus: {
          jobId: "",
          progress: 0,
          stage: "",
          errorCode: extractApiErrorCode(err),
          error: err instanceof ApiError ? err.message : "Bootstrap failed.",
        },
      }));
    }
  },

  sendMessage: async (rawPrompt, attachments = []) => {
    const prompt = rawPrompt.trim();
    if (!prompt) return;

    // Intercept /dev shortcut to open Customize directly
    if (prompt === "/dev" || prompt.startsWith("/dev ")) {
      const rest = prompt.slice(4).trim();
      set({ activeNav: "customize", composerDraft: "" });
      if (rest) {
        await get().sendCustomizeDirective(rest);
      }
      return;
    }

    const state = get();
    const quoted = state.quotedText.trim();
    const fullPrompt = quoted ? `> ${quoted}\n\n${prompt}` : prompt;

    // Video or Image generation mode
    if (state.composerMode === "video" || state.composerMode === "image") {
      claimPlayback(null);
      set((s) => ({
        composerDraft: "",
        quotedText: "",
        lastMediaPrompt: fullPrompt,
        activeVideoItem: state.composerMode === "video" ? null : s.activeVideoItem,
        activeImageItem: state.composerMode === "image" ? null : s.activeImageItem,
        activePlaybackToken: s.activePlaybackToken + 1,
      }));
      const endpoint = state.composerMode === "video" ? "/api/video/generate" : "/api/image/generate";
      const imageAttachment = attachments.find(
        (a) => a.contentType?.startsWith("image/") || /\.(png|jpe?g|webp)$/i.test(a.name)
      );
      const refFileName = imageAttachment?.file_name || (imageAttachment?.url ? imageAttachment.url.split("/").pop() : undefined);
      const activeBeats =
        state.videoDuration >= 15 && state.videoSceneBeats.length > 0
          ? state.videoSceneBeats.map((b) => ({
              start_sec: b.start_sec,
              end_sec: b.end_sec,
              prompt: b.prompt,
              camera: b.camera,
            }))
          : null;
      const payload =
        state.composerMode === "video"
          ? {
              prompt: fullPrompt,
              model_id: state.videoModelId,
              aspect: state.videoAspect,
              camera: state.videoCamera,
              voice_id: state.videoVoiceId,
              start_frame: refFileName ?? null,
              seed: state.videoSeedLock ? state.videoSeed : null,
              seed_lock: state.videoSeedLock,
              duration_sec: state.videoDuration,
              scene_beats: activeBeats,
              conversation_id: state.activeConversationId,
              auto_bootstrap: true,
            }
          : {
              prompt: fullPrompt,
              model_id: refFileName && state.imageModelId === "instruct-pix2pix-local" ? "instruct-pix2pix-local" : state.imageModelId,
              aspect: state.videoAspect,
              seed: state.videoSeedLock ? state.videoSeed : null,
              seed_lock: state.videoSeedLock,
              reference_image: refFileName ?? null,
              auto_bootstrap: true,
              conversation_id: state.activeConversationId,
            };
      try {
        const job = await apiJson<{
          job_id: string;
          conversation_id?: string;
          segment_count?: number;
          plan_label?: string;
          prompt_contract?: { era_classification?: string; era_tag?: string };
          grounded_entities?: string[];
        }>(endpoint, {
          method: "POST",
          body: JSON.stringify(payload),
        });
        const jobCid = job.conversation_id || state.activeConversationId;
        const directorContract = job.prompt_contract?.era_classification
          ? {
              era_classification: String(job.prompt_contract.era_classification),
              era_tag: job.prompt_contract.era_tag ? String(job.prompt_contract.era_tag) : undefined,
              grounded_entities: job.grounded_entities ?? [],
            }
          : undefined;
        set({
          activeConversationId: jobCid ?? null,
          videoJobStatus: {
            jobId: job.job_id,
            progress: 5,
            stage:
              state.composerMode === "video" && job.plan_label
                ? `Starting (${job.plan_label})…`
                : state.composerMode === "image"
                ? "Preparing Neural Image Studio…"
                : "Starting…",
            stageKey: "grounding",
            directorContract,
            segmentCount: state.composerMode === "video" ? job.segment_count : undefined,
            planLabel: state.composerMode === "video" ? job.plan_label : undefined,
          },
          contextPanel: { kind: "video", jobId: job.job_id },
        });
        await streamGetSSE(`/api/video/stream/${job.job_id}`, {
          onEvent: (ev, data) => {
            if (ev === "progress") {
              set((s) => {
                const prevThumbs = s.videoJobStatus?.shotThumbnails ?? [];
                const nextThumb = typeof data.thumbnail_b64 === "string" && data.thumbnail_b64
                  ? [...prevThumbs, `data:image/jpeg;base64,${data.thumbnail_b64}`].slice(-8)
                  : prevThumbs;
                return {
                  videoJobStatus: {
                    jobId: job.job_id,
                    progress: Number(data.progress ?? 0),
                    stage: String(data.stage ?? ""),
                    stageKey: data.stage_key ? String(data.stage_key) : s.videoJobStatus?.stageKey,
                    elapsedSec: data.elapsed_s != null ? Number(data.elapsed_s) : s.videoJobStatus?.elapsedSec,
                    etaSec: data.eta_s != null ? Number(data.eta_s) : s.videoJobStatus?.etaSec,
                    memoryUsedGb: data.memory_used_gb != null ? Number(data.memory_used_gb) : s.videoJobStatus?.memoryUsedGb,
                    memoryTotalGb: data.memory_total_gb != null ? Number(data.memory_total_gb) : s.videoJobStatus?.memoryTotalGb,
                    thermalLevel: data.thermal_level ? String(data.thermal_level) : s.videoJobStatus?.thermalLevel,
                    directorContract: s.videoJobStatus?.directorContract,
                    shotThumbnails: nextThumb,
                    segmentCount:
                      state.composerMode === "video"
                        ? data.segment_count != null
                          ? Number(data.segment_count)
                          : job.segment_count
                        : undefined,
                    planLabel:
                      state.composerMode === "video"
                        ? data.plan_label
                          ? String(data.plan_label)
                          : job.plan_label
                        : undefined,
                  },
                };
              });
            } else if (ev === "done" && data.media) {
              const med = data.media as MediaItem;
              claimPlayback(null);
              set((s) => ({
                videoJobStatus: null,
                mediaItems: [med, ...s.mediaItems],
                activeVideoItem: med.kind === "video" ? med : s.activeVideoItem,
                activeImageItem: med.kind === "image" ? med : s.activeImageItem,
                activePlaybackToken: s.activePlaybackToken + 1,
                contextPanel: { kind: "video", mediaId: med.id },
              }));
              apiJson<{ conversations: ConversationSummary[] }>("/api/conversations")
                .then((cr) => set({ conversations: cr.conversations }))
                .catch(() => {});
            } else if (ev === "error") {
              claimPlayback(null);
              set((s) => ({
                activeVideoItem: s.composerMode === "video" ? null : s.activeVideoItem,
                activeImageItem: s.composerMode === "image" ? null : s.activeImageItem,
                videoJobStatus: {
                  jobId: job.job_id,
                  progress: 0,
                  stage: "",
                  errorCode: String(data.code ?? "GENERATION_FAILED"),
                  error: String(data.message ?? "Generation unavailable."),
                  directorContract: s.videoJobStatus?.directorContract,
                },
              }));
            }
          },
        });
      } catch (err) {
        claimPlayback(null);
        const msg = err instanceof ApiError ? err.message : "Media model not ready.";
        set((s) => ({
          activeVideoItem: s.composerMode === "video" ? null : s.activeVideoItem,
          activeImageItem: s.composerMode === "image" ? null : s.activeImageItem,
          videoJobStatus: {
            jobId: "",
            progress: 0,
            stage: "",
            errorCode: extractApiErrorCode(err),
            error: msg,
          },
          contextPanel: { kind: "video" },
        }));
      }
      return;
    }

    // Standard Chat SSE Stream
    get().stopStreaming();
    const userMsg: ChatMessage = {
      id: uid("msg"),
      role: "user",
      content: prompt,
      quotedText: quoted || undefined,
      attachments: attachments.length ? attachments : undefined,
      createdAt: Date.now(),
    };
    const assistantMsgId = uid("msg");
    const initialVariant: MessageVariant = {
      branchId: uid("br"),
      content: "",
      thinkingSteps: [],
      thinkingRaw: "",
    };
    const assistantMsg: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      createdAt: Date.now(),
      variants: [initialVariant],
      activeVariant: 0,
      isStreaming: true,
      isThinking: true,
    };

    const nextMessages = [...state.messages, userMsg, assistantMsg];
    const abort = new AbortController();
    set({
      messages: nextMessages,
      composerDraft: "",
      quotedText: "",
      isStreaming: true,
      streamAbort: abort,
    });

    // Ensure conversation exists
    let cid = state.activeConversationId;
    if (!cid) {
      const created = await apiJson<ConversationSummary>("/api/conversations", {
        method: "POST",
        body: JSON.stringify({
          title: state.lang === "ar" ? "محادثة جديدة" : "New Chat",
          incognito: state.incognitoMode,
          tree: { messages: nextMessages, projectId: state.activeProjectId },
        }),
      }).catch(() => null);
      if (created) {
        cid = created.id;
        set((s) => ({
          activeConversationId: created.id,
          conversations: created.incognito ? s.conversations : [created, ...s.conversations],
        }));
      }
    }

    const history = state.messages
      .slice(-12)
      .map((m) => ({
        role: m.role,
        content: m.role === "assistant" ? m.variants?.[m.activeVariant ?? 0]?.content ?? m.content : m.content,
      }))
      .filter((m) => Boolean(m.content?.trim()));
    const updateActiveVariant = (fn: (v: MessageVariant) => MessageVariant, flags?: Partial<ChatMessage>) => {
      set((s) => ({
        messages: s.messages.map((m) => {
          if (m.id !== assistantMsgId) return m;
          const variants = [...(m.variants ?? [initialVariant])];
          const idx = m.activeVariant ?? 0;
          const updated = fn(variants[idx]);
          variants[idx] = updated;
          return { ...m, ...flags, variants, content: updated.content };
        }),
      }));
    };

    const stagedIds = attachments
      .map((a) => a.staged_id)
      .filter((id): id is string => Boolean(id));

    try {
      await streamPostSSE(
        "/api/chat/stream",
        {
          prompt: fullPrompt,
          model_id: state.selectedModelId,
          effort: state.effort,
          cited_research: state.citedMode,
          web_search: state.webSearchMode,
          attachments,
          staged_ids: stagedIds,
          conversation_id: cid,
          history,
          lang: state.lang,
          incognito: state.incognitoMode,
          project_id: state.activeProjectId,
        },
        {
          onEvent: (ev, data) => {
            if (ev === "thinking_start") {
              updateActiveVariant((v) => ({
                ...v,
                branchId: String(data.branch_id ?? v.branchId),
                parentBranchId: (data.parent_branch_id as string | null) ?? null,
                modelId: String(data.model_id ?? ""),
                modelName: String(data.model_name ?? ""),
              }));
            } else if (ev === "citations") {
              updateActiveVariant((v) => ({
                ...v,
                citations: (data.citations as MessageVariant["citations"]) ?? [],
              }));
            } else if (ev === "thinking_delta") {
              const step = String(data.step ?? "").trim();
              if (step) {
                updateActiveVariant((v) => ({ ...v, thinkingSteps: [...v.thinkingSteps, step] }));
              }
            } else if (ev === "thinking_token") {
              const delta = String(data.delta ?? "");
              updateActiveVariant((v) => ({ ...v, thinkingRaw: (v.thinkingRaw ?? "") + delta }));
            } else if (ev === "thinking_end") {
              updateActiveVariant(
                (v) => ({ ...v, thinkingElapsedMs: Number(data.elapsed_ms ?? 0) }),
                { isThinking: false }
              );
            } else if (ev === "content_delta") {
              const delta = String(data.delta ?? "");
              updateActiveVariant((v) => ({ ...v, content: v.content + delta }), { isThinking: false });
            } else if (ev === "download_options") {
              updateActiveVariant((v) => ({
                ...v,
                downloadOptions: {
                  url: String(data.url ?? ""),
                  title: String(data.title ?? ""),
                  duration_sec: data.duration_sec != null ? Number(data.duration_sec) : null,
                  qualities: (data.qualities as MessageVariant["downloadOptions"] extends { qualities: infer Q } ? Q : never) ?? [],
                },
              }));
            } else if (ev === "tool_start") {
              const chipId = String(data.id ?? `tc_${Date.now()}`);
              const chipName = String(data.name ?? "tool");
              updateActiveVariant((v) => ({
                ...v,
                toolChips: [...(v.toolChips ?? []), { id: chipId, name: chipName, status: "running" }],
              }));
            } else if (ev === "tool_end") {
              const chipId = String(data.id ?? "");
              const st = data.status === "error" ? "error" : "done";
              const detail = data.detail ? String(data.detail) : undefined;
              updateActiveVariant((v) => ({
                ...v,
                toolChips: (v.toolChips ?? []).map((c) => (c.id === chipId ? { ...c, status: st, detail } : c)),
              }));
            } else if (ev === "artifact_created") {
              const artMeta = {
                artifactId: String(data.artifact_id ?? ""),
                mediaId: data.media_id ? String(data.media_id) : undefined,
                title: String(data.title ?? "Artifact"),
                filename: String(data.filename ?? "index.html"),
                previewUrl: String(data.preview_url ?? ""),
                storageUrl: String(data.storage_url ?? ""),
                bytes: Number(data.bytes_written ?? 0),
                version: data.version != null ? Number(data.version) : 1,
                pqVerified: Boolean(data.pq_verified ?? (data.pq_seal as Record<string, unknown> | undefined)?.valid),
                code: data.code ? String(data.code) : undefined,
              };
              updateActiveVariant((v) => ({ ...v, liveArtifact: artMeta }));
              if (data.media) {
                const med = data.media as MediaItem;
                set((s) => ({ mediaItems: [med, ...s.mediaItems.filter((m) => m.id !== med.id)] }));
              } else {
                void get().refreshMedia();
              }
            } else if (ev === "media_saved" && data.media) {
              const med = data.media as MediaItem;
              updateActiveVariant((v) => ({ ...v, savedMedia: med, downloadError: undefined, activeDownload: undefined }));
              set((s) => ({ mediaItems: [med, ...s.mediaItems.filter((m) => m.id !== med.id)] }));
            } else if (ev === "download_error") {
              updateActiveVariant((v) => ({
                ...v,
                downloadError: {
                  url: String(data.url ?? ""),
                  format_id: data.format_id ? String(data.format_id) : undefined,
                  message: String(data.message ?? "Download failed."),
                },
              }));
            } else if (ev === "offline") {
              updateActiveVariant(
                (v) => ({
                  ...v,
                  offlineInfo: {
                    reason: String(data.reason ?? "offline"),
                    message: String(data.message ?? "No local model running."),
                    commands: (data.commands as string[]) ?? [],
                  },
                }),
                { isThinking: false, isStreaming: false }
              );
            } else if (ev === "done") {
              updateActiveVariant(
                (v) => ({
                  ...v,
                  tokensPerSec: Number(data.tokens_per_sec ?? 0) || v.tokensPerSec,
                  evalCount: Number(data.eval_count ?? 0) || v.evalCount,
                }),
                { isStreaming: false, isThinking: false }
              );
            }
          },
        },
        abort.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        updateActiveVariant(
          (v) => ({
            ...v,
            offlineInfo: {
              reason: "network",
              message: err instanceof Error ? err.message : "Local stream interrupted.",
            },
          }),
          { isStreaming: false, isThinking: false }
        );
      }
    } finally {
      set({ isStreaming: false, streamAbort: null });
      const finalMsgs = get().messages;
      if (cid) {
        const existingTitle = get().conversations.find((c) => c.id === cid)?.title ?? "New Chat";
        await apiJson(`/api/conversations/${cid}`, {
          method: "PUT",
          body: JSON.stringify({
            title: existingTitle,
            incognito: get().incognitoMode,
            tree: { messages: finalMsgs, projectId: get().activeProjectId },
          }),
        }).catch(() => {});

        // Smart Auto-title whenever still using a generic/greeting title across early turns
        const userCount = finalMsgs.filter((m) => m.role === "user").length;
        const genericTitles = new Set([
          "New Chat",
          "New conversation",
          "Quick Greeting & Chat",
          "محادثة جديدة",
          "محادثة سريعة",
          "ترحيب ومساعدة عامة",
          "هلا",
        ]);
        if (userCount <= 4 && genericTitles.has(existingTitle.trim())) {
          const titleRes = await apiJson<{ title: string }>("/api/chat/title", {
            method: "POST",
            body: JSON.stringify({
              conversation_id: cid,
              messages: finalMsgs.map((m) => ({
                role: m.role,
                content: m.role === "assistant" ? m.variants?.[m.activeVariant ?? 0]?.content ?? m.content : m.content,
              })),
            }),
          }).catch(() => null);
          if (titleRes?.title) {
            if (get().incognitoMode) {
              await apiJson(`/api/conversations/${cid}`, {
                method: "PUT",
                body: JSON.stringify({
                  title: titleRes.title,
                  incognito: true,
                  tree: { messages: get().messages, projectId: get().activeProjectId },
                }),
              }).catch(() => {});
            } else {
              set((s) => ({
                conversations: s.conversations.map((c) => (c.id === cid ? { ...c, title: titleRes.title } : c)),
              }));
            }
          }
        }
      }
    }
  },

  clearMessageSavedMedia: (messageId) => {
    set((s) => ({
      messages: s.messages.map((m) => {
        if (m.id !== messageId || !m.variants) return m;
        const variants = [...m.variants];
        const idx = m.activeVariant ?? 0;
        variants[idx] = { ...variants[idx], savedMedia: undefined };
        return { ...m, variants };
      }),
    }));
  },

  downloadMediaDirect: async (messageId, url, formatId, label, useSafariCookies = false) => {
    claimPlayback(null);
    const patchVariant = (fn: (v: MessageVariant) => MessageVariant) => {
      set((s) => ({
        messages: s.messages.map((m) => {
          if (m.id !== messageId || !m.variants) return m;
          const variants = [...m.variants];
          const idx = m.activeVariant ?? 0;
          variants[idx] = fn(variants[idx]);
          return { ...m, variants, content: variants[idx].content };
        }),
      }));
    };

    patchVariant((v) => ({
      ...v,
      downloadError: undefined,
      activeDownload: { url, label: label || formatId, percent: 2, status: "downloading" },
    }));

    try {
      await streamPostSSE(
        "/api/media/download",
        { url, format_id: formatId, use_safari_cookies: useSafariCookies },
        {
          onEvent: (ev, data) => {
            if (ev === "progress") {
              patchVariant((v) => ({
                ...v,
                activeDownload: {
                  url,
                  label: label || formatId,
                  percent: data.percent != null ? Number(data.percent) : v.activeDownload?.percent ?? 15,
                  status: String(data.status ?? "downloading"),
                },
              }));
            } else if (ev === "done" && data.media) {
              const med = data.media as MediaItem;
              patchVariant((v) => ({
                ...v,
                activeDownload: undefined,
                downloadError: undefined,
                downloadOptions: undefined,
                savedMedia: med,
                content:
                  get().lang === "ar"
                    ? `تم تنزيل الفيديو وحفظه في مكتبة رينيوم: **${med.prompt}**`
                    : `Downloaded and saved inside RHENIUM Library: **${med.prompt}**`,
              }));
              set((s) => ({ mediaItems: [med, ...s.mediaItems.filter((m) => m.id !== med.id)] }));
            } else if (ev === "error") {
              patchVariant((v) => ({
                ...v,
                activeDownload: undefined,
                downloadError: {
                  url,
                  format_id: formatId,
                  message: String(data.message ?? "Download failed."),
                },
              }));
            }
          },
        }
      );
    } catch (err) {
      patchVariant((v) => ({
        ...v,
        activeDownload: undefined,
        downloadError: {
          url,
          format_id: formatId,
          message: err instanceof Error ? err.message : "Download failed.",
        },
      }));
    }
  },

  continueFromThoughtMap: async (messageId, editedSteps, constraints) => {
    const state = get();
    const msgIdx = state.messages.findIndex((m) => m.id === messageId);
    if (msgIdx < 0) return;
    const prevUser = [...state.messages.slice(0, msgIdx)].reverse().find((m) => m.role === "user");
    if (!prevUser) return;

    const targetMsg = state.messages[msgIdx];
    const currentVariant = targetMsg.variants?.[targetMsg.activeVariant ?? 0];
    const parentBranchId = currentVariant?.branchId ?? null;

    const newVariant: MessageVariant = {
      branchId: uid("br"),
      parentBranchId,
      content: "",
      thinkingSteps: [],
      thinkingRaw: "",
      steered: true,
    };

    const nextVariantIdx = targetMsg.variants ? targetMsg.variants.length : 1;
    const abort = new AbortController();

    set((s) => ({
      isStreaming: true,
      streamAbort: abort,
      messages: s.messages.map((m) =>
        m.id !== messageId
          ? m
          : {
              ...m,
              variants: [...(m.variants ?? []), newVariant],
              activeVariant: nextVariantIdx,
              content: "",
              isStreaming: true,
              isThinking: true,
            }
      ),
    }));

    const updateBranch = (fn: (v: MessageVariant) => MessageVariant, flags?: Partial<ChatMessage>) => {
      set((s) => ({
        messages: s.messages.map((m) => {
          if (m.id !== messageId || !m.variants) return m;
          const variants = [...m.variants];
          variants[nextVariantIdx] = fn(variants[nextVariantIdx]);
          return { ...m, ...flags, variants, content: variants[nextVariantIdx].content };
        }),
      }));
    };

    try {
      await streamPostSSE(
        "/api/chat/stream",
        {
          prompt: prevUser.content,
          model_id: state.selectedModelId,
          effort: state.effort,
          cited_research: state.citedMode,
          edited_thinking_prefix: editedSteps.join("\n"),
          steering_constraints: constraints,
          parent_branch_id: parentBranchId,
          history: state.messages.slice(0, Math.max(0, msgIdx - 1)).map((m) => ({ role: m.role, content: m.content })),
          lang: state.lang,
          incognito: state.incognitoMode,
          project_id: state.activeProjectId,
        },
        {
          onEvent: (ev, data) => {
            if (ev === "thinking_start") {
              updateBranch((v) => ({
                ...v,
                branchId: String(data.branch_id ?? v.branchId),
                modelName: String(data.model_name ?? ""),
              }));
            } else if (ev === "thinking_delta") {
              const step = String(data.step ?? "").trim();
              if (step) updateBranch((v) => ({ ...v, thinkingSteps: [...v.thinkingSteps, step] }));
            } else if (ev === "thinking_end") {
              updateBranch((v) => ({ ...v, thinkingElapsedMs: Number(data.elapsed_ms ?? 0) }), { isThinking: false });
            } else if (ev === "content_delta") {
              updateBranch((v) => ({ ...v, content: v.content + String(data.delta ?? "") }), { isThinking: false });
            } else if (ev === "done") {
              updateBranch((v) => v, { isStreaming: false, isThinking: false });
            }
          },
        },
        abort.signal
      );
    } catch {
      updateBranch((v) => v, { isStreaming: false, isThinking: false });
    } finally {
      set({ isStreaming: false, streamAbort: null });
      const cid = get().activeConversationId;
      if (cid) {
        const title = get().conversations.find((c) => c.id === cid)?.title ?? "New Chat";
        apiJson(`/api/conversations/${cid}`, {
          method: "PUT",
          body: JSON.stringify({
            title,
            incognito: get().incognitoMode,
            tree: { messages: get().messages, projectId: get().activeProjectId },
          }),
        }).catch(() => {});
      }
    }
  },

  regenerateMessage: async (messageId, overrideModelId) => {
    const state = get();
    const msgIdx = state.messages.findIndex((m) => m.id === messageId);
    if (msgIdx < 0) return;
    const prevUser = [...state.messages.slice(0, msgIdx)].reverse().find((m) => m.role === "user");
    if (!prevUser) return;

    get().stopStreaming();
    const targetMsg = state.messages[msgIdx];
    const currentVariant = targetMsg.variants?.[targetMsg.activeVariant ?? 0];
    const parentBranchId = currentVariant?.branchId ?? null;
    const newVariant: MessageVariant = {
      branchId: uid("br"),
      parentBranchId,
      content: "",
      thinkingSteps: [],
      thinkingRaw: "",
    };
    const nextVariantIdx = targetMsg.variants ? targetMsg.variants.length : 1;
    const abort = new AbortController();

    set((s) => ({
      isStreaming: true,
      streamAbort: abort,
      selectedModelId: overrideModelId ?? s.selectedModelId,
      messages: s.messages.map((m) =>
        m.id !== messageId
          ? m
          : {
              ...m,
              variants: [...(m.variants ?? []), newVariant],
              activeVariant: nextVariantIdx,
              content: "",
              isStreaming: true,
              isThinking: true,
            }
      ),
    }));

    const updateBranch = (fn: (v: MessageVariant) => MessageVariant, flags?: Partial<ChatMessage>) => {
      set((s) => ({
        messages: s.messages.map((m) => {
          if (m.id !== messageId || !m.variants) return m;
          const variants = [...m.variants];
          variants[nextVariantIdx] = fn(variants[nextVariantIdx]);
          return { ...m, ...flags, variants, content: variants[nextVariantIdx].content };
        }),
      }));
    };

    try {
      await streamPostSSE(
        "/api/chat/stream",
        {
          prompt: prevUser.quotedText ? `> ${prevUser.quotedText}\n\n${prevUser.content}` : prevUser.content,
          model_id: overrideModelId ?? state.selectedModelId,
          effort: state.effort,
          cited_research: state.citedMode,
          parent_branch_id: parentBranchId,
          history: state.messages
            .slice(0, Math.max(0, msgIdx - 1))
            .map((m) => ({
              role: m.role,
              content: m.role === "assistant" ? m.variants?.[m.activeVariant ?? 0]?.content ?? m.content : m.content,
            })),
          lang: state.lang,
          incognito: state.incognitoMode,
          project_id: state.activeProjectId,
        },
        {
          onEvent: (ev, data) => {
            if (ev === "thinking_start") {
              updateBranch((v) => ({
                ...v,
                branchId: String(data.branch_id ?? v.branchId),
                modelId: String(data.model_id ?? ""),
                modelName: String(data.model_name ?? ""),
              }));
            } else if (ev === "thinking_delta") {
              const step = String(data.step ?? "").trim();
              if (step) updateBranch((v) => ({ ...v, thinkingSteps: [...v.thinkingSteps, step] }));
            } else if (ev === "thinking_token") {
              updateBranch((v) => ({ ...v, thinkingRaw: (v.thinkingRaw ?? "") + String(data.delta ?? "") }));
            } else if (ev === "thinking_end") {
              updateBranch((v) => ({ ...v, thinkingElapsedMs: Number(data.elapsed_ms ?? 0) }), { isThinking: false });
            } else if (ev === "content_delta") {
              updateBranch((v) => ({ ...v, content: v.content + String(data.delta ?? "") }), { isThinking: false });
            } else if (ev === "done") {
              updateBranch(
                (v) => ({
                  ...v,
                  tokensPerSec: Number(data.tokens_per_sec ?? 0) || v.tokensPerSec,
                  evalCount: Number(data.eval_count ?? 0) || v.evalCount,
                }),
                { isStreaming: false, isThinking: false }
              );
            }
          },
        },
        abort.signal
      );
    } catch {
      updateBranch((v) => v, { isStreaming: false, isThinking: false });
    } finally {
      set({ isStreaming: false, streamAbort: null });
      const cid = get().activeConversationId;
      if (cid) {
        const title = get().conversations.find((c) => c.id === cid)?.title ?? "New Chat";
        apiJson(`/api/conversations/${cid}`, {
          method: "PUT",
          body: JSON.stringify({
            title,
            incognito: get().incognitoMode,
            tree: { messages: get().messages, projectId: get().activeProjectId },
          }),
        }).catch(() => {});
      }
    }
  },

  editAndResendUserMessage: async (userMessageId, newContent) => {
    const clean = newContent.trim();
    if (!clean) return;
    const state = get();
    const idx = state.messages.findIndex((m) => m.id === userMessageId && m.role === "user");
    if (idx < 0) return;
    const priorMessages = state.messages.slice(0, idx);
    set({ messages: priorMessages });
    await get().sendMessage(clean, state.messages[idx].attachments);
  },

  pullOllamaModel: async (tag) => {
    set((s) => ({ ollamaPulls: { ...s.ollamaPulls, [tag]: { status: "Starting pull…", percent: 0 } } }));
    try {
      await streamPostSSE(
        "/api/models/pull",
        { tag },
        {
          onEvent: (ev, data) => {
            if (ev === "progress") {
              set((s) => ({
                ollamaPulls: {
                  ...s.ollamaPulls,
                  [tag]: {
                    status: String(data.status ?? "Downloading…"),
                    percent: data.percent != null ? Number(data.percent) : null,
                    downloadedMb: data.downloaded_mb != null ? Number(data.downloaded_mb) : undefined,
                    totalMb: data.total_mb != null ? Number(data.total_mb) : null,
                    speedMbps: data.speed_mbps != null ? Number(data.speed_mbps) : null,
                  },
                },
              }));
            } else if (ev === "error") {
              set((s) => ({
                ollamaPulls: {
                  ...s.ollamaPulls,
                  [tag]: { status: "Failed", percent: null, error: String(data.message ?? "Pull failed") },
                },
              }));
            } else if (ev === "done" || ev === "cancelled") {
              set((s) => {
                const next = { ...s.ollamaPulls };
                delete next[tag];
                return { ollamaPulls: next };
              });
              void get().refreshModels();
            }
          },
        }
      );
    } catch {
      set((s) => {
        const next = { ...s.ollamaPulls };
        delete next[tag];
        return { ollamaPulls: next };
      });
    }
  },

  cancelOllamaPull: async (tag) => {
    await apiJson("/api/models/pull/cancel", { method: "POST", body: JSON.stringify({ tag }) }).catch(() => {});
    set((s) => {
      const next = { ...s.ollamaPulls };
      delete next[tag];
      return { ollamaPulls: next };
    });
  },

  deleteOllamaModel: async (tag) => {
    await apiJson(`/api/models/ollama/${encodeURIComponent(tag)}`, { method: "DELETE" }).catch(() => {});
    await get().refreshModels();
  },

  refreshMedia: async () => {
    const res = await apiJson<{ items: MediaItem[] }>("/api/media/vault").catch(() => ({ items: [] }));
    set({ mediaItems: res.items });
  },

  refreshTelemetry: async () => {
    const t = await apiJson<TelemetryData>("/api/system/telemetry").catch(() => null);
    if (t) set({ telemetry: t });
  },

  refreshModels: async () => {
    const modelsRes = await apiJson<ModelsResponse>("/api/models").catch(() => null);
    if (modelsRes) {
      const liveChat = modelsRes.chat_models.filter((m) => m.status === "live");
      set((s) => ({
        modelsInfo: modelsRes,
        selectedModelId: s.selectedModelId || liveChat[0]?.id || "",
      }));
    }
  },

  startOrRefreshLocalModels: async () => {
    set({ startingModels: true, modelStatusNote: null });
    try {
      const res = await apiJson<ModelsResponse & { message?: string }>("/api/models/start", {
        method: "POST",
      });
      const liveChat = res.chat_models.filter((m) => m.status === "live");
      set((s) => ({
        modelsInfo: res,
        selectedModelId: s.selectedModelId || liveChat[0]?.id || "",
        startingModels: false,
        modelStatusNote: res.message ?? null,
      }));
    } catch {
      await get().refreshModels();
      set({ startingModels: false, modelStatusNote: "Could not reach local model service." });
    }
  },

  importMediaFile: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await apiJson<{ media: MediaItem }>("/api/media/import", { method: "POST", body: fd });
      set((s) => ({ mediaItems: [res.media, ...s.mediaItems] }));
      return res.media;
    } catch {
      return null;
    }
  },

  toggleFavoriteMedia: async (id, fav) => {
    await apiJson(`/api/media/vault/${id}/favorite`, { method: "PUT", body: JSON.stringify({ favorite: fav }) });
    set((s) => ({ mediaItems: s.mediaItems.map((m) => (m.id === id ? { ...m, favorite: fav } : m)) }));
  },

  deleteMediaItem: async (id) => {
    claimPlayback(null);
    await apiJson(`/api/library/${id}`, { method: "DELETE" });
    set((s) => ({
      mediaItems: s.mediaItems.filter((m) => m.id !== id),
      activeVideoItem: s.activeVideoItem?.id === id ? null : s.activeVideoItem,
      activeImageItem: s.activeImageItem?.id === id ? null : s.activeImageItem,
      activePlaybackToken: s.activePlaybackToken + 1,
      contextPanel: s.contextPanel?.kind === "video" && s.contextPanel.mediaId === id ? null : s.contextPanel,
    }));
  },

  exportVideo: async (id, opts = {}) => {
    try {
      return await apiJson<VideoExportResult>("/api/video/export", {
        method: "POST",
        body: JSON.stringify({
          media_id: id,
          resolution: opts.resolution ?? "720p",
          preset: opts.preset ?? null,
          fps: opts.fps ?? null,
        }),
      });
    } catch {
      return null;
    }
  },

  startWeightDownload: async (modelId) => {
    set((s) => ({ downloads: { ...s.downloads, [modelId]: { percent: 0, bytes: 0, totalBytes: 0 } } }));
    try {
      await streamGetSSE(`/api/media/models/${modelId}/download`, {
        onEvent: (ev, data) => {
          if (ev === "plan") {
            set((s) => ({
              downloads: { ...s.downloads, [modelId]: { percent: 0, bytes: 0, totalBytes: Number(data.total_bytes ?? 0) } },
            }));
          } else if (ev === "progress") {
            set((s) => ({
              downloads: {
                ...s.downloads,
                [modelId]: {
                  percent: data.percent != null ? Number(data.percent) : null,
                  bytes: Number(data.bytes ?? 0),
                  totalBytes: Number(data.total_bytes ?? 0),
                  downloadedMb: data.downloaded_mb != null ? Number(data.downloaded_mb) : undefined,
                  totalMb: data.total_mb != null ? Number(data.total_mb) : null,
                  speedMbps: data.speed_mbps != null ? Number(data.speed_mbps) : null,
                  file: String(data.file ?? ""),
                },
              },
            }));
          } else if (ev === "error") {
            set((s) => ({
              downloads: {
                ...s.downloads,
                [modelId]: {
                  percent: null,
                  bytes: 0,
                  totalBytes: 0,
                  error: String(data.message ?? "Download failed"),
                },
              },
            }));
            void get().refreshModels();
          } else if (ev === "done" || ev === "cancelled") {
            set((s) => {
              const next = { ...s.downloads };
              delete next[modelId];
              return { downloads: next };
            });
            void get().refreshModels();
          }
        },
      });
    } catch {
      set((s) => {
        const next = { ...s.downloads };
        delete next[modelId];
        return { downloads: next };
      });
    }
  },

  cancelWeightDownload: async (modelId) => {
    await apiJson(`/api/models/cancel/${modelId}`, { method: "POST" }).catch(() => {});
    set((s) => {
      const next = { ...s.downloads };
      delete next[modelId];
      return { downloads: next };
    });
    await get().refreshModels();
  },

  removeWeights: async (modelId) => {
    await apiJson(`/api/media/models/${modelId}`, { method: "DELETE" }).catch(() => {});
    await get().refreshModels();
  },

  refreshPersonalize: async () => {
    const view = await apiJson<PersonalizeView>("/api/personalize/profile").catch(() => null);
    if (view) {
      set({ personalize: view, effort: view.profile.default_effort });
      applyProfileToDom(view, get().theme, get().lang);
    }
  },

  sendCustomizeDirective: async (message) => {
    const clean = message.trim();
    if (!clean) return;
    set((s) => ({
      customizeBusy: true,
      customizeHistory: [...s.customizeHistory, { id: uid("cz"), role: "user", text: clean }],
    }));
    try {
      let summaryChanges: { field: string; before: unknown; after: unknown }[] = [];
      let summaryMessage = "";
      let applied = false;
      await streamPostSSE("/api/personalize/chat", { message: clean }, {
        onEvent: (ev, data) => {
          if (ev === "summary") {
            summaryChanges = (data.changes as typeof summaryChanges) ?? [];
            summaryMessage = String(data.message ?? "");
            applied = Boolean(data.applied);
          } else if (ev === "profile") {
            const view = data as unknown as PersonalizeView;
            const nextTheme =
              view.profile.theme_schedule === "dark"
                ? "dark"
                : view.profile.theme_schedule === "light"
                ? "light"
                : get().theme;
            set({ personalize: view, effort: view.profile.default_effort, theme: nextTheme });
            applyProfileToDom(view, nextTheme, get().lang);
          }
        },
      });
      const replyText =
        summaryMessage ||
        (applied && summaryChanges.length
          ? `Updated ${summaryChanges.map((c) => c.field).join(", ")}.`
          : "Profile updated.");
      set((s) => ({
        customizeHistory: [
          ...s.customizeHistory,
          { id: uid("cz"), role: "assistant", text: replyText, changes: summaryChanges },
        ],
      }));
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Could not apply directive.";
      set((s) => ({
        customizeHistory: [...s.customizeHistory, { id: uid("cz"), role: "assistant", text: msg, isError: true }],
      }));
    } finally {
      set({ customizeBusy: false });
    }
  },

  switchProfile: async (name, create = false) => {
    const view = await apiJson<PersonalizeView>("/api/personalize/profiles/switch", {
      method: "POST",
      body: JSON.stringify({ name, create }),
    });
    set({ personalize: view, effort: view.profile.default_effort });
    applyProfileToDom(view, get().theme, get().lang);
  },

  undoPersonalize: async () => {
    const res = await apiJson<{ view: PersonalizeView }>("/api/personalize/undo", { method: "POST" });
    set({ personalize: res.view, effort: res.view.profile.default_effort });
    applyProfileToDom(res.view, get().theme, get().lang);
  },

  resetPersonalize: async () => {
    const res = await apiJson<{ view: PersonalizeView }>("/api/personalize/reset", { method: "POST" });
    set({ personalize: res.view, effort: res.view.profile.default_effort, customizeHistory: [] });
    applyProfileToDom(res.view, get().theme, get().lang);
  },

  refreshProjects: async () => {
    const res = await apiJson<{ projects: ProjectSummary[] }>("/api/projects").catch(() => ({ projects: [] }));
    set({ projects: res.projects });
  },

  selectProject: async (id) => {
    const [detail, insights] = await Promise.all([
      apiJson<ProjectDetail>(`/api/projects/${id}`).catch(() => null),
      apiJson<ProjectInsights>(`/api/projects/${id}/insights`).catch(() => null),
    ]);
    set({ activeProjectDetail: detail, activeProjectInsights: insights });
  },

  createProject: async (name, instructions) => {
    const detail = await apiJson<ProjectDetail>("/api/projects", {
      method: "POST",
      body: JSON.stringify({ name, instructions }),
    }).catch(() => null);
    await get().refreshProjects();
    if (detail) await get().selectProject(detail.id);
    return detail;
  },

  updateProject: async (id, name, instructions) => {
    await apiJson(`/api/projects/${id}`, { method: "PUT", body: JSON.stringify({ name, instructions }) });
    await get().refreshProjects();
    await get().selectProject(id);
  },

  deleteProject: async (id) => {
    await apiJson(`/api/projects/${id}`, { method: "DELETE" });
    if (get().activeProjectDetail?.id === id) {
      set({ activeProjectDetail: null, activeProjectInsights: null });
    }
    if (get().activeProjectId === id) {
      set({ activeProjectId: null });
    }
    await get().refreshProjects();
  },

  importProjectPaths: async (id, paths) => {
    const res = await apiJson<{
      imported: { id: string; name: string; chunks: number }[];
      skipped: { name: string; reason: string }[];
    }>(`/api/projects/${id}/import`, { method: "POST", body: JSON.stringify({ paths }) });
    await get().selectProject(id);
    await get().refreshProjects();
    return res;
  },

  deleteProjectFile: async (pid, fid) => {
    await apiJson(`/api/projects/${pid}/files/${fid}`, { method: "DELETE" });
    await get().selectProject(pid);
    await get().refreshProjects();
  },

  refreshSettingsData: async () => {
    const [sk, mem, priv, tel, eng] = await Promise.all([
      apiJson<{ skills: SkillItem[] }>("/api/skills").catch(() => ({ skills: [] })),
      apiJson<{ memory: MemoryItem[] }>("/api/memory").catch(() => ({ memory: [] })),
      apiJson<PrivacyStatus>("/api/privacy/status").catch(() => null),
      apiJson<TelemetryData>("/api/system/telemetry").catch(() => null),
      apiJson<EngineMetricsResponse>("/api/system/engine-metrics").catch(() => null),
    ]);
    set({
      skills: sk.skills,
      memories: mem.memory,
      privacyStatus: priv,
      telemetry: tel,
      engineMetrics: eng,
    });
    void get().refreshModels();
  },

  saveSkill: async (name, instruction, id, enabled = true) => {
    await apiJson("/api/skills", { method: "POST", body: JSON.stringify({ id, name, instruction, enabled }) });
    const sk = await apiJson<{ skills: SkillItem[] }>("/api/skills");
    set({ skills: sk.skills });
  },

  deleteSkill: async (id) => {
    await apiJson(`/api/skills/${id}`, { method: "DELETE" });
    set((s) => ({ skills: s.skills.filter((k) => k.id !== id) }));
  },

  addMemory: async (content) => {
    await apiJson("/api/memory", { method: "POST", body: JSON.stringify({ content }) });
    const mem = await apiJson<{ memory: MemoryItem[] }>("/api/memory");
    set({ memories: mem.memory });
  },

  deleteMemory: async (id) => {
    await apiJson(`/api/memory/${id}`, { method: "DELETE" });
    set((s) => ({ memories: s.memories.filter((m) => m.id !== id) }));
  },
}));
