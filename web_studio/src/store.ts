import { create } from "zustand";
import type {
  AspectRatio,
  AssistantVariant,
  CameraMove,
  CanvasMode,
  ChatAttachment,
  ChatMessage,
  CodeArtifact,
  ConversationSummary,
  DockMode,
  ForensicLabId,
  Lang,
  MainView,
  MediaItem,
  MemoryItem,
  MindMapNode,
  ModelInfo,
  OfflineNotice,
  ReasoningEffort,
  SkillItem,
  TelemetryData,
  ThemeMode,
  VideoPreset,
} from "./types";

const uid = (p: string) => `${p}_${Math.random().toString(36).slice(2, 10)}`;

interface RheniumState {
  lang: Lang;
  theme: ThemeMode;
  videoPreset: VideoPreset;
  uiFontSize: number;
  uiCompact: boolean;

  sidebarOpen: boolean;
  mainView: MainView;
  canvasOpen: boolean;
  canvasMode: CanvasMode;
  activeLab: ForensicLabId;
  mindMapCanvasMessageId: string | null;
  settingsOpen: boolean;
  searchOpen: boolean;

  models: ModelInfo[];
  ollamaOnline: boolean;
  anyLiveLlm: boolean;
  selectedModelId: string;
  selectedVideoModelId: string;
  selectedImageModelId: string;
  effort: ReasoningEffort;
  citedResearch: boolean;
  dockMode: DockMode;
  videoAspect: AspectRatio;
  videoCamera: CameraMove;
  videoAnchorName: string | null;
  draftPrompt: string;

  telemetry: TelemetryData | null;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  messages: ChatMessage[];
  streaming: boolean;
  interveningMessageId: string | null;
  abortController: AbortController | null;

  codeTabs: CodeArtifact[];
  activeCodeTabId: string | null;
  videoTakes: MediaItem[];
  activeVideoTakeId: string | null;

  mediaVault: MediaItem[];
  skills: SkillItem[];
  memory: MemoryItem[];

  init: () => Promise<void>;
  refreshTelemetry: () => Promise<void>;
  refreshModels: () => Promise<void>;
  refreshVault: () => Promise<void>;
  refreshSkillsAndMemory: () => Promise<void>;
  refreshConversations: () => Promise<void>;

  setLang: (lang: Lang) => void;
  setTheme: (theme: ThemeMode) => void;
  setVideoPreset: (preset: VideoPreset) => void;
  setUiFontSize: (size: number) => void;
  setUiCompact: (compact: boolean) => void;
  setSidebarOpen: (open: boolean) => void;
  setMainView: (view: MainView) => void;
  setCanvasOpen: (open: boolean) => void;
  setCanvasMode: (mode: CanvasMode) => void;
  openLab: (lab: ForensicLabId) => void;
  openMindMapInCanvas: (messageId: string) => void;
  setSettingsOpen: (open: boolean) => void;
  setSearchOpen: (open: boolean) => void;

  setSelectedModelId: (id: string) => void;
  setEffort: (effort: ReasoningEffort) => void;
  setCitedResearch: (v: boolean) => void;
  setDockMode: (mode: DockMode) => void;
  setVideoAspect: (a: AspectRatio) => void;
  setVideoCamera: (c: CameraMove) => void;
  setVideoAnchorName: (name: string | null) => void;
  setDraftPrompt: (v: string) => void;

  newChat: () => void;
  loadConversation: (cid: string) => Promise<void>;
  renameConversation: (cid: string, title: string) => Promise<void>;
  togglePinConversation: (cid: string) => Promise<void>;
  deleteConversation: (cid: string) => Promise<void>;
  persistActiveConversation: () => Promise<void>;

  sendPrompt: (prompt: string, attachments?: ChatAttachment[]) => Promise<void>;
  stopStreaming: () => void;
  pauseAndIntervene: (messageId: string) => void;
  clearIntervention: () => void;
  resumeFromMindMap: (
    messageId: string,
    editedNodes: MindMapNode[],
    steeringConstraints: string[],
    draftResponsePrefix?: string
  ) => Promise<void>;
  switchVariant: (messageId: string, delta: number) => void;

  openCodeArtifact: (artifact: CodeArtifact) => void;
  updateCodeTab: (id: string, content: string) => void;
  closeCodeTab: (id: string) => void;
  setActiveCodeTabId: (id: string) => void;

  openVideoInCanvas: (media: MediaItem) => void;
  setActiveVideoTakeId: (id: string) => void;
  remixMedia: (media: MediaItem) => void;
  extendVideoTake: (mediaId: string) => Promise<void>;
  deleteMediaItem: (mediaId: string) => Promise<void>;

  saveSkill: (skill: { id?: string; name: string; instruction: string; enabled: boolean }) => Promise<void>;
  deleteSkill: (id: string) => Promise<void>;
  addMemoryEntry: (content: string) => Promise<void>;
  deleteMemoryEntry: (id: string) => Promise<void>;
}

function applyDomAttributes(lang: Lang, theme: ThemeMode, videoPreset: VideoPreset, fontSize: number) {
  const root = document.documentElement;
  root.setAttribute("lang", lang);
  root.setAttribute("dir", lang === "ar" ? "rtl" : "ltr");
  root.setAttribute("data-theme", theme);
  root.setAttribute("data-video-preset", videoPreset);
  root.style.setProperty("--ui-font-size", `${fontSize}px`);
}

async function readSseStream(
  response: Response,
  onEvent: (event: string, data: Record<string, unknown>) => void
) {
  const reader = response.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      let eventName = "message";
      let dataStr = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      try {
        onEvent(eventName, JSON.parse(dataStr));
      } catch {
        // ignore partial json
      }
    }
  }
}

export const useRheniumStore = create<RheniumState>((set, get) => ({
  lang: "en",
  theme: "light",
  videoPreset: "1",
  uiFontSize: 14.5,
  uiCompact: false,

  sidebarOpen: true,
  mainView: "chat",
  canvasOpen: false,
  canvasMode: "code",
  activeLab: "repo-xray",
  mindMapCanvasMessageId: null,
  settingsOpen: false,
  searchOpen: false,

  models: [],
  ollamaOnline: false,
  anyLiveLlm: false,
  selectedModelId: "",
  selectedVideoModelId: "ltx-video-2b",
  selectedImageModelId: "flux-1-schnell-local",
  effort: "medium",
  citedResearch: false,
  dockMode: "chat",
  videoAspect: "16:9",
  videoCamera: "static",
  videoAnchorName: null,
  draftPrompt: "",

  telemetry: null,
  conversations: [],
  activeConversationId: null,
  messages: [],
  streaming: false,
  interveningMessageId: null,
  abortController: null,

  codeTabs: [
    {
      id: "welcome_doc",
      title: "notes.md",
      language: "markdown",
      content: "# RHENIUM v1.0 Workspace\n\nLive split-view editor, preview, and diff canvas.",
      originalContent: "# RHENIUM v1.0 Workspace\n\nLive split-view editor, preview, and diff canvas.",
    },
  ],
  activeCodeTabId: "welcome_doc",
  videoTakes: [],
  activeVideoTakeId: null,

  mediaVault: [],
  skills: [],
  memory: [],

  init: async () => {
    const s = get();
    applyDomAttributes(s.lang, s.theme, s.videoPreset, s.uiFontSize);
    await Promise.all([
      s.refreshModels(),
      s.refreshTelemetry(),
      s.refreshConversations(),
      s.refreshVault(),
      s.refreshSkillsAndMemory(),
    ]);
  },

  refreshTelemetry: async () => {
    try {
      const r = await fetch("/api/system/telemetry");
      if (r.ok) set({ telemetry: await r.json() });
    } catch {
      // ignore
    }
  },

  refreshModels: async () => {
    try {
      const r = await fetch("/api/models");
      if (r.ok) {
        const data = await r.json();
        const models: ModelInfo[] = data.models ?? [];
        const liveChat = models.filter((m) => m.category === "chat" && m.status === "live");
        set((st) => ({
          models,
          ollamaOnline: Boolean(data.ollama_online),
          anyLiveLlm: Boolean(data.any_live_llm),
          selectedModelId: liveChat.some((m) => m.id === st.selectedModelId)
            ? st.selectedModelId
            : liveChat[0]?.id ?? "",
        }));
      }
    } catch {
      // ignore
    }
  },

  refreshVault: async () => {
    try {
      const r = await fetch("/api/media/vault");
      if (r.ok) {
        const data = await r.json();
        const items: MediaItem[] = data.items ?? [];
        const videos = items.filter((i) => i.kind === "video");
        set((st) => ({
          mediaVault: items,
          videoTakes: videos.slice(0, 8),
          activeVideoTakeId: st.activeVideoTakeId ?? videos[0]?.id ?? null,
        }));
      }
    } catch {
      // ignore
    }
  },

  refreshSkillsAndMemory: async () => {
    try {
      const [sr, mr] = await Promise.all([fetch("/api/skills"), fetch("/api/memory")]);
      if (sr.ok) set({ skills: (await sr.json()).skills ?? [] });
      if (mr.ok) set({ memory: (await mr.json()).memory ?? [] });
    } catch {
      // ignore
    }
  },

  refreshConversations: async () => {
    try {
      const r = await fetch("/api/conversations");
      if (r.ok) set({ conversations: (await r.json()).conversations ?? [] });
    } catch {
      // ignore
    }
  },

  setLang: (lang) => {
    const s = get();
    applyDomAttributes(lang, s.theme, s.videoPreset, s.uiFontSize);
    set({ lang });
  },

  setTheme: (theme) => {
    const s = get();
    applyDomAttributes(s.lang, theme, s.videoPreset, s.uiFontSize);
    set({ theme });
  },

  setVideoPreset: (videoPreset) => {
    const s = get();
    applyDomAttributes(s.lang, s.theme, videoPreset, s.uiFontSize);
    set({ videoPreset });
  },

  setUiFontSize: (uiFontSize) => {
    const s = get();
    applyDomAttributes(s.lang, s.theme, s.videoPreset, uiFontSize);
    set({ uiFontSize });
  },

  setUiCompact: (uiCompact) => set({ uiCompact }),
  setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),
  setMainView: (mainView) => set({ mainView }),
  setCanvasOpen: (canvasOpen) => set({ canvasOpen }),
  setCanvasMode: (canvasMode) => set({ canvasMode, canvasOpen: true }),
  openLab: (activeLab) => set({ activeLab, canvasMode: "labs", canvasOpen: true }),
  openMindMapInCanvas: (messageId) =>
    set({ mindMapCanvasMessageId: messageId, canvasMode: "mindmap", canvasOpen: true }),
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
  setSearchOpen: (searchOpen) => set({ searchOpen }),

  setSelectedModelId: (id) => {
    const model = get().models.find((m) => m.id === id);
    if (model?.category === "video") {
      set({ selectedVideoModelId: id, dockMode: "video", mainView: "chat" });
    } else if (model?.category === "image") {
      set({ selectedImageModelId: id, dockMode: "image", mainView: "chat" });
    } else {
      set({ selectedModelId: id, dockMode: "chat", mainView: "chat" });
    }
  },
  setEffort: (effort) => set({ effort }),
  setCitedResearch: (citedResearch) => set({ citedResearch }),
  setDockMode: (dockMode) => set({ dockMode }),
  setVideoAspect: (videoAspect) => set({ videoAspect }),
  setVideoCamera: (videoCamera) => set({ videoCamera }),
  setVideoAnchorName: (videoAnchorName) => set({ videoAnchorName }),
  setDraftPrompt: (draftPrompt) => set({ draftPrompt }),

  newChat: () => {
    get().stopStreaming();
    set({ activeConversationId: null, messages: [], draftPrompt: "", mainView: "chat", interveningMessageId: null });
  },

  loadConversation: async (cid) => {
    get().stopStreaming();
    const r = await fetch(`/api/conversations/${cid}`);
    if (!r.ok) return;
    const conv = await r.json();
    set({
      activeConversationId: conv.id,
      messages: conv.tree?.messages ?? [],
      mainView: "chat",
      interveningMessageId: null,
    });
  },

  renameConversation: async (cid, title) => {
    const r = await fetch(`/api/conversations/${cid}`);
    if (!r.ok) return;
    const conv = await r.json();
    await fetch(`/api/conversations/${cid}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: cid, title, pinned: Boolean(conv.pinned), tree: conv.tree ?? {} }),
    });
    await get().refreshConversations();
  },

  togglePinConversation: async (cid) => {
    const r = await fetch(`/api/conversations/${cid}`);
    if (!r.ok) return;
    const conv = await r.json();
    await fetch(`/api/conversations/${cid}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: cid, title: conv.title, pinned: !conv.pinned, tree: conv.tree ?? {} }),
    });
    await get().refreshConversations();
  },

  deleteConversation: async (cid) => {
    await fetch(`/api/conversations/${cid}`, { method: "DELETE" });
    if (get().activeConversationId === cid) {
      set({ activeConversationId: null, messages: [] });
    }
    await get().refreshConversations();
  },

  persistActiveConversation: async () => {
    const { activeConversationId, messages, conversations } = get();
    if (messages.length === 0) return;
    const firstUser = messages.find((m) => m.role === "user")?.content ?? "New Chat";
    const existing = conversations.find((c) => c.id === activeConversationId);
    const title = existing?.title ?? firstUser.slice(0, 64);
    const cid = activeConversationId ?? uid("chat");
    await fetch(`/api/conversations/${cid}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id: cid,
        title,
        pinned: Boolean(existing?.pinned),
        tree: { messages },
      }),
    });
    set({ activeConversationId: cid });
    await get().refreshConversations();
  },

  stopStreaming: () => {
    const ctrl = get().abortController;
    if (ctrl) ctrl.abort();
    set({ streaming: false, abortController: null });
  },

  pauseAndIntervene: (messageId) => {
    const ctrl = get().abortController;
    if (ctrl) ctrl.abort();
    set((st) => ({
      streaming: false,
      abortController: null,
      interveningMessageId: messageId,
      messages: st.messages.map((m) => {
        if (m.id !== messageId || !m.variants) return m;
        const vars = [...m.variants];
        const idx = m.activeVariantIndex ?? 0;
        const v = { ...vars[idx], interrupted: true };
        if (v.thinkingLiveBuffer && v.thinkingLiveBuffer.trim()) {
          v.thinkingSteps = [...v.thinkingSteps, v.thinkingLiveBuffer.trim()];
          v.thinkingNodes = [
            ...(v.thinkingNodes ?? []),
            { id: uid("node"), kind: "reasoning", text: v.thinkingLiveBuffer.trim() },
          ];
          v.thinkingLiveBuffer = "";
        }
        vars[idx] = v;
        return { ...m, variants: vars };
      }),
    }));
  },

  clearIntervention: () => set({ interveningMessageId: null }),

  sendPrompt: async (rawPrompt, attachments = []) => {
    const prompt = rawPrompt.trim();
    if (!prompt || get().streaming) return;

    const state = get();
    const userMsg: ChatMessage = {
      id: uid("msg"),
      role: "user",
      content: prompt,
      attachments,
      createdAt: Date.now(),
    };

    // ---- VIDEO MODE ----
    if (state.dockMode === "video") {
      const assistantId = uid("msg");
      const takeNum = state.videoTakes.length + 1;
      const controller = new AbortController();

      const res = await fetch("/api/video/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          model_id: state.selectedVideoModelId,
          aspect: state.videoAspect,
          camera: state.videoCamera,
          anchor_image: state.videoAnchorName,
          conversation_id: state.activeConversationId,
          take_number: takeNum,
        }),
      });
      if (!res.ok) return;
      const job = await res.json();

      const variant: AssistantVariant = {
        id: uid("var"),
        modelId: state.selectedVideoModelId,
        effort: state.effort,
        thinkingSteps: [],
        content: "",
        videoJob: {
          jobId: job.job_id,
          prompt,
          aspect: state.videoAspect,
          camera: state.videoCamera,
          progress: 5,
          stage: job.stage ?? "Initializing...",
          status: "running",
        },
        createdAt: Date.now(),
      };

      const assistantMsg: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        variants: [variant],
        activeVariantIndex: 0,
        createdAt: Date.now(),
      };

      set({
        mainView: "chat",
        messages: [...state.messages, userMsg, assistantMsg],
        streaming: true,
        abortController: controller,
        draftPrompt: "",
      });

      try {
        const streamRes = await fetch(`/api/video/stream/${job.job_id}`, { signal: controller.signal });
        await readSseStream(streamRes, (evt, data) => {
          set((st) => ({
            messages: st.messages.map((m) => {
              if (m.id !== assistantId || !m.variants) return m;
              const vars = [...m.variants];
              const v = { ...vars[0] };
              if (evt === "progress" && v.videoJob) {
                v.videoJob = {
                  ...v.videoJob,
                  progress: Number(data.progress ?? v.videoJob.progress),
                  stage: String(data.stage ?? v.videoJob.stage),
                };
              } else if (evt === "done" && v.videoJob) {
                const media = data.media as MediaItem;
                v.videoJob = { ...v.videoJob, progress: 100, stage: String(data.stage ?? "Ready"), status: "completed", media };
                const badge = media.meta.render_mode ?? "LOCAL PROCEDURAL TEST CLIP (Open Weights Not Installed)";
                v.content = `**${badge}** — Take ${takeNum} (\`${state.videoAspect}\`, \`${state.videoCamera}\`).`;
              } else if (evt === "error" && v.videoJob) {
                v.videoJob = { ...v.videoJob, status: "failed", stage: String(data.error ?? "Failed") };
              }
              vars[0] = v;
              return { ...m, variants: vars };
            }),
          }));
          if (evt === "done" && data.media) {
            get().openVideoInCanvas(data.media as MediaItem);
            void get().refreshVault();
          }
        });
      } catch {
        // aborted
      } finally {
        set({ streaming: false, abortController: null });
        await get().persistActiveConversation();
      }
      return;
    }

    // ---- IMAGE MODE ----
    if (state.dockMode === "image") {
      const assistantId = uid("msg");
      set({ mainView: "chat", messages: [...state.messages, userMsg], streaming: true, draftPrompt: "" });
      try {
        const res = await fetch("/api/image/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            model_id: state.selectedImageModelId,
            aspect: state.videoAspect,
            conversation_id: state.activeConversationId,
          }),
        });
        if (res.ok) {
          const { media } = (await res.json()) as { media: MediaItem };
          const assistantMsg: ChatMessage = {
            id: assistantId,
            role: "assistant",
            content: "",
            variants: [
              {
                id: uid("var"),
                modelId: state.selectedImageModelId,
                effort: state.effort,
                thinkingSteps: [],
                content: `**${media.meta.render_mode ?? "LOCAL PROCEDURAL TEST CLIP"}** — saved to Media Vault.`,
                imageMedia: media,
                createdAt: Date.now(),
              },
            ],
            activeVariantIndex: 0,
            createdAt: Date.now(),
          };
          set((st) => ({ messages: [...st.messages, assistantMsg] }));
          await get().refreshVault();
        }
      } finally {
        set({ streaming: false });
        await get().persistActiveConversation();
      }
      return;
    }

    // ---- CHAT MODE (STRICTLY REAL LOCAL RUNTIME SSE) ----
    const assistantId = uid("msg");
    const controller = new AbortController();

    const initialVariant: AssistantVariant = {
      id: uid("var"),
      modelId: state.selectedModelId || "offline",
      effort: state.effort,
      thinkingSteps: [],
      thinkingNodes: [],
      thinkingLiveBuffer: "",
      content: "",
      createdAt: Date.now(),
    };

    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      variants: [initialVariant],
      activeVariantIndex: 0,
      createdAt: Date.now(),
    };

    const history = state.messages.map((m) => {
      if (m.role === "user") return { role: "user", content: m.content };
      const v = m.variants?.[m.activeVariantIndex ?? 0];
      return { role: "assistant", content: v?.content ?? m.content };
    });

    set({
      mainView: "chat",
      messages: [...state.messages, userMsg, assistantMsg],
      streaming: true,
      interveningMessageId: null,
      abortController: controller,
      draftPrompt: "",
    });

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          prompt,
          model_id: state.selectedModelId,
          effort: state.effort,
          cited_research: state.citedResearch,
          history,
          lang: state.lang,
        }),
      });

      await readSseStream(res, (evt, data) => {
        set((st) => ({
          messages: st.messages.map((m) => {
            if (m.id !== assistantId || !m.variants) return m;
            const vars = [...m.variants];
            const idx = m.activeVariantIndex ?? 0;
            const v = { ...vars[idx] };
            if (evt === "thinking_start" && typeof data.model_id === "string") {
              v.modelId = data.model_id;
            } else if (evt === "thinking_delta" && typeof data.step === "string") {
              v.thinkingSteps = [...v.thinkingSteps, data.step];
              v.thinkingNodes = [
                ...(v.thinkingNodes ?? []),
                { id: uid("node"), kind: data.steered ? "decision" : "reasoning", text: data.step, steered: Boolean(data.steered) },
              ];
              v.thinkingLiveBuffer = "";
            } else if (evt === "thinking_token" && typeof data.delta === "string") {
              v.thinkingLiveBuffer = (v.thinkingLiveBuffer ?? "") + data.delta;
            } else if (evt === "thinking_end") {
              v.thinkingElapsedMs = Number(data.elapsed_ms ?? 0);
              v.thinkingLiveBuffer = "";
            } else if (evt === "content_delta" && typeof data.delta === "string") {
              v.content += data.delta;
            } else if (evt === "offline") {
              v.offlineNotice = {
                reason: String(data.reason ?? "offline"),
                message: String(data.message ?? "No local LLM runtime is currently running."),
                commands: Array.isArray(data.commands) ? data.commands.map(String) : ["ollama serve"],
              };
            }
            vars[idx] = v;
            return { ...m, variants: vars, content: v.content };
          }),
        }));
      });
    } catch {
      // aborted by user or Pause & Intervene
    } finally {
      set({ streaming: false, abortController: null });
      await get().persistActiveConversation();
    }
  },

  resumeFromMindMap: async (messageId, editedNodes, steeringConstraints, draftResponsePrefix) => {
    const state = get();
    if (state.streaming) return;
    const msgIdx = state.messages.findIndex((m) => m.id === messageId);
    if (msgIdx < 0) return;

    let userPrompt = "";
    for (let i = msgIdx - 1; i >= 0; i--) {
      if (state.messages[i].role === "user") {
        userPrompt = state.messages[i].content;
        break;
      }
    }
    if (!userPrompt) return;

    const existingMsg = state.messages[msgIdx];
    const parentVariant = existingMsg.variants?.[existingMsg.activeVariantIndex ?? 0];
    const editedPrefix = editedNodes.map((n) => n.text.trim()).filter(Boolean).join("\n");

    const controller = new AbortController();
    const newVariant: AssistantVariant = {
      id: uid("var"),
      modelId: state.selectedModelId || "offline",
      effort: state.effort,
      thinkingSteps: [],
      thinkingNodes: [],
      thinkingLiveBuffer: "",
      content: draftResponsePrefix?.trim() ? `${draftResponsePrefix.trim()}\n\n` : "",
      steered: true,
      steeringConstraints,
      createdAt: Date.now(),
    };

    let targetVariantIdx = 0;
    set((st) => ({
      streaming: true,
      interveningMessageId: null,
      abortController: controller,
      messages: st.messages.map((m) => {
        if (m.id !== messageId) return m;
        const vars = [...(m.variants ?? []), newVariant];
        targetVariantIdx = vars.length - 1;
        return { ...m, variants: vars, activeVariantIndex: targetVariantIdx };
      }),
    }));

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          prompt: userPrompt,
          model_id: state.selectedModelId,
          effort: state.effort,
          cited_research: state.citedResearch,
          edited_thinking_prefix: editedPrefix,
          steering_constraints: steeringConstraints,
          draft_response_prefix: draftResponsePrefix || null,
          parent_branch_id: parentVariant?.id ?? null,
          lang: state.lang,
        }),
      });

      await readSseStream(res, (evt, data) => {
        set((st) => ({
          messages: st.messages.map((m) => {
            if (m.id !== messageId || !m.variants) return m;
            const vars = [...m.variants];
            const v = { ...vars[targetVariantIdx] };
            if (evt === "thinking_start" && typeof data.model_id === "string") {
              v.modelId = data.model_id;
            } else if (evt === "thinking_delta" && typeof data.step === "string") {
              v.thinkingSteps = [...v.thinkingSteps, data.step];
              v.thinkingNodes = [
                ...(v.thinkingNodes ?? []),
                { id: uid("node"), kind: data.steered ? "decision" : "reasoning", text: data.step, steered: Boolean(data.steered) },
              ];
              v.thinkingLiveBuffer = "";
            } else if (evt === "thinking_token" && typeof data.delta === "string") {
              v.thinkingLiveBuffer = (v.thinkingLiveBuffer ?? "") + data.delta;
            } else if (evt === "thinking_end") {
              v.thinkingElapsedMs = Number(data.elapsed_ms ?? 0);
              v.thinkingLiveBuffer = "";
            } else if (evt === "content_delta" && typeof data.delta === "string") {
              v.content += data.delta;
            } else if (evt === "offline") {
              v.offlineNotice = {
                reason: String(data.reason ?? "offline"),
                message: String(data.message ?? "No local LLM runtime is currently running."),
                commands: Array.isArray(data.commands) ? data.commands.map(String) : ["ollama serve"],
              };
            }
            vars[targetVariantIdx] = v;
            return { ...m, variants: vars, content: v.content };
          }),
        }));
      });
    } catch {
      // aborted
    } finally {
      set({ streaming: false, abortController: null });
      await get().persistActiveConversation();
    }
  },

  switchVariant: (messageId, delta) => {
    set((st) => ({
      messages: st.messages.map((m) => {
        if (m.id !== messageId || !m.variants || m.variants.length <= 1) return m;
        const next = Math.max(0, Math.min(m.variants.length - 1, (m.activeVariantIndex ?? 0) + delta));
        return { ...m, activeVariantIndex: next };
      }),
    }));
  },

  openCodeArtifact: (artifact) => {
    set((st) => {
      const exists = st.codeTabs.some((t) => t.id === artifact.id);
      return {
        codeTabs: exists ? st.codeTabs : [...st.codeTabs, artifact],
        activeCodeTabId: artifact.id,
        canvasMode: "code",
        canvasOpen: true,
      };
    });
  },

  updateCodeTab: (id, content) => {
    set((st) => ({
      codeTabs: st.codeTabs.map((t) => (t.id === id ? { ...t, content } : t)),
    }));
  },

  closeCodeTab: (id) => {
    set((st) => {
      const remaining = st.codeTabs.filter((t) => t.id !== id);
      return {
        codeTabs: remaining,
        activeCodeTabId: st.activeCodeTabId === id ? remaining[0]?.id ?? null : st.activeCodeTabId,
      };
    });
  },

  setActiveCodeTabId: (activeCodeTabId) => set({ activeCodeTabId }),

  openVideoInCanvas: (media) => {
    set((st) => {
      const exists = st.videoTakes.some((v) => v.id === media.id);
      return {
        videoTakes: exists ? st.videoTakes : [media, ...st.videoTakes],
        activeVideoTakeId: media.id,
        canvasMode: "video",
        canvasOpen: true,
      };
    });
  },

  setActiveVideoTakeId: (activeVideoTakeId) => set({ activeVideoTakeId }),

  remixMedia: (media) => {
    set({
      mainView: "chat",
      dockMode: media.kind === "video" ? "video" : "image",
      draftPrompt: media.prompt,
      videoAspect: media.meta.aspect ?? "16:9",
      videoCamera: media.meta.camera ?? "static",
    });
  },

  extendVideoTake: async (mediaId) => {
    const res = await fetch("/api/video/extend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ media_id: mediaId, extra_seconds: 3.0 }),
    });
    if (res.ok) {
      const { media } = (await res.json()) as { media: MediaItem };
      get().openVideoInCanvas(media);
      await get().refreshVault();
    }
  },

  deleteMediaItem: async (mediaId) => {
    await fetch(`/api/media/vault/${mediaId}`, { method: "DELETE" });
    set((st) => {
      const takes = st.videoTakes.filter((v) => v.id !== mediaId);
      return {
        videoTakes: takes,
        activeVideoTakeId: st.activeVideoTakeId === mediaId ? takes[0]?.id ?? null : st.activeVideoTakeId,
      };
    });
    await get().refreshVault();
  },

  saveSkill: async (skill) => {
    await fetch("/api/skills", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(skill),
    });
    await get().refreshSkillsAndMemory();
  },

  deleteSkill: async (id) => {
    await fetch(`/api/skills/${id}`, { method: "DELETE" });
    await get().refreshSkillsAndMemory();
  },

  addMemoryEntry: async (content) => {
    await fetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    });
    await get().refreshSkillsAndMemory();
  },

  deleteMemoryEntry: async (id) => {
    await fetch(`/api/memory/${id}`, { method: "DELETE" });
    await get().refreshSkillsAndMemory();
  },
}));
