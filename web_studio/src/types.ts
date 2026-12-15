export type ThemeMode = "light" | "dark";
export type Lang = "en" | "ar";
export type NavSection = "chats" | "projects" | "library" | "customize";
export type ComposerMode = "chat" | "video" | "image";
export type EffortLevel = "low" | "medium" | "high" | "xhigh" | "max";
export type VideoPreset = 1 | 2;
export type VideoAspect = "16:9" | "9:16" | "1:1";
export type VideoCamera = "static" | "zoom_in" | "pan_left" | "orbit";
export type VideoModelId = "rhenium-cinema-stack" | "ltx-2.3-mlx-q4" | "ltx-video-2b" | "wan2.1-t2v-1.3b";
export type ImageModelId =
  | "z-image-turbo-mflux-4bit"
  | "flux2-klein-4b-mflux-4bit"
  | "sdxl-turbo-local"
  | "cartography-50m-v2"
  | "flux-1-schnell-local"
  | "instruct-pix2pix-local";
export type NarratorVoiceId =
  | "ar-SA-HamedNeural"
  | "ar-IQ-BasselNeural"
  | "ar-EG-ShakirNeural"
  | "ar-SA-ZariyahNeural"
  | "piper-ar-kareem";
export type VideoExportPreset = "shorts_reels" | "youtube_1080p" | "square_1080";

export type ActiveStudioSlot =
  | { kind: "none" }
  | { kind: "video"; item: MediaItem; playbackToken: number }
  | { kind: "image"; item: MediaItem; playbackToken: number };

export interface DirectorContractSummary {
  era_classification: string;
  era_tag?: string;
  grounded_entities: string[];
}

export interface VideoJobStatus {
  jobId: string;
  progress: number;
  stage: string;
  stageKey?: string;
  elapsedSec?: number;
  etaSec?: number | null;
  memoryUsedGb?: number;
  memoryTotalGb?: number;
  thermalLevel?: string;
  directorContract?: DirectorContractSummary;
  segmentCount?: number;
  planLabel?: string;
  shotThumbnails?: string[];
  errorCode?: string;
  error?: string;
}

export interface SceneBeat {
  id: string;
  start_sec: number;
  end_sec: number;
  prompt: string;
  camera: VideoCamera;
}

export interface VideoExportResult {
  ok: boolean;
  resolution: string;
  preset?: string | null;
  fps?: number;
  width?: number;
  height?: number;
  duration_sec?: number;
  file_name: string;
  download_url: string;
  size_bytes: number;
}

export interface ModelInfo {
  id: string;
  ollama_tag?: string;
  name: string;
  family: string;
  category: "chat" | "video" | "image" | "audio";
  provider: string;
  ram_gb: number;
  size_bytes?: number;
  parameter_size?: string | null;
  quantization?: string | null;
  fit_18gb?: "optimal" | "tight" | "heavy";
  arabic_fluency?: string;
  arabic_badge?: string;
  mounted_packs?: string[];
  is_coder?: boolean;
  native_think?: boolean;
  status: string;
  weights_installed: boolean;
  runtime_installed?: boolean;
  downloading?: boolean;
  license: string;
  description: string;
  capabilities: string[];
}

export interface HubModelEntry {
  hub_id: string;
  ollama_tag: string;
  fallback_tag?: string;
  name: string;
  provider: string;
  ram_gb: number;
  context_window: string;
  fit_18gb: "optimal" | "tight";
  fit_label: string;
  arabic_fluency: string;
  arabic_badge: string;
  role: string;
  license: string;
  description: string;
  installed: boolean;
  downloading?: boolean;
}

export interface ModelsResponse {
  models: ModelInfo[];
  chat_models: ModelInfo[];
  installed_chat_models?: ModelInfo[];
  hub_catalog?: HubModelEntry[];
  ollama_online: boolean;
  ollama_count: number;
  mlx_runtime_installed: boolean;
  mlx_count: number;
  any_live_llm: boolean;
}

export interface Citation {
  n: number;
  file: string;
  snippet: string;
}

export interface ArtifactItem {
  id: string;
  title: string;
  language: string;
  code: string;
  previousCode?: string;
  artifactId?: string;
  mediaId?: string;
  version?: number;
  pqVerified?: boolean;
  previewUrl?: string;
  storageUrl?: string;
  filename?: string;
}

export interface ToolChip {
  id: string;
  name: string;
  status: "running" | "done" | "error";
  detail?: string;
}

export interface LiveArtifactMeta {
  artifactId: string;
  mediaId?: string;
  title: string;
  filename: string;
  previewUrl: string;
  storageUrl: string;
  bytes: number;
  version?: number;
  pqVerified?: boolean;
  code?: string;
}

export interface DownloadQualityOption {
  format_id: string;
  label: string;
  height: number;
  filesize_bytes?: number | null;
  filesize_label: string;
  kind: string;
}

export interface MessageVariant {
  branchId: string;
  parentBranchId?: string | null;
  content: string;
  thinkingSteps: string[];
  thinkingRaw?: string;
  thinkingElapsedMs?: number;
  tokensPerSec?: number;
  evalCount?: number;
  modelId?: string;
  modelName?: string;
  steered?: boolean;
  citations?: Citation[];
  downloadOptions?: {
    url: string;
    title: string;
    duration_sec?: number | null;
    qualities: DownloadQualityOption[];
  };
  savedMedia?: MediaItem;
  activeDownload?: {
    url: string;
    label?: string;
    percent: number | null;
    status: string;
  };
  downloadError?: {
    url: string;
    format_id?: string;
    message: string;
  };
  offlineInfo?: {
    reason: string;
    message: string;
    commands?: string[];
  };
  toolChips?: ToolChip[];
  liveArtifact?: LiveArtifactMeta;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  variants?: MessageVariant[];
  activeVariant?: number;
  attachments?: { name: string; file_name?: string; staged_id?: string; url: string; contentType?: string }[];
  mediaIds?: string[];
  quotedText?: string;
  isStreaming?: boolean;
  isThinking?: boolean;
}

export interface ConversationSummary {
  id: string;
  title: string;
  pinned: number;
  created_at: number;
  updated_at: number;
  incognito?: boolean;
}

export interface ConversationDetail extends ConversationSummary {
  tree: {
    messages: ChatMessage[];
    projectId?: string | null;
  };
}

export interface MediaItem {
  id: string;
  kind: "video" | "image" | "file";
  media_type?: "download" | "video" | "image" | "no_music" | "file";
  media_domain?: "downloads" | "generated_video" | "generated_image" | "files";
  file_name: string;
  managed_rel_path?: string;
  content_sha256?: string;
  url: string;
  legacy_url?: string;
  prompt: string;
  title?: string;
  user_prompt?: string;
  meta: {
    model_id?: string;
    title?: string;
    user_prompt?: string;
    scene_ir_version?: number;
    world_bible_id?: string;
    source?: string;
    media_type?: string;
    media_subkind?: string;
    quality?: string;
    format_id?: string;
    is_neural?: boolean | null;
    render_mode?: string;
    tier_label?: string;
    aspect?: VideoAspect;
    camera?: VideoCamera;
    seed?: number;
    seed_locked?: boolean;
    duration_sec?: number;
    fps?: number;
    artifact_id?: string;
    display_filename?: string;
    preview_url?: string;
    storage_url?: string;
    media_domain?: string;
    version?: number;
    pq_verified?: boolean;
    pq_seal?: Record<string, unknown> | null;
    motion?: number;
    width?: number;
    height?: number;
    take_number?: number;
    segment_count?: number;
    plan_label?: string;
    scene_beats?: Omit<SceneBeat, "id">[];
    size_bytes?: number;
    original_name?: string;
  };
  favorite: boolean;
  conversation_id?: string | null;
  created_at: number;
}

export interface SlashCommand {
  name: string;
  description: string;
  template: string;
}

export interface Persona {
  name: string;
  rules: string[];
}

export interface UserInstanceProfile {
  density: "airy" | "balanced" | "compact";
  reading_width_px: number;
  font_scale: number;
  font_pairing: "plex-general" | "sf-system" | "serif-editorial";
  theme_schedule: "light" | "dark" | "system" | "sunset";
  accent: "graphite" | "indigo" | "teal" | "crimson" | "amber" | "violet";
  default_effort: EffortLevel;
  hidden_tools: ("attach" | "voice" | "project_context" | "cited_mode" | "compare_models")[];
  personas: Persona[];
  active_persona: string | null;
  commands: SlashCommand[];
}

export interface ProfileDiffItem {
  field: string;
  before: unknown;
  after: unknown;
}

export interface PersonalizeView {
  active_profile: string;
  profiles: string[];
  profile: UserInstanceProfile;
  diff_vs_default: ProfileDiffItem[];
  history_count: number;
  accent_presets: Record<string, { light: string; dark: string }>;
  core: string;
  layer: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  instructions: string;
  created_at: number;
  file_count: number;
  size_bytes: number;
}

export interface ProjectFile {
  id: string;
  name: string;
  size_bytes: number;
  chunks: number;
  sha256: string;
}

export interface ProjectDetail {
  id: string;
  name: string;
  instructions: string;
  created_at: number;
  files: ProjectFile[];
}

export interface ProjectSearchHit {
  n: number;
  file: string;
  chunk: number;
  score: number;
  snippet: string;
}

export interface ProjectInsights {
  files: number;
  chunks: number;
  total_bytes: number;
  by_type: { type: string; files: number }[];
  largest: { name: string; size_bytes: number }[];
  policy_conflicts?: { a: string; b: string }[];
}

export interface SkillItem {
  id: string;
  name: string;
  instruction: string;
  enabled: number;
  created_at: number;
}

export interface MemoryItem {
  id: string;
  content: string;
  source: string;
  created_at: number;
}

export interface FoundationRule {
  id: string;
  title: string;
  content: string;
  category: string;
  pinned: number;
  updated_at: string;
}

export interface LearnedMemoryItem {
  id: string;
  mem_key: string;
  content: string;
  category: string;
  active: number;
  updated_at: string;
}

export interface VaultSkillItem {
  id: string;
  name: string;
  slug: string;
  description: string;
  triggers: string;
  instructions: string;
  enabled: number;
  version: number;
  updated_at: string;
}

export interface PlaybookItem {
  topic: string;
  title: string;
  rules: string[];
  version: number;
  updated_at: string;
}

export interface PrivacyStatus {
  encryption: {
    cipher: string;
    pqc_key_wrap?: string;
    key_bits: number;
    key_store: string;
    vault_locked?: boolean;
  };
  pqc_shield?: {
    enabled: boolean;
    standards: string[];
    hybrid_kem_suite: string;
    hybrid_sig_suite: string;
    liboqs_version: string;
    zeroization: string;
    secure_enclave?: Record<string, unknown>;
    m3_pro_benchmarks?: Record<string, unknown> | null;
  };
  air_gap: {
    bind: string;
    token_required: boolean;
    external_requests: string;
  };
  incognito_active_sessions: number;
  csp: string;
}

export type LibraryItem = MediaItem;

export interface TelemetryData {
  chip: string;
  ram_total_gb: number;
  ram_used_gb: number;
  ram_percent: number;
  free_memory_mb?: number;
  app_rss_mb?: number;
  memory_pressure?: "normal" | "warn" | "critical";
  memory_pressure_level?: number;
  swap_used_mb?: number;
  mps_watermark_ratio?: number;
  active_metal_role?: string | null;
  thermal_state?: string;
  resident_models?: { name: string; size_gb: number }[];
  last_tokens_per_sec?: number;
  last_model?: string;
  keep_alive?: string;
  cpu_percent: number;
  cpu_count: number;
  disk_total_gb: number;
  disk_free_gb: number;
  platform: string;
}

export interface EngineMetricsResponse {
  block2: { available: boolean; data: Record<string, unknown> | null };
  block3: { available: boolean; data: Record<string, unknown> | null };
  note: string;
}

export type ContextPanelState =
  | null
  | { kind: "artifact"; artifact: ArtifactItem }
  | { kind: "thought"; messageId: string }
  | { kind: "video"; mediaId?: string; jobId?: string };
