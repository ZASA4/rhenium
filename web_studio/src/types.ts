export type Lang = "en" | "ar";
export type ThemeMode = "light" | "dark";
export type VideoPreset = "1" | "2";
export type ReasoningEffort = "low" | "medium" | "high" | "max";
export type DockMode = "chat" | "video" | "image";
export type AspectRatio = "16:9" | "9:16" | "1:1";
export type CameraMove = "static" | "zoom_in" | "pan_left" | "orbit";
export type MainView = "chat" | "vault" | "skills" | "self-edit" | "benchmarks";
export type CanvasMode = "code" | "video" | "labs" | "mindmap";
export type ForensicLabId = "repo-xray" | "prompt-compiler" | "privacy-audit" | "agent-autopsy" | "model-diff";

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  category: "chat" | "video" | "image";
  provider: string;
  ram_gb: number;
  size_bytes?: number;
  parameter_size?: string | null;
  quantization?: string | null;
  status: string;
  weights_installed?: boolean;
  license: string;
  description: string;
  capabilities: string[];
}

export interface TelemetryData {
  chip: string;
  ram_total_gb: number;
  ram_used_gb: number;
  ram_percent: number;
  cpu_percent: number;
  cpu_count: number;
  disk_total_gb: number;
  disk_free_gb: number;
  platform: string;
}

export interface OfflineNotice {
  reason: string;
  message: string;
  commands: string[];
}

export interface CodeArtifact {
  id: string;
  title: string;
  language: string;
  content: string;
  originalContent?: string;
}

export interface MediaItem {
  id: string;
  kind: "video" | "image";
  file_name: string;
  url: string;
  prompt: string;
  meta: {
    model_id?: string;
    render_mode?: string;
    is_neural?: boolean;
    aspect?: AspectRatio;
    camera?: CameraMove;
    duration_sec?: number;
    fps?: number;
    width?: number;
    height?: number;
    take_number?: number;
    anchor_image?: string | null;
    size_bytes?: number;
    extended_from?: string;
  };
  conversation_id?: string | null;
  created_at: number;
}

export interface VideoPlaceholder {
  jobId: string;
  prompt: string;
  aspect: AspectRatio;
  camera: CameraMove;
  progress: number;
  stage: string;
  status: "running" | "completed" | "failed";
  media?: MediaItem;
}

export interface MindMapNode {
  id: string;
  kind: "reasoning" | "constraint" | "decision";
  text: string;
  steered?: boolean;
}

export interface AssistantVariant {
  id: string;
  modelId: string;
  effort: ReasoningEffort;
  thinkingSteps: string[];
  thinkingNodes?: MindMapNode[];
  thinkingLiveBuffer?: string;
  thinkingElapsedMs?: number;
  content: string;
  steered?: boolean;
  interrupted?: boolean;
  steeringConstraints?: string[];
  offlineNotice?: OfflineNotice;
  artifact?: CodeArtifact;
  videoJob?: VideoPlaceholder;
  imageMedia?: MediaItem;
  createdAt: number;
}

export interface ChatAttachment {
  name: string;
  kind: "file" | "image" | "url";
  url?: string;
  sizeBytes?: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  attachments?: ChatAttachment[];
  variants?: AssistantVariant[];
  activeVariantIndex?: number;
  createdAt: number;
}

export interface ConversationSummary {
  id: string;
  title: string;
  pinned: number;
  created_at: number;
  updated_at: number;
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

export interface ReplicaSlot {
  name: string;
  role: string;
  exists: boolean;
  read_only?: boolean;
  manifest_sha256?: string;
  file_count?: number;
}
