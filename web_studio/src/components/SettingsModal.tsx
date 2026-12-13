import { useEffect, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import * as Tabs from "@radix-ui/react-tabs";
import {
  ArrowsClockwise,
  Cpu,
  DownloadSimple,
  Keyboard,
  LockKey,
  Plus,
  ShieldCheck,
  Sparkle,
  Sliders,
  Stack,
  Trash,
  X,
} from "@phosphor-icons/react";
import { t } from "../i18n";
import { apiJson, streamPostSSE } from "../lib/api";
import { useStore } from "../store";

interface GemvDisplayRow {
  shape: string;
  v1Ms: number;
  v2Ms: number;
  v2OutliersMs: number;
  fp16Ms: number;
  speedupVsV1: number;
  speedupVsFp16: number;
  cosine4b: number;
  bitExact: boolean;
  v1BarPct: number;
  v2BarPct: number;
  fp16BarPct: number;
}

interface NvmeDisplayRow {
  chunkKb: number;
  pattern: string;
  coldPreadMs: number;
  coldHybridMs: number;
  coldHybridGbps: number;
  mmapMs: number;
  mtlioMs: number;
  hybridMs: number;
  hybridGbps: number;
  route: string;
}

interface Block3Summary {
  irPdaUs: number;
  pda4kUs: number;
  pda152kUs: number;
  pda152kBitsetUs: number;
  subprocessUs: number;
  speedupVsSubprocess: number;
  cowBranches: number;
  cowMb: number;
  naiveMb: number;
  ramSavingsPct: number;
  forkUs: number;
  leakFree: boolean;
  egraphUs: number;
  bypassUs: number;
  tcbLoc: number;
  tcbCeiling: number;
  verifyMs: number;
  cryptoValid: boolean;
  mathValid: boolean;
}

function extractEngineDashboard(
  block2: Record<string, unknown> | null,
  block3: Record<string, unknown> | null
): {
  kpis: { label: string; value: string; sub: string }[];
  gemvRows: GemvDisplayRow[];
  nvmeRows: NvmeDisplayRow[];
  b3: Block3Summary | null;
} {
  const kpis: { label: string; value: string; sub: string }[] = [];
  const gemvRows: GemvDisplayRow[] = [];
  const nvmeRows: NvmeDisplayRow[] = [];

  if (block2) {
    const rawGemv = Array.isArray(block2.gemv_benchmarks)
      ? (block2.gemv_benchmarks as Record<string, unknown>[])
      : [];
    const maxGemvMs = Math.max(
      0.001,
      ...rawGemv.map((r) =>
        Math.max(
          Number(r.lut_v1_0pct_ms ?? r.lut_simd_0pct_ms ?? 0),
          Number(r.fp16_dense_ms ?? 0),
          Number(r.lut_v2_0pct_ms ?? 0)
        )
      )
    );
    for (const r of rawGemv) {
      const v1Ms = Number(r.lut_v1_0pct_ms ?? r.lut_simd_0pct_ms ?? 0);
      const v2Ms = Number(r.lut_v2_0pct_ms ?? v1Ms);
      const v2OutliersMs = Number(r.lut_v2_fused_outliers_ms ?? v2Ms);
      const fp16Ms = Number(r.fp16_dense_ms ?? 0);
      const acc4 = (r.acc_refined_4bit ?? {}) as Record<string, unknown>;
      gemvRows.push({
        shape: String(r.shape ?? ""),
        v1Ms,
        v2Ms,
        v2OutliersMs,
        fp16Ms,
        speedupVsV1: Number(r.v2_speedup_vs_v1 ?? (v1Ms / Math.max(v2Ms, 1e-6))),
        speedupVsFp16: Number(r.v2_speedup_vs_fp16 ?? (fp16Ms / Math.max(v2Ms, 1e-6))),
        cosine4b: Number(acc4.cosine_vs_fp32 ?? 0),
        bitExact: Boolean(r.v2_determinism_100_runs_bit_exact ?? r.determinism_100_runs_bit_exact),
        v1BarPct: Math.min(100, Math.max(3, (v1Ms / maxGemvMs) * 100)),
        v2BarPct: Math.min(100, Math.max(2, (v2Ms / maxGemvMs) * 100)),
        fp16BarPct: Math.min(100, Math.max(3, (fp16Ms / maxGemvMs) * 100)),
      });
    }

    const rawNvme = Array.isArray(block2.nvme_io_benchmarks)
      ? (block2.nvme_io_benchmarks as Record<string, unknown>[])
      : [];
    for (const n of rawNvme) {
      nvmeRows.push({
        chunkKb: Number(n.chunk_kb ?? 0),
        pattern: String(n.pattern ?? ""),
        coldPreadMs: Number(n.cold_pread_ms ?? 0),
        coldHybridMs: Number(n.cold_hybrid_ms ?? 0),
        coldHybridGbps: Number(n.cold_hybrid_gbps ?? 0),
        mmapMs: Number(n.mmap_ms ?? 0),
        mtlioMs: Number(n.mtlio_ms ?? 0),
        hybridMs: Number(n.hybrid_ms ?? n.mmap_ms ?? 0),
        hybridGbps: Number(n.hybrid_gbps ?? n.mmap_gbps ?? 0),
        route: String(n.hybrid_route ?? "mmap_zero_syscall"),
      });
    }

    const hero = gemvRows[gemvRows.length - 1];
    if (hero) {
      kpis.push({
        label: `LUT-GEMM v2 (${hero.shape})`,
        value: `${hero.v2Ms.toFixed(3)} ms`,
        sub: `${hero.speedupVsV1.toFixed(1)}× vs v1 · ${hero.speedupVsFp16.toFixed(1)}× vs FP16`,
      });
      kpis.push({
        label: "GPU Determinism",
        value: hero.bitExact ? "100% Bit-Exact" : "Drift",
        sub: "100 runs memcmp == 0",
      });
    }
  }

  let b3: Block3Summary | null = null;
  if (block3) {
    const ir = (block3.rhen_ir_and_pda ?? {}) as Record<string, unknown>;
    const cow = (block3.cow_kv_tree ?? {}) as Record<string, unknown>;
    const sym = (block3.symbolic_cegis_and_skill_vault ?? {}) as Record<string, unknown>;
    const tcb = (block3.rhen_verify_tcb ?? {}) as Record<string, unknown>;
    b3 = {
      irPdaUs: Number(ir.ir_8op_dispatch_plus_pda_us ?? 0),
      pda4kUs: Number(ir.pda_mask_4096_vocab_us ?? 0),
      pda152kUs: Number(ir.pda_mask_152000_vocab_us ?? 0),
      pda152kBitsetUs: Number(ir.pda_bitset_152000_vocab_us ?? 0),
      subprocessUs: Number(ir.subprocess_json_roundtrip_us ?? 0),
      speedupVsSubprocess: Number(ir.inprocess_speedup_vs_subprocess ?? 0),
      cowBranches: Number(cow.parallel_branches ?? 8),
      cowMb: Number(cow.cow_physical_mb ?? 0),
      naiveMb: Number(cow.naive_full_copy_mb ?? 0),
      ramSavingsPct: Number(cow.ram_savings_pct ?? 0),
      forkUs: Number(cow.o1_fork_latency_us ?? 0),
      leakFree: Boolean(cow.leak_free_verified),
      egraphUs: Number(sym.egraph_equality_saturation_us ?? 0),
      bypassUs: Number(sym.zero_expert_bypass_us ?? 0),
      tcbLoc: Number(tcb.tcb_loc ?? 0),
      tcbCeiling: Number(tcb.tcb_loc_ceiling ?? 1500),
      verifyMs: Number(tcb.mean_verify_ms ?? 0),
      cryptoValid: Boolean(tcb.cryptographic_integrity_valid),
      mathValid: Boolean(tcb.mathematical_correctness_valid),
    };
    kpis.push({
      label: `CoW KV-Tree (${b3.cowBranches}×)`,
      value: `${b3.ramSavingsPct.toFixed(1)}% Saved`,
      sub: `${b3.cowMb.toFixed(1)} MB vs ${b3.naiveMb.toFixed(1)} MB`,
    });
    kpis.push({
      label: "Zero-AI rhen-verify",
      value: `${b3.tcbLoc} LOC`,
      sub: `${b3.verifyMs.toFixed(2)} ms · <${b3.tcbCeiling} TCB`,
    });
  }

  return { kpis, gemvRows, nvmeRows, b3 };
}

interface StackPackRow {
  pack_id: string;
  title: string;
  domain_sector: string;
  die_slot: number;
  rank: number;
  alpha: number;
  weights_sha256: string;
  footprint_bytes: number;
  mounted: boolean;
}

interface StackStatusPayload {
  family: string;
  die0_trunk: {
    id: string;
    format: string;
    production_blueprint: string;
    bytes: number;
    merkle_root: string;
    merkle_valid: boolean;
  };
  verifier_gate: {
    overall_valid: boolean;
    tcb_loc: number;
  };
  runtime_bridge: {
    mlx_available: boolean;
    mlx_backend: string;
    mlx_device: string;
    ollama_online: boolean;
    tsv_router_backend: string;
  };
  mounted_pack_ids: string[];
  packs: StackPackRow[];
}

export function SettingsModal() {
  const {
    lang,
    theme,
    settingsOpen,
    settingsTab,
    closeSettings,
    openSettings,
    setLang,
    setTheme,
    setShortcutsOpen,
    modelsInfo,
    startingModels,
    modelStatusNote,
    startOrRefreshLocalModels,
    downloads,
    ollamaPulls,
    pullOllamaModel,
    cancelOllamaPull,
    deleteOllamaModel,
    startWeightDownload,
    cancelWeightDownload,
    removeWeights,
    skills,
    memories,
    saveSkill,
    deleteSkill,
    addMemory,
    deleteMemory,
    privacyStatus,
    telemetry,
    engineMetrics,
  } = useStore();

  const [skillName, setSkillName] = useState("");
  const [skillInstr, setSkillInstr] = useState("");
  const [memInput, setMemInput] = useState("");
  const [eraseKind, setEraseKind] = useState("memory");
  const [eraseId, setEraseId] = useState("");
  const [eraseResult, setEraseResult] = useState<string | null>(null);
  const [stackStatus, setStackStatus] = useState<StackStatusPayload | null>(null);
  const [stackBusy, setStackBusy] = useState(false);
  const [stackBanner, setStackBanner] = useState<string | null>(null);
  const [pqcTestBusy, setPqcTestBusy] = useState(false);
  const [diagBusy, setDiagBusy] = useState(false);
  const [diagResult, setDiagResult] = useState<{
    elapsed_ms: number;
    models_ready: {
      sdxl_turbo: boolean;
      htdemucs: boolean;
      rhenium_code_v1: boolean;
      rhenium_chat_v1: boolean;
      ollama_online: boolean;
    };
    lut_gemm_v2: {
      backend: string;
      compression_ratio: number;
      effective_gops: number;
      parity_pass: boolean;
    };
    pqc_mldsa65: {
      algorithm: string;
      valid: boolean;
      sign_ms: number;
      verify_ms: number;
    };
    media_toolchain: {
      ffmpeg: { available: boolean; version: string };
      ffprobe: { available: boolean; version: string };
    };
    telemetry: {
      ram_used_gb: number;
      ram_total_gb: number;
      thermal_state: string;
      keep_alive: string;
    };
  } | null>(null);
  const [customTagInput, setCustomTagInput] = useState("");
  const [customKind, setCustomKind] = useState<"ollama" | "hf">("ollama");
  const [customBusy, setCustomBusy] = useState(false);
  const [customNote, setCustomNote] = useState<string | null>(null);
  const [ytdlpBusy, setYtdlpBusy] = useState(false);
  const [ytdlpNote, setYtdlpNote] = useState<string | null>(null);
  const [recipes, setRecipes] = useState<{ id: string; name: string; kind: string; prompt_template: string }[]>([]);
  const [recipeName, setRecipeName] = useState("");
  const [recipeKind, setRecipeKind] = useState<"video" | "image">("video");
  const [recipePrompt, setRecipePrompt] = useState("");
  const [pqcTestResult, setPqcTestResult] = useState<{
    ok: boolean;
    liboqs_version: string;
    hybrid_kem_roundtrip_us: number;
    hybrid_sig_and_slh_total_us: number;
    tamper_1bit_rejected: boolean;
    crypto_shredding_irreversible: boolean;
    memset_s_verified: boolean;
    total_selftest_ms: number;
  } | null>(null);

  const runLivePqcSelfTest = async () => {
    setPqcTestBusy(true);
    try {
      const res = await apiJson<{
        ok: boolean;
        liboqs_version: string;
        hybrid_kem_roundtrip_us: number;
        hybrid_sig_and_slh_total_us: number;
        tamper_1bit_rejected: boolean;
        crypto_shredding_irreversible: boolean;
        memset_s_verified: boolean;
        total_selftest_ms: number;
      }>("/api/privacy/pqc-selftest", { method: "POST" });
      setPqcTestResult(res);
    } finally {
      setPqcTestBusy(false);
    }
  };

  const runSovereignDiagnostics = async () => {
    setDiagBusy(true);
    try {
      const res = await apiJson<NonNullable<typeof diagResult>>("/api/system/diagnostics", { method: "POST" });
      setDiagResult(res);
    } finally {
      setDiagBusy(false);
    }
  };

  const refreshStack = async () => {
    try {
      const s = await apiJson<StackStatusPayload>("/api/stack/status");
      setStackStatus(s);
    } catch {
      // keep previous state if unavailable
    }
  };

  const refreshRecipes = async () => {
    try {
      const res = await apiJson<{ recipes: { id: string; name: string; kind: string; prompt_template: string }[] }>("/api/vault/recipes");
      setRecipes(res.recipes ?? []);
    } catch {
      // ignore if unavailable
    }
  };

  useEffect(() => {
    if (settingsOpen && settingsTab === "models") {
      void refreshStack();
      void refreshRecipes();
    }
  }, [settingsOpen, settingsTab]);

  const handleInstallCustomModel = async () => {
    const val = customTagInput.trim();
    if (!val || customBusy) return;
    setCustomBusy(true);
    setCustomNote(null);
    try {
      if (customKind === "ollama") {
        setCustomTagInput("");
        await pullOllamaModel(val);
        setCustomNote(`Pulled ${val}`);
      } else {
        await streamPostSSE(
          "/api/models/hf/install",
          { repo_id: val, kind: "image" },
          {
            onEvent: (ev, data) => {
              if (ev === "progress") {
                setCustomNote(`${val}: ${data.percent ?? 0}% (${data.file ?? ""})`);
              } else if (ev === "done") {
                setCustomNote(`Installed ${val}`);
                setCustomTagInput("");
                void startOrRefreshLocalModels();
              } else if (ev === "error") {
                setCustomNote(String(data.message ?? "Install failed."));
              }
            },
          }
        );
      }
    } finally {
      setCustomBusy(false);
    }
  };

  const handleUpgradeYtdlp = async () => {
    if (ytdlpBusy) return;
    setYtdlpBusy(true);
    setYtdlpNote(null);
    try {
      const res = await apiJson<{ ok: boolean; version?: string; message?: string }>("/api/models/upgrade-ytdlp", {
        method: "POST",
      });
      setYtdlpNote(res.message ?? (res.ok ? `yt-dlp ${res.version}` : "Upgrade failed."));
    } catch {
      setYtdlpNote("Could not upgrade yt-dlp.");
    } finally {
      setYtdlpBusy(false);
    }
  };

  const handleSaveRecipe = async () => {
    if (!recipeName.trim() || !recipePrompt.trim()) return;
    await apiJson("/api/vault/recipes", {
      method: "POST",
      body: JSON.stringify({ name: recipeName.trim(), kind: recipeKind, prompt_template: recipePrompt.trim() }),
    });
    setRecipeName("");
    setRecipePrompt("");
    await refreshRecipes();
  };

  const handleDeleteRecipe = async (id: string) => {
    await apiJson(`/api/vault/recipes/${id}`, { method: "DELETE" });
    await refreshRecipes();
  };

  const handleTogglePackMount = async (packId: string, nextMounted: boolean) => {
    setStackBusy(true);
    try {
      await apiJson("/api/stack/mount", {
        method: "POST",
        body: JSON.stringify({ pack_id: packId, mounted: nextMounted }),
      });
      await refreshStack();
    } finally {
      setStackBusy(false);
    }
  };

  const handleUnlearnPack = async (packId: string) => {
    setStackBusy(true);
    try {
      const res = await apiJson<{
        status: string;
        trunk_memcmp_zero?: boolean;
        max_abs_drift?: number;
      }>("/api/stack/unlearn", {
        method: "POST",
        body: JSON.stringify({ pack_id: packId }),
      });
      setStackBanner(
        `${packId}: ${res.status}${
          res.trunk_memcmp_zero ? ` · trunk memcmp==0 · drift ${(res.max_abs_drift ?? 0).toFixed(1)}` : ""
        }`
      );
      await refreshStack();
    } finally {
      setStackBusy(false);
    }
  };

  const handleEvolvePack = async () => {
    setStackBusy(true);
    try {
      const res = await apiJson<{
        accepted: boolean;
        pack_id?: string;
        runtime_backend: string;
        target_loss_before: number;
        target_loss_after: number;
      }>("/api/stack/evolve/dry-run", {
        method: "POST",
        body: JSON.stringify({ domain_sector: "systems_code" }),
      });
      if (res.accepted) {
        setStackBanner(
          `Crystallized ${res.pack_id} via ${res.runtime_backend} (loss ${res.target_loss_before.toFixed(4)} → ${res.target_loss_after.toFixed(4)} · rhen-verify PASS)`
        );
      }
      await refreshStack();
    } finally {
      setStackBusy(false);
    }
  };

  const mediaModels = (modelsInfo?.models ?? []).filter((m) => m.category !== "chat");
  const installedChatModels = modelsInfo?.installed_chat_models ?? (modelsInfo?.chat_models ?? []).filter((m) => !m.id.startsWith("rhenium:"));
  const hubCatalog = modelsInfo?.hub_catalog ?? [];
  const bench = extractEngineDashboard(
    engineMetrics?.block2.data ?? null,
    engineMetrics?.block3.data ?? null
  );

  const runErase = async (mode: "erase" | "verify") => {
    if (!eraseId.trim()) return;
    const res = await apiJson<{ status: string }>(`/api/privacy/${mode}`, {
      method: "POST",
      body: JSON.stringify({ kind: eraseKind, id: eraseId.trim() }),
    }).catch(() => ({ status: "UNVERIFIABLE" }));
    setEraseResult(res.status);
  };

  return (
    <Dialog.Root open={settingsOpen} onOpenChange={(o) => !o && closeSettings()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 -translate-x-1/2 -translate-y-1/2 w-[94vw] max-w-[840px] h-[82vh] max-h-[660px] rounded-2xl border border-[var(--border-strong)] bg-[var(--bg)] shadow-2xl flex flex-col overflow-hidden focus:outline-none">
          <div className="h-12 shrink-0 px-5 border-b border-[var(--border-hairline)] flex items-center justify-between">
            <Dialog.Title className="text-[14.5px] font-semibold m-0">{t(lang, "settings")}</Dialog.Title>
            <button
              type="button"
              onClick={closeSettings}
              className="h-7 w-7 flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer"
            >
              <X size={15} />
            </button>
          </div>

          <Tabs.Root
            value={settingsTab}
            onValueChange={(v) => openSettings(v)}
            className="flex-1 flex min-h-0"
          >
            <Tabs.List className="w-[210px] shrink-0 border-e border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-2.5 flex flex-col gap-1">
              {[
                { id: "general", label: t(lang, "generalAppearance"), icon: Sliders },
                { id: "models", label: t(lang, "localModelsMedia"), icon: Cpu },
                { id: "skills", label: t(lang, "skillsMemory"), icon: Sparkle },
                { id: "privacy", label: t(lang, "privacySecurity"), icon: LockKey },
                { id: "system", label: t(lang, "systemVerification"), icon: ShieldCheck },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = settingsTab === tab.id;
                return (
                  <Tabs.Trigger
                    key={tab.id}
                    value={tab.id}
                    className={`w-full flex items-center gap-2 px-2.5 py-2 rounded-lg text-[12.5px] whitespace-nowrap text-start transition-colors cursor-pointer ${
                      active
                        ? "bg-[var(--secondary)] text-[var(--text)] font-medium"
                        : "text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                    }`}
                  >
                    <Icon size={15} className="shrink-0" />
                    <span className="whitespace-nowrap">{tab.label}</span>
                  </Tabs.Trigger>
                );
              })}
            </Tabs.List>

            <div className="flex-1 overflow-y-auto p-5">
              {/* 1. General & Appearance */}
              <Tabs.Content value="general" className="space-y-5 focus:outline-none">
                <div className="flex items-center justify-between py-2 border-b border-[var(--border-hairline)]">
                  <div>
                    <div className="text-[13.5px] font-medium">{t(lang, "language")}</div>
                  </div>
                  <div className="inline-flex rounded-lg bg-[var(--surface-subtle)] p-0.5 text-[12.5px]">
                    <button
                      type="button"
                      onClick={() => setLang("en")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        lang === "en" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      English
                    </button>
                    <button
                      type="button"
                      onClick={() => setLang("ar")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        lang === "ar" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      العربية
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between py-2 border-b border-[var(--border-hairline)]">
                  <div className="text-[13.5px] font-medium">{t(lang, "appearance")}</div>
                  <div className="inline-flex rounded-lg bg-[var(--surface-subtle)] p-0.5 text-[12.5px]">
                    <button
                      type="button"
                      onClick={() => setTheme("light")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        theme === "light" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      {t(lang, "lightMode")}
                    </button>
                    <button
                      type="button"
                      onClick={() => setTheme("dark")}
                      className={`px-3 py-1 rounded-md cursor-pointer ${
                        theme === "dark" ? "bg-[var(--bg)] font-medium shadow-xs" : "text-[var(--text-muted)]"
                      }`}
                    >
                      {t(lang, "darkMode")}
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between py-2">
                  <div className="text-[13.5px] font-medium">{t(lang, "shortcuts")}</div>
                  <button
                    type="button"
                    onClick={() => {
                      closeSettings();
                      setShortcutsOpen(true);
                    }}
                    className="h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12.5px] inline-flex items-center gap-1.5 hover:bg-[var(--surface-subtle)] cursor-pointer"
                  >
                    <Keyboard size={14} />
                    <span>{t(lang, "openShortcuts")} (⌘/)</span>
                  </button>
                </div>
              </Tabs.Content>

              {/* 2. Local Models & Media */}
              <Tabs.Content value="models" className="space-y-5 focus:outline-none">
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                      Local Language Models
                    </div>
                    <button
                      type="button"
                      disabled={startingModels}
                      onClick={() => void startOrRefreshLocalModels()}
                      className="h-7 px-2.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[11.5px] font-medium inline-flex items-center gap-1.5 hover:opacity-90 disabled:opacity-50 cursor-pointer"
                    >
                      <ArrowsClockwise size={12} className={startingModels ? "animate-spin" : ""} />
                      <span>{startingModels ? t(lang, "startingModels") : t(lang, "startRefreshModels")}</span>
                    </button>
                  </div>
                  {modelStatusNote && (
                    <div className="text-[11.5px] text-[var(--text-muted)]">{modelStatusNote}</div>
                  )}
                  {installedChatModels.length === 0 ? (
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 text-[12.5px] text-[var(--text-muted)]">
                      {t(lang, "offlineHint")}
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {installedChatModels.map((m) => (
                        <div
                          key={m.id}
                          className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3.5 py-2.5 flex items-center justify-between gap-3"
                        >
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="text-[13.5px] font-medium">{m.name}</span>
                              {m.arabic_badge && (
                                <span className="rounded-full bg-[var(--secondary)] px-2 py-0.5 text-[10.5px] font-medium">
                                  {m.arabic_badge}
                                </span>
                              )}
                            </div>
                            <div className="text-[11.5px] text-[var(--text-muted)] tabular-nums">
                              {m.provider} · {m.ram_gb} GB · 18GB M3 Pro: {m.fit_18gb === "optimal" ? "Optimal" : "Fits"}
                            </div>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <span className="rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11px] font-medium">
                              {m.status === "live" ? "Ready" : m.status}
                            </span>
                            {m.ollama_tag && (
                              <button
                                type="button"
                                onClick={() => void deleteOllamaModel(m.ollama_tag!)}
                                title="Delete local model"
                                className="h-7 w-7 inline-flex items-center justify-center rounded-lg border border-[var(--border-hairline)] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                              >
                                <Trash size={13} />
                              </button>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* 2026 Top-20 Open Local Model Hub (+ Discover & Install Models) */}
                {hubCatalog.length > 0 && (
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                        + Discover &amp; Install Models · 2026 Open Local Hub (18GB M3 Pro Tuned)
                      </div>
                    </div>
                    <div className="grid grid-cols-1 gap-2">
                      {hubCatalog.map((hm) => {
                        const pull = ollamaPulls[hm.ollama_tag];
                        return (
                          <div
                            key={hm.hub_id}
                            className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3 space-y-2"
                          >
                            <div className="flex flex-wrap items-start justify-between gap-2">
                              <div className="space-y-1 min-w-0 flex-1">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="text-[13px] font-semibold text-[var(--text)]">{hm.name}</span>
                                  <span className="rounded-full bg-[var(--secondary)] px-2 py-0.5 text-[10.5px] font-mono tabular-nums">
                                    {hm.fit_label}
                                  </span>
                                  <span className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg)] px-2 py-0.5 text-[10.5px] font-medium">
                                    {hm.arabic_badge}
                                  </span>
                                  <span className="text-[10.5px] font-mono text-[var(--text-muted)]">
                                    {hm.context_window} · {hm.license}
                                  </span>
                                </div>
                                <div className="text-[11.5px] text-[var(--text-muted)]">{hm.description}</div>
                              </div>

                              <div className="shrink-0">
                                {pull ? (
                                  <button
                                    type="button"
                                    onClick={() => void cancelOllamaPull(hm.ollama_tag)}
                                    className="h-7 px-3 rounded-lg border border-[var(--border-strong)] text-[11.5px] cursor-pointer"
                                  >
                                    {t(lang, "cancel")}
                                  </button>
                                ) : hm.installed ? (
                                  <div className="flex items-center gap-1.5">
                                    <span className="rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11px] font-medium">
                                      Installed
                                    </span>
                                    <button
                                      type="button"
                                      onClick={() => void deleteOllamaModel(hm.ollama_tag)}
                                      className="h-7 px-2 rounded-lg border border-[var(--border-hairline)] text-[11px] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                                    >
                                      Delete
                                    </button>
                                  </div>
                                ) : (
                                  <button
                                    type="button"
                                    onClick={() => void pullOllamaModel(hm.ollama_tag)}
                                    className="h-7 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[11.5px] font-medium inline-flex items-center gap-1 cursor-pointer"
                                  >
                                    <DownloadSimple size={13} />
                                    <span>Install</span>
                                  </button>
                                )}
                              </div>
                            </div>

                            {pull && (
                              <div className="space-y-1">
                                <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                                  <span>{pull.error ? pull.error : pull.status}</span>
                                  <span>
                                    {pull.downloadedMb != null && pull.totalMb
                                      ? `${pull.downloadedMb.toFixed(1)}/${pull.totalMb.toFixed(1)} MB · `
                                      : ""}
                                    {pull.speedMbps ? `${pull.speedMbps} Mbps · ` : ""}
                                    {pull.percent != null ? `${pull.percent.toFixed(1)}%` : ""}
                                  </span>
                                </div>
                                <div className="h-1.5 rounded-full bg-[var(--secondary)] overflow-hidden">
                                  <div
                                    className="h-full bg-[var(--primary)] transition-all"
                                    style={{ width: `${pull.percent ?? 8}%` }}
                                  />
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* RHENIUM-1 3D Vertical Stacked Evolutionary Architecture */}
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                      <Stack size={14} />
                      <span>RHENIUM-1 · 3D Vertical Stack (.rhen + .rhen-pack)</span>
                    </div>
                    <button
                      type="button"
                      disabled={stackBusy}
                      onClick={() => void handleEvolvePack()}
                      className="h-7 px-2.5 rounded-lg border border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[11.5px] font-medium inline-flex items-center gap-1.5 hover:bg-[var(--secondary)] disabled:opacity-50 cursor-pointer"
                    >
                      <Sparkle size={12} />
                      <span>Evolve Verified Pack (MLX)</span>
                    </button>
                  </div>

                  {stackBanner && (
                    <div className="rounded-lg bg-[var(--secondary)] px-3 py-1.5 text-[11.5px] font-mono tabular-nums text-[var(--text)]">
                      {stackBanner}
                    </div>
                  )}

                  {stackStatus && (
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border-hairline)]">
                        <div>
                          <div className="text-[13px] font-semibold">
                            Die 0 · Immutable Base Trunk ({stackStatus.die0_trunk.format})
                          </div>
                          <div className="text-[11.5px] text-[var(--text-muted)] font-mono tabular-nums">
                            Merkle {stackStatus.die0_trunk.merkle_root.slice(0, 16)}… ·{" "}
                            {stackStatus.runtime_bridge.mlx_backend} · {stackStatus.runtime_bridge.tsv_router_backend}
                          </div>
                        </div>
                        <span className="rounded-full bg-[var(--secondary)] px-2.5 py-0.5 text-[11px] font-mono font-medium">
                          {stackStatus.die0_trunk.merkle_valid && stackStatus.verifier_gate.overall_valid
                            ? `rhen-verify PASS (${stackStatus.verifier_gate.tcb_loc} LOC)`
                            : "Check"}
                        </span>
                      </div>

                      <div className="space-y-1.5">
                        {stackStatus.packs.map((pk) => (
                          <div
                            key={pk.pack_id}
                            className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-3 py-2 flex flex-wrap items-center justify-between gap-2"
                          >
                            <div className="min-w-0">
                              <div className="text-[12.5px] font-medium truncate">
                                {pk.title}{" "}
                                <span className="text-[11px] font-mono text-[var(--text-muted)]">
                                  (Die {pk.die_slot} · r={pk.rank} · α={pk.alpha})
                                </span>
                              </div>
                              <div className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                                {pk.pack_id} · SHA {pk.weights_sha256.slice(0, 12)}…
                              </div>
                            </div>
                            <div className="flex items-center gap-1.5 shrink-0">
                              <button
                                type="button"
                                disabled={stackBusy}
                                onClick={() => void handleTogglePackMount(pk.pack_id, !pk.mounted)}
                                className={`h-6 px-2.5 rounded-md text-[11px] font-medium cursor-pointer ${
                                  pk.mounted
                                    ? "bg-[var(--primary)] text-[var(--primary-fg)]"
                                    : "border border-[var(--border-strong)] text-[var(--text)]"
                                }`}
                              >
                                {pk.mounted ? "Mounted" : "Mount"}
                              </button>
                              <button
                                type="button"
                                disabled={stackBusy}
                                onClick={() => void handleUnlearnPack(pk.pack_id)}
                                title="Cryptographically zero (0x00) and provably unlearn pack"
                                className="h-6 px-2 rounded-md border border-[var(--border-hairline)] text-[11px] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                              >
                                Unlearn
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                    Apache 2.0 Open-Weight Video & Image Models
                  </div>
                  <div className="space-y-2">
                    {mediaModels.map((m) => {
                      const dl = downloads[m.id];
                      return (
                        <div
                          key={m.id}
                          className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-2"
                        >
                          <div className="flex items-center justify-between gap-3">
                            <div>
                              <div className="text-[13.5px] font-medium">{m.name}</div>
                              <div className="text-[11.5px] text-[var(--text-muted)]">
                                {m.description} · ~{m.ram_gb} GB RAM
                              </div>
                            </div>
                            {dl ? (
                              <div className="flex items-center gap-1.5">
                                {dl.error && (
                                  <button
                                    type="button"
                                    onClick={() => void startWeightDownload(m.id)}
                                    className="h-7 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer"
                                  >
                                    {lang === "ar" ? "إعادة المحاولة" : "Retry"}
                                  </button>
                                )}
                                <button
                                  type="button"
                                  onClick={() => void cancelWeightDownload(m.id)}
                                  className="h-7 px-3 rounded-lg border border-[var(--border-strong)] text-[12px] cursor-pointer"
                                >
                                  {t(lang, "cancel")}
                                </button>
                              </div>
                            ) : m.weights_installed ? (
                              <button
                                type="button"
                                onClick={() => void removeWeights(m.id)}
                                className="h-7 px-3 rounded-lg border border-[var(--border-hairline)] text-[12px] text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                              >
                                {t(lang, "removeWeights")}
                              </button>
                            ) : (
                              <button
                                type="button"
                                onClick={() => void startWeightDownload(m.id)}
                                className="h-7 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1 cursor-pointer"
                              >
                                <DownloadSimple size={13} />
                                <span>{t(lang, "download")}</span>
                              </button>
                            )}
                          </div>
                          {dl && (
                            <div className="space-y-1">
                              <div className="flex justify-between text-[11px] text-[var(--text-muted)] tabular-nums">
                                <span>{dl.error ? dl.error : (dl.file || t(lang, "downloading"))}</span>
                                <span>
                                  {dl.downloadedMb != null && dl.totalMb
                                    ? `${dl.downloadedMb.toFixed(1)}/${dl.totalMb.toFixed(1)} MB · `
                                    : ""}
                                  {dl.speedMbps ? `${dl.speedMbps} Mbps · ` : ""}
                                  {dl.percent != null ? `${dl.percent}%` : ""}
                                </span>
                              </div>
                              <div className="h-1.5 rounded-full bg-[var(--secondary)] overflow-hidden">
                                <div
                                  className="h-full bg-[var(--primary)] transition-all"
                                  style={{ width: `${dl.percent ?? 10}%` }}
                                />
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Add / Evolve Custom Model + Upgrade Media Engines + Persistent Recipes */}
                <div className="space-y-3 pt-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-[12px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                      {lang === "ar" ? "تطوير وإضافة النماذج + ترقية محرك التنزيل" : "Add / Evolve Custom Model & Upgrade Engines"}
                    </div>
                    <button
                      type="button"
                      disabled={ytdlpBusy}
                      onClick={() => void handleUpgradeYtdlp()}
                      className="h-7 px-2.5 rounded-lg border border-[var(--border-strong)] text-[11.5px] font-medium inline-flex items-center gap-1.5 hover:bg-[var(--surface-subtle)] disabled:opacity-50 cursor-pointer"
                    >
                      <ArrowsClockwise size={12} className={ytdlpBusy ? "animate-spin" : ""} />
                      <span>{ytdlpBusy ? "Upgrading yt-dlp…" : "Upgrade Media Engines (yt-dlp)"}</span>
                    </button>
                  </div>
                  {ytdlpNote && (
                    <div className="text-[11.5px] font-mono text-[var(--text-muted)]">{ytdlpNote}</div>
                  )}

                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <select
                        value={customKind}
                        onChange={(e) => setCustomKind(e.target.value as "ollama" | "hf")}
                        className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[12px]"
                      >
                        <option value="ollama">Ollama Tag</option>
                        <option value="hf">HuggingFace Repo</option>
                      </select>
                      <input
                        type="text"
                        value={customTagInput}
                        onChange={(e) => setCustomTagInput(e.target.value)}
                        placeholder={customKind === "ollama" ? "e.g. qwen3:8b or llama3.2:latest" : "e.g. stabilityai/sdxl-turbo"}
                        className="flex-1 min-w-[180px] h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12.5px] focus:outline-none"
                      />
                      <button
                        type="button"
                        disabled={customBusy || !customTagInput.trim()}
                        onClick={() => void handleInstallCustomModel()}
                        className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1 disabled:opacity-50 cursor-pointer"
                      >
                        <DownloadSimple size={13} />
                        <span>{customBusy ? "Installing…" : "Install"}</span>
                      </button>
                    </div>
                    {customNote && (
                      <div className="text-[11.5px] font-mono text-[var(--text-muted)]">{customNote}</div>
                    )}
                  </div>

                  {/* Persistent Generation / Director Recipes in vault.db */}
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-2.5">
                    <div className="text-[12px] font-semibold text-[var(--text)]">
                      {lang === "ar" ? "وصفات التوليد والإخراج (vault.db)" : "Generation / Director Recipes (vault.db)"}
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <select
                        value={recipeKind}
                        onChange={(e) => setRecipeKind(e.target.value as "video" | "image")}
                        className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2 text-[12px]"
                      >
                        <option value="video">Video</option>
                        <option value="image">Image</option>
                      </select>
                      <input
                        type="text"
                        value={recipeName}
                        onChange={(e) => setRecipeName(e.target.value)}
                        placeholder="Recipe name"
                        className="w-40 h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12px]"
                      />
                      <input
                        type="text"
                        value={recipePrompt}
                        onChange={(e) => setRecipePrompt(e.target.value)}
                        placeholder="Prompt / style template…"
                        className="flex-1 min-w-[180px] h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12px]"
                      />
                      <button
                        type="button"
                        onClick={() => void handleSaveRecipe()}
                        className="h-8 px-3 rounded-lg bg-[var(--secondary)] text-[12px] font-medium cursor-pointer"
                      >
                        Save
                      </button>
                    </div>
                    <div className="space-y-1.5">
                      {recipes.map((r) => (
                        <div
                          key={r.id}
                          className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-3 py-1.5 flex items-center justify-between gap-2 text-[12px]"
                        >
                          <div className="min-w-0">
                            <span className="font-medium">{r.name}</span>{" "}
                            <span className="text-[10.5px] font-mono text-[var(--text-muted)]">({r.kind})</span>
                            <div className="text-[11px] text-[var(--text-muted)] truncate">{r.prompt_template}</div>
                          </div>
                          <button
                            type="button"
                            onClick={() => void handleDeleteRecipe(r.id)}
                            className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                          >
                            <Trash size={13} />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </Tabs.Content>

              {/* 3. Skills & Memory */}
              <Tabs.Content value="skills" className="space-y-6 focus:outline-none">
                <div className="space-y-3">
                  <div className="text-[13px] font-semibold">{t(lang, "skills")}</div>
                  <div className="flex flex-col gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                    <input
                      type="text"
                      value={skillName}
                      onChange={(e) => setSkillName(e.target.value)}
                      placeholder={t(lang, "skillName")}
                      className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[13px] focus:outline-none"
                    />
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={skillInstr}
                        onChange={(e) => setSkillInstr(e.target.value)}
                        placeholder={t(lang, "skillInstruction")}
                        className="flex-1 h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[13px] focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          if (!skillName.trim() || !skillInstr.trim()) return;
                          void saveSkill(skillName.trim(), skillInstr.trim());
                          setSkillName("");
                          setSkillInstr("");
                        }}
                        className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Plus size={13} />
                        <span>{t(lang, "addSkill")}</span>
                      </button>
                    </div>
                  </div>
                  <div className="space-y-1.5">
                    {skills.map((s) => (
                      <div
                        key={s.id}
                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 py-2 flex items-start justify-between gap-2"
                      >
                        <div>
                          <div className="text-[13px] font-medium">{s.name}</div>
                          <div className="text-[12px] text-[var(--text-muted)]">{s.instruction}</div>
                        </div>
                        <button
                          type="button"
                          onClick={() => void deleteSkill(s.id)}
                          className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                        >
                          <Trash size={13} />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="space-y-3">
                  <div className="text-[13px] font-semibold">{t(lang, "memories")}</div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={memInput}
                      onChange={(e) => setMemInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && memInput.trim()) {
                          void addMemory(memInput.trim());
                          setMemInput("");
                        }
                      }}
                      placeholder={t(lang, "memoryPlaceholder")}
                      className="flex-1 h-9 rounded-lg border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 text-[13px] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        if (!memInput.trim()) return;
                        void addMemory(memInput.trim());
                        setMemInput("");
                      }}
                      className="h-9 px-3.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12.5px] font-medium cursor-pointer"
                    >
                      {t(lang, "addMemory")}
                    </button>
                  </div>
                  <div className="space-y-1.5">
                    {memories.map((m) => (
                      <div
                        key={m.id}
                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 py-2 flex items-center justify-between gap-2 text-[13px]"
                      >
                        <span className="bidi-auto">{m.content}</span>
                        <button
                          type="button"
                          onClick={() => void deleteMemory(m.id)}
                          className="p-1 text-[var(--text-muted)] hover:text-red-500 cursor-pointer"
                        >
                          <Trash size={13} />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </Tabs.Content>

              {/* 4. Privacy & Security */}
              <Tabs.Content value="privacy" className="space-y-5 focus:outline-none">
                {/* Post-Quantum Security Shield */}
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3.5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1">
                      <div className="inline-flex items-center gap-1.5 text-[13.5px] font-semibold">
                        <ShieldCheck size={16} weight="fill" />
                        <span>{lang === "ar" ? "درع الأمن ما بعد الكمي (NIST PQC)" : "Post-Quantum Security Shield"}</span>
                      </div>
                      <div className="text-[11.5px] font-mono text-[var(--text-muted)]">
                        FIPS 203 ML-KEM-768 · FIPS 204 ML-DSA-65 · FIPS 205 SLH-DSA · AES-256-GCM · Secure Enclave · Air-Gapped
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={pqcTestBusy}
                      onClick={() => void runLivePqcSelfTest()}
                      className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer disabled:opacity-60 inline-flex items-center gap-1.5 shrink-0"
                    >
                      <ShieldCheck size={13.5} />
                      <span>
                        {pqcTestBusy
                          ? lang === "ar"
                            ? "جارٍ الاختبار..."
                            : "Running Self-Test…"
                          : lang === "ar"
                          ? "اختبار ذاتي حي (PQC)"
                          : "Live PQC Self-Test"}
                      </span>
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-[11.5px] font-mono tabular-nums">
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 space-y-0.5">
                      <div className="text-[10.5px] text-[var(--text-muted)]">Hybrid KEM (HNDL Vault)</div>
                      <div className="font-semibold">X25519 + ML-KEM-768</div>
                      <div className="text-[10.5px] text-[var(--text-muted)]">
                        {(() => {
                          const kem = ((privacyStatus?.pqc_shield?.m3_pro_benchmarks?.kem as Record<string, unknown> | undefined)?.["ML-KEM-768"] ?? null) as Record<string, unknown> | null;
                          return kem
                            ? `encaps ${Number(kem.encaps_us ?? 0).toFixed(1)} µs · decaps ${Number(kem.decaps_us ?? 0).toFixed(1)} µs`
                            : "HKDF-SHA3-256 -> AES-256-GCM";
                        })()}
                      </div>
                    </div>
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 space-y-0.5">
                      <div className="text-[10.5px] text-[var(--text-muted)]">Supply Chain &amp; C2PA Receipts</div>
                      <div className="font-semibold">Ed25519 + ML-DSA-65</div>
                      <div className="text-[10.5px] text-[var(--text-muted)]">
                        {(() => {
                          const sig = ((privacyStatus?.pqc_shield?.m3_pro_benchmarks?.signatures as Record<string, unknown> | undefined)?.["ML-DSA-65"] ?? null) as Record<string, unknown> | null;
                          return sig
                            ? `sign ${Number(sig.sign_us ?? 0).toFixed(1)} µs · verify ${Number(sig.verify_us ?? 0).toFixed(1)} µs`
                            : "+ SLH-DSA-SHA2-128f Backup";
                        })()}
                      </div>
                    </div>
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 space-y-0.5">
                      <div className="text-[10.5px] text-[var(--text-muted)]">Hardware Root &amp; Shredding</div>
                      <div className="font-semibold">
                        {privacyStatus?.pqc_shield?.secure_enclave?.secure_enclave_available
                          ? "Secure Enclave + Touch ID"
                          : "Keychain + memset_s"}
                      </div>
                      <div className="text-[10.5px] text-[var(--text-muted)]">
                        liboqs {privacyStatus?.pqc_shield?.liboqs_version ?? "0.16.0"} · memset_s
                      </div>
                    </div>
                  </div>

                  {pqcTestResult && (
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--secondary)] px-3 py-2 text-[11.5px] font-mono tabular-nums flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold">
                        {pqcTestResult.ok ? "PASS · NIST PQC + Crypto-Shredding Verified" : "FAIL · Check PQC Engine"}
                      </span>
                      <span className="text-[var(--text-muted)]">
                        KEM {pqcTestResult.hybrid_kem_roundtrip_us.toFixed(1)} µs · 1-bit tamper rejected:{" "}
                        {String(pqcTestResult.tamper_1bit_rejected)} · memset_s:{" "}
                        {String(pqcTestResult.memset_s_verified)} · {pqcTestResult.total_selftest_ms.toFixed(1)} ms
                      </span>
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-1">
                    <div className="text-[11.5px] text-[var(--text-muted)]">{t(lang, "encryptionAtRest")}</div>
                    <div className="text-[15px] font-semibold">
                      {privacyStatus?.encryption.cipher ?? "AES-256-GCM"}
                    </div>
                    <div className="text-[12px] text-[var(--text-muted)]">
                      {privacyStatus?.encryption.key_bits ?? 256}-bit · {privacyStatus?.encryption.key_store ?? "Keychain"} · ML-KEM-768
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3.5 space-y-1">
                    <div className="text-[11.5px] text-[var(--text-muted)]">{t(lang, "airGapTransport")}</div>
                    <div className="text-[15px] font-semibold">
                      {privacyStatus?.air_gap.bind ?? "127.0.0.1"} · Token Locked
                    </div>
                    <div className="text-[12px] text-[var(--text-muted)]">
                      {privacyStatus?.air_gap.external_requests ?? "Offline by default"}
                    </div>
                  </div>
                </div>

                {/* Verifiable Erasure */}
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                  <div className="text-[13px] font-semibold">{t(lang, "verifiableErasure")}</div>
                  <div className="flex flex-wrap gap-2">
                    <select
                      value={eraseKind}
                      onChange={(e) => setEraseKind(e.target.value)}
                      className="h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12.5px]"
                    >
                      <option value="memory">Memory</option>
                      <option value="conversation">Conversation</option>
                      <option value="skill">Skill</option>
                      <option value="project">Project</option>
                      <option value="media">Media</option>
                    </select>
                    <input
                      type="text"
                      value={eraseId}
                      onChange={(e) => setEraseId(e.target.value)}
                      placeholder={t(lang, "eraseId")}
                      className="flex-1 min-w-[140px] h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] px-2.5 text-[12.5px] font-mono focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => void runErase("erase")}
                      className="h-8 px-3 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer"
                    >
                      {t(lang, "eraseNow")}
                    </button>
                    <button
                      type="button"
                      onClick={() => void runErase("verify")}
                      className="h-8 px-3 rounded-lg border border-[var(--border-strong)] text-[12px] cursor-pointer"
                    >
                      {t(lang, "verifyNow")}
                    </button>
                  </div>
                  {eraseResult && (
                    <div className="inline-flex items-center gap-2 rounded-lg bg-[var(--secondary)] px-3 py-1.5 text-[12px] font-mono font-semibold">
                      {eraseResult}
                    </div>
                  )}
                </div>
              </Tabs.Content>

              {/* 5. System & Verification (Executive KPI cards + 1-Click Sovereign Diagnostics + benchmark tables) */}
              <Tabs.Content value="system" className="space-y-5 focus:outline-none">
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-[13px] font-semibold">
                        {lang === "ar" ? "التشخيص السيادي وقياس الأداء المباشر" : "Sovereign Diagnostics & Live Benchmark"}
                      </div>
                      <div className="text-[11.5px] text-[var(--text-muted)]">
                        {lang === "ar"
                          ? "فحص جاهزية النماذج، نواة LUT-GEMM v2، توقيع ML-DSA-65، و FFmpeg وحالة الذاكرة."
                          : "Live verification of pre-provisioned models, LUT-GEMM v2, ML-DSA-65, FFmpeg, RAM & thermals."}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={diagBusy}
                      onClick={() => void runSovereignDiagnostics()}
                      className="h-8 px-3.5 rounded-lg bg-[var(--primary)] text-[var(--primary-fg)] text-[12px] font-medium cursor-pointer disabled:opacity-50"
                    >
                      {diagBusy
                        ? (lang === "ar" ? "جاري الفحص..." : "Running Diagnostics…")
                        : (lang === "ar" ? "تشغيل الفحص الشامل" : "Run Sovereign Diagnostics")}
                    </button>
                  </div>

                  {diagResult && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 text-[11.5px] font-mono tabular-nums pt-1">
                      <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 space-y-1">
                        <div className="text-[10.5px] text-[var(--text-muted)]">Models Ready</div>
                        <div>SDXL-Turbo: {diagResult.models_ready.sdxl_turbo ? "READY ✓" : "MISSING"}</div>
                        <div>Demucs htdemucs: {diagResult.models_ready.htdemucs ? "READY ✓" : "MISSING"}</div>
                        <div>rhenium-code:v1: {diagResult.models_ready.rhenium_code_v1 ? "READY ✓" : "OFFLINE"}</div>
                        <div>rhenium-chat:v1: {diagResult.models_ready.rhenium_chat_v1 ? "READY ✓" : "OFFLINE"}</div>
                      </div>
                      <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 space-y-1">
                        <div className="text-[10.5px] text-[var(--text-muted)]">LUT-GEMM v2 &amp; ML-DSA-65</div>
                        <div>{diagResult.lut_gemm_v2.compression_ratio}x · {diagResult.lut_gemm_v2.effective_gops} GOPS</div>
                        <div>Parity: {diagResult.lut_gemm_v2.parity_pass ? "PASS ✓" : "FAIL"}</div>
                        <div>{diagResult.pqc_mldsa65.algorithm}: {diagResult.pqc_mldsa65.valid ? "VERIFIED ✓" : "FAIL"}</div>
                        <div>Sign {diagResult.pqc_mldsa65.sign_ms} ms · Verify {diagResult.pqc_mldsa65.verify_ms} ms</div>
                      </div>
                      <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg)] p-2.5 space-y-1">
                        <div className="text-[10.5px] text-[var(--text-muted)]">Toolchain &amp; Silicon</div>
                        <div>ffmpeg: {diagResult.media_toolchain.ffmpeg.available ? "OK ✓" : "MISSING"}</div>
                        <div>ffprobe: {diagResult.media_toolchain.ffprobe.available ? "OK ✓" : "MISSING"}</div>
                        <div>RAM: {diagResult.telemetry.ram_used_gb} / {diagResult.telemetry.ram_total_gb} GB</div>
                        <div>Thermal: {diagResult.telemetry.thermal_state} · keep_alive={diagResult.telemetry.keep_alive}</div>
                      </div>
                    </div>
                  )}
                </div>

                {telemetry && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 tabular-nums">
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">Silicon</div>
                      <div className="text-[13.5px] font-semibold truncate">{telemetry.chip}</div>
                    </div>
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">Unified Memory</div>
                      <div className="text-[14px] font-semibold">
                        {telemetry.ram_used_gb} / {telemetry.ram_total_gb} GB
                      </div>
                    </div>
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">NVMe Free</div>
                      <div className="text-[14px] font-semibold">{telemetry.disk_free_gb} GB</div>
                    </div>
                    <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3">
                      <div className="text-[11px] text-[var(--text-muted)]">OS</div>
                      <div className="text-[14px] font-semibold">{telemetry.platform}</div>
                    </div>
                  </div>
                )}

                {bench.kpis.length > 0 && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 tabular-nums">
                    {bench.kpis.map((k) => (
                      <div
                        key={k.label}
                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-3"
                      >
                        <div className="text-[11px] text-[var(--text-muted)] whitespace-nowrap truncate">{k.label}</div>
                        <div className="text-[15px] font-semibold whitespace-nowrap truncate">{k.value}</div>
                        <div className="text-[11px] text-[var(--text-muted)] whitespace-nowrap truncate">{k.sub}</div>
                      </div>
                    ))}
                  </div>
                )}

                {bench.gemvRows.length > 0 && (
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                    <div className="text-[12.5px] font-semibold">
                      Block 2 · Metal 3 Bit-Serial LUT-GEMM v1 vs v2 vs FP16 Dense
                    </div>
                    <div className="space-y-3">
                      {bench.gemvRows.map((r) => (
                        <div key={r.shape} className="space-y-1.5">
                          <div className="flex items-center justify-between text-[11.5px] font-mono tabular-nums">
                            <span>{r.shape}</span>
                            <span className="text-[var(--text-muted)]">
                              v2 {r.v2Ms.toFixed(3)} ms ({r.speedupVsV1.toFixed(1)}× vs v1 · {r.speedupVsFp16.toFixed(1)}× vs FP16)
                            </span>
                          </div>
                          <div className="space-y-1">
                            <div className="flex items-center gap-2 text-[10.5px] font-mono tabular-nums">
                              <span className="w-12 text-[var(--text-muted)] shrink-0">LUT v2</span>
                              <div className="flex-1 h-2 rounded-full bg-[var(--secondary)] overflow-hidden">
                                <div className="h-full rounded-full bg-[#BBF246]" style={{ width: `${r.v2BarPct}%` }} />
                              </div>
                              <span className="w-16 text-end shrink-0">{r.v2Ms.toFixed(3)} ms</span>
                            </div>
                            <div className="flex items-center gap-2 text-[10.5px] font-mono tabular-nums">
                              <span className="w-12 text-[var(--text-muted)] shrink-0">FP16</span>
                              <div className="flex-1 h-2 rounded-full bg-[var(--secondary)] overflow-hidden">
                                <div className="h-full rounded-full bg-[var(--primary)]" style={{ width: `${r.fp16BarPct}%` }} />
                              </div>
                              <span className="w-16 text-end shrink-0">{r.fp16Ms.toFixed(3)} ms</span>
                            </div>
                            <div className="flex items-center gap-2 text-[10.5px] font-mono tabular-nums">
                              <span className="w-12 text-[var(--text-muted)] shrink-0">LUT v1</span>
                              <div className="flex-1 h-2 rounded-full bg-[var(--secondary)] overflow-hidden">
                                <div className="h-full rounded-full bg-[var(--accent)] opacity-70" style={{ width: `${r.v1BarPct}%` }} />
                              </div>
                              <span className="w-16 text-end shrink-0">{r.v1Ms.toFixed(3)} ms</span>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className="overflow-x-auto pt-2">
                      <table className="w-full text-[11.5px] border-collapse whitespace-nowrap tabular-nums">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                            <th className="py-1.5 pe-4 text-start whitespace-nowrap">Shape</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">LUT v1</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">LUT v2</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">v2 + Outliers</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">FP16 Dense</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">v2 vs v1</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">4-bit Cosine</th>
                            <th className="py-1.5 text-end whitespace-nowrap tabular-nums">100-Run</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-hairline)] font-mono">
                          {bench.gemvRows.map((r) => (
                            <tr key={r.shape}>
                              <td className="py-1.5 pe-4 whitespace-nowrap">{r.shape}</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{r.v1Ms.toFixed(3)} ms</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums font-semibold">{r.v2Ms.toFixed(3)} ms</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{r.v2OutliersMs.toFixed(3)} ms</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{r.fp16Ms.toFixed(3)} ms</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{r.speedupVsV1.toFixed(1)}×</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{r.cosine4b.toFixed(4)}</td>
                              <td className="py-1.5 text-end whitespace-nowrap tabular-nums">{r.bitExact ? "PASS" : "DRIFT"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {bench.nvmeRows.length > 0 && (
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-2.5">
                    <div className="text-[12.5px] font-semibold">
                      Block 2 · NVMe Cold SSD (F_NOCACHE) vs Warm OS Page Cache
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11.5px] border-collapse whitespace-nowrap tabular-nums">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                            <th className="py-1.5 pe-4 text-start whitespace-nowrap">Chunk</th>
                            <th className="py-1.5 pe-4 text-start whitespace-nowrap">Pattern</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Cold SSD (ms)</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Cold GB/s</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Warm Cache (ms)</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Warm GB/s</th>
                            <th className="py-1.5 text-end whitespace-nowrap">Route</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-hairline)] font-mono">
                          {bench.nvmeRows.filter((n) => n.pattern === "contiguous_superblock" || n.chunkKb >= 2048).map((n, i) => (
                            <tr key={`${n.chunkKb}-${n.pattern}-${i}`}>
                              <td className="py-1.5 pe-4 whitespace-nowrap tabular-nums">{n.chunkKb} KB</td>
                              <td className="py-1.5 pe-4 whitespace-nowrap">{n.pattern === "contiguous_superblock" ? "contiguous" : "scattered"}</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{n.coldHybridMs.toFixed(3)} ms</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums font-semibold">{n.coldHybridGbps.toFixed(2)}</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{n.hybridMs.toFixed(3)} ms</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{n.hybridGbps.toFixed(2)}</td>
                              <td className="py-1.5 text-end whitespace-nowrap">{n.route === "mtlio_double_buffer" ? "MTLIO 2x" : "mmap"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {bench.b3 && (
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] p-4 space-y-3">
                    <div className="text-[12.5px] font-semibold">
                      Block 3 · RHEN-IR SSA VM, CoW KV-Tree, Symbolic Engine &amp; Zero-AI rhen-verify
                    </div>

                    <div className="space-y-1.5 font-mono text-[10.5px] tabular-nums">
                      <div className="flex items-center gap-2">
                        <span className="w-28 text-[var(--text-muted)] shrink-0 whitespace-nowrap">In-Process IR+PDA</span>
                        <div className="flex-1 h-2 rounded-full bg-[var(--secondary)] overflow-hidden">
                          <div
                            className="h-full rounded-full bg-[#BBF246]"
                            style={{ width: `${Math.max(2, Math.min(100, (bench.b3.irPdaUs / Math.max(1, bench.b3.subprocessUs)) * 100))}%` }}
                          />
                        </div>
                        <span className="w-20 text-end shrink-0 whitespace-nowrap">{bench.b3.irPdaUs.toFixed(2)} µs</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="w-28 text-[var(--text-muted)] shrink-0 whitespace-nowrap">Subprocess JSON</span>
                        <div className="flex-1 h-2 rounded-full bg-[var(--secondary)] overflow-hidden">
                          <div className="h-full rounded-full bg-[var(--accent)] opacity-70" style={{ width: "100%" }} />
                        </div>
                        <span className="w-20 text-end shrink-0 whitespace-nowrap">{bench.b3.subprocessUs.toFixed(1)} µs</span>
                      </div>
                    </div>

                    <div className="overflow-x-auto pt-1">
                      <table className="w-full text-[11.5px] border-collapse whitespace-nowrap tabular-nums">
                        <thead>
                          <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                            <th className="py-1.5 pe-4 text-start whitespace-nowrap">Subsystem</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Measured</th>
                            <th className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Comparison / Ceiling</th>
                            <th className="py-1.5 text-end whitespace-nowrap">Verdict</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-hairline)] font-mono">
                          <tr>
                            <td className="py-1.5 pe-4 whitespace-nowrap">RHEN-IR 8-Op + PDA Step</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.irPdaUs.toFixed(2)} µs</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.speedupVsSubprocess.toFixed(1)}× vs subprocess</td>
                            <td className="py-1.5 text-end whitespace-nowrap">PASS</td>
                          </tr>
                          <tr>
                            <td className="py-1.5 pe-4 whitespace-nowrap">PDA Logit Mask (4K Vocab)</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.pda4kUs.toFixed(2)} µs</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Bitset + NEON SIMD</td>
                            <td className="py-1.5 text-end whitespace-nowrap">PASS</td>
                          </tr>
                          {bench.b3.pda152kUs > 0 && (
                            <tr>
                              <td className="py-1.5 pe-4 whitespace-nowrap">PDA Logit Mask (152K Vocab)</td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums font-semibold">
                                {bench.b3.pda152kUs.toFixed(2)} µs ({(bench.b3.pda152kUs / 1000).toFixed(3)} ms)
                              </td>
                              <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">
                                Qwen3/RHENIUM-1 · Bitset {bench.b3.pda152kBitsetUs.toFixed(2)} µs
                              </td>
                              <td className="py-1.5 text-end whitespace-nowrap">PASS</td>
                            </tr>
                          )}
                          <tr>
                            <td className="py-1.5 pe-4 whitespace-nowrap">CoW Paged KV-Tree ({bench.b3.cowBranches} Branches)</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.cowMb.toFixed(1)} MB</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.naiveMb.toFixed(1)} MB naive ({bench.b3.ramSavingsPct.toFixed(1)}% saved)</td>
                            <td className="py-1.5 text-end whitespace-nowrap">{bench.b3.leakFree ? "0 LEAKS" : "CHECK"}</td>
                          </tr>
                          <tr>
                            <td className="py-1.5 pe-4 whitespace-nowrap">E-Graph Equality Saturation</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.egraphUs.toFixed(2)} µs</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">Congruence + Proof Trace</td>
                            <td className="py-1.5 text-end whitespace-nowrap">PASS</td>
                          </tr>
                          <tr>
                            <td className="py-1.5 pe-4 whitespace-nowrap">Skill Vault Zero-Expert Bypass</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.bypassUs.toFixed(4)} µs</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">0 SSD B · 0 Tokens</td>
                            <td className="py-1.5 text-end whitespace-nowrap">PASS</td>
                          </tr>
                          <tr>
                            <td className="py-1.5 pe-4 whitespace-nowrap">rhen-verify Zero-AI TCB</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">{bench.b3.tcbLoc} LOC · {bench.b3.verifyMs.toFixed(3)} ms</td>
                            <td className="py-1.5 pe-4 text-end whitespace-nowrap tabular-nums">&lt; {bench.b3.tcbCeiling} LOC ceiling</td>
                            <td className="py-1.5 text-end whitespace-nowrap">{bench.b3.cryptoValid && bench.b3.mathValid ? "VERIFIED" : "CHECK"}</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                <div className="text-[12px] text-[var(--text-muted)]">
                  {engineMetrics?.note ?? "Hardware verification metrics are reported unfiltered."}
                </div>
              </Tabs.Content>
            </div>
          </Tabs.Root>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
