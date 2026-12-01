import { Cpu, Play } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { Streamdown } from "streamdown";
import { t } from "../i18n";
import { useRheniumStore } from "../store";

interface BenchPayload {
  available: boolean;
  binary_built: boolean;
  message?: string;
  data?: Record<string, unknown> | null;
  report_markdown?: string | null;
}

export function CoreBenchmarksView() {
  const { lang } = useRheniumStore();
  const copy = t(lang);
  const [payload, setPayload] = useState<BenchPayload | null>(null);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = async () => {
    const r = await fetch("/api/core/benchmarks");
    if (r.ok) setPayload(await r.json());
  };

  useEffect(() => {
    void load();
  }, []);

  const runLive = async () => {
    setRunning(true);
    setErr(null);
    try {
      const r = await fetch("/api/core/benchmarks/run", { method: "POST" });
      if (!r.ok) {
        setErr(await r.text());
      } else {
        setPayload(await r.json());
      }
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div>
            <h2 className="text-lg font-semibold m-0">{copy.coreBenchmarks}</h2>
            <p className="text-xs m-0 mt-0.5" style={{ color: "var(--text-muted)" }}>
              Raw, unfiltered Apple M3 Pro hardware measurements from `rhen_core/` (Metal 3 LUT-GEMM, quantization error, determinism tax, NVMe I/O, and white-box probes).
            </p>
          </div>
          <button
            type="button"
            disabled={running || !payload?.binary_built}
            onClick={() => void runLive()}
            className="px-3.5 py-2 rounded-lg text-xs font-medium flex items-center gap-1.5 disabled:opacity-40"
            style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
          >
            <Play size={13} weight="fill" />
            <span>{running ? "Running M3 Pro Hardware Bench..." : "Run Live M3 Pro Benchmark"}</span>
          </button>
        </div>

        {err && (
          <div className="p-3 rounded-xl border text-xs font-mono text-red-500" style={{ borderColor: "var(--border-strong)" }}>
            {err}
          </div>
        )}

        {!payload?.available ? (
          <div
            className="p-10 rounded-2xl border text-center space-y-2"
            style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
          >
            <Cpu size={28} className="mx-auto opacity-60" />
            <div className="text-sm font-medium">{payload?.message ?? "No benchmark data yet."}</div>
          </div>
        ) : (
          <div
            className="p-5 rounded-2xl border rhenium-prose"
            style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
          >
            <Streamdown>{payload.report_markdown ?? "```json\n" + JSON.stringify(payload.data, null, 2) + "\n```"}</Streamdown>
          </div>
        )}
      </div>
    </div>
  );
}
