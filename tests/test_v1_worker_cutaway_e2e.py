"""End-to-end execution test for _ltx23_worker.main() in Native T2V cutaway_mode (prevents UnboundLocalError regressions)."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

from rhenium_stack import _ltx23_worker


def test_ltx23_worker_main_cutaway_mode_e2e(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []

    class FakeDistilledPipeline:
        def __init__(self, model_dir: str = "", gemma_model_id: str = "", low_memory: bool = True, low_ram_streaming: bool = False, **_kw):
            self.model_dir = model_dir
            self.gemma_model_id = gemma_model_id
            self.verbose = False
            self.generate_audio = False
            self.transformer = lambda x: x

        def generate_and_save(
            self,
            prompt: str,
            output_path: str,
            height: int = 384,
            width: int = 640,
            num_frames: int = 49,
            frame_rate: float = 24.0,
            seed: int = 42,
            stage1_steps: int = 8,
            stage2_steps: int = 3,
            cfg_scale: float = 1.0,
            stg_scale: float = 0.0,
            enable_teacache: bool = False,
            generated_keyframes: int = 0,
            images=None,
            nag=None,
            negative_prompt: str | None = None,
        ) -> str:
            calls.append({
                "prompt": prompt,
                "height": height,
                "width": width,
                "num_frames": num_frames,
                "frame_rate": frame_rate,
                "stage1_steps": stage1_steps,
                "stage2_steps": stage2_steps,
                "enable_teacache": enable_teacache,
                "images": images,
            })
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"FAKE_MP4_STREAM_" * 256)
            return str(out)

    fake_mx = MagicMock()
    fake_mx.compile.side_effect = lambda fn: fn
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx

    fake_ltx_pkg = types.ModuleType("ltx_pipelines_mlx")
    fake_ltx_pkg.__file__ = str(tmp_path / "ltx_pipelines_mlx" / "__init__.py")
    fake_distilled = types.ModuleType("ltx_pipelines_mlx.distilled")
    fake_distilled.DistilledPipeline = FakeDistilledPipeline
    fake_utils = types.ModuleType("ltx_pipelines_mlx.utils")
    fake_args = types.ModuleType("ltx_pipelines_mlx.utils.args")
    fake_args.image_conditioning_input = lambda *a, **kw: {"args": a, "kw": kw}

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx", fake_ltx_pkg)
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.distilled", fake_distilled)
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "ltx_pipelines_mlx.utils.args", fake_args)
    monkeypatch.setattr(_ltx23_worker.time, "sleep", lambda _s: None)
    monkeypatch.setattr(_ltx23_worker, "_load_nag_config_cls", lambda: None)

    model_dir = tmp_path / "ltx_model"
    gemma_dir = tmp_path / "gemma_model"
    model_dir.mkdir()
    gemma_dir.mkdir()
    (model_dir / "connector.safetensors").write_bytes(b"0")
    (model_dir / "transformer-distilled-1.1.safetensors").write_bytes(b"0")
    (model_dir / "vae_decoder.safetensors").write_bytes(b"0")
    (model_dir / "vae_encoder.safetensors").write_bytes(b"0")
    (gemma_dir / "config.json").write_text("{}", encoding="utf-8")
    res_path = tmp_path / "result.json"

    manifest = {
        "weights_path": str(model_dir),
        "gemma_path": str(gemma_dir),
        "model_dir": str(model_dir),
        "gemma_dir": str(gemma_dir),
        "gemma_model_dir": str(gemma_dir),
        "gemma_model_id": str(gemma_dir),
        "result_path": str(res_path),
        "result_json": str(res_path),
        "output_json": str(res_path),
        "ffmpeg_bin": "ffmpeg",
        "metal_memory_limit_gb": 9.5,
        "temporal_interp_factor": 1,
        "allow_chaining": False,
        "budget_target_s": 600.0,
        "distilled_steps": 8,
        "tasks": [
            {
                "shot_index": 0,
                "prompt": "High speed bullet train on concrete viaduct",
                "use_i2v": False,
                "keyframe_path": str(tmp_path / "nonexistent_0.png"),
                "raw_seg_dir": str(tmp_path / "seg0"),
                "dit_width": 640,
                "dit_height": 384,
                "fps": 24,
                "duration_sec": 6.0,
                "seed": 42,
                "sub_shots": [
                    {"sub_index": 0, "num_frames": 57, "prompt": "Wide tracking bullet train"},
                    {"sub_index": 1, "num_frames": 57, "prompt": "Close cutaway bullet train"},
                ],
            },
            {
                "shot_index": 1,
                "prompt": "Electric VTOL air taxi soaring over city",
                "use_i2v": False,
                "keyframe_path": str(tmp_path / "nonexistent_1.png"),
                "raw_seg_dir": str(tmp_path / "seg1"),
                "dit_width": 640,
                "dit_height": 384,
                "fps": 24,
                "duration_sec": 5.5,
                "seed": 99,
                "sub_shots": [
                    {"sub_index": 0, "num_frames": 57, "prompt": "Aerial eVTOL wide"},
                    {"sub_index": 1, "num_frames": 57, "prompt": "Aerial eVTOL close"},
                ],
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    rc = _ltx23_worker.main(["--batch-json", str(manifest_path)])
    assert rc == 0
    assert res_path.is_file()
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    rows = payload["results"]
    assert len(rows) == 2
    assert rows[0]["cutaway_mode"] is True
    assert rows[0]["planned_frames"] == [57, 57]
    assert len(rows[0]["raw_segment_mp4s"]) == 2
    assert len(calls) == 4
    assert all(c["frame_rate"] == 24.0 for c in calls)
    assert all(c["stage1_steps"] == 8 and c["stage2_steps"] == 3 for c in calls)
    assert all(c["enable_teacache"] is False for c in calls)
    assert all(c["images"] is None for c in calls)
