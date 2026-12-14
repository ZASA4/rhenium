"""Apple Silicon Native MLX (FLUX.1-schnell-4bit) & Single-Load MPS SDXL-Turbo Batch Worker.

Loads diffusion weights ONCE per isolated child worker process and exits immediately on
completion so macOS XNU reclaims 100% of Metal/MPS GPU pages without memory leaks.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def mflux_available() -> bool:
    return importlib.util.find_spec("mflux") is not None


def flux_schnell_mlx_status(models_root: Path | None = None) -> dict[str, Any]:
    """Reports local mflux runtime and FLUX.1-schnell-4bit readiness."""
    from rhenium_stack import atomic_model_store

    installed = mflux_available()
    ready = atomic_model_store.is_model_ready("flux-1-schnell-local", models_root=models_root)
    wdir = atomic_model_store.model_final_dir("flux-1-schnell-local", models_root=models_root)
    return {
        "mflux_installed": installed,
        "weights_ready": ready,
        "weights_dir": str(wdir),
        "ready": bool(installed and ready),
    }


def _pixel_variance(image: Any) -> float:
    import numpy as np

    arr = np.asarray(image, dtype=np.float32)
    return float(arr.var()) if arr.size else 0.0


def _load_sdxl_turbo_uncensored(weights_path: Path, torch_dtype: Any) -> Any:
    import diffusers  # type: ignore

    has_fp16 = any(weights_path.rglob("*.fp16.safetensors"))
    has_fp32 = any(
        f.name.endswith(".safetensors") and ".fp16." not in f.name
        for f in weights_path.rglob("*.safetensors")
    )
    variant_kw: dict[str, Any] = {"variant": "fp16"} if (has_fp16 and not has_fp32) else {}

    local_only = (weights_path / "model_index.json").is_file()
    loader_cls = (
        diffusers.StableDiffusionXLPipeline
        if "sdxl" in str(weights_path).lower() and hasattr(diffusers, "StableDiffusionXLPipeline")
        else diffusers.AutoPipelineForText2Image
    )
    try:
        pipe = loader_cls.from_pretrained(
            str(weights_path),
            torch_dtype=torch_dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_only,
            **variant_kw,
        )
    except TypeError:
        pipe = loader_cls.from_pretrained(
            str(weights_path),
            torch_dtype=torch_dtype,
            local_files_only=local_only,
            **variant_kw,
        )

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False
    if str(torch_dtype) == "torch.float32" and hasattr(pipe, "enable_attention_slicing"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.enable_attention_slicing("auto")
    if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_slicing"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.vae.enable_slicing()
    return pipe


def _encode_sdxl_long_prompt(pipe: Any, prompt: str, device: str) -> tuple[Any, Any]:
    """Weighted Multi-Chunk CLIP Embedding Concatenation destroying the 76-token CLIP ceiling."""
    import torch  # type: ignore

    tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
    enc1, enc2 = pipe.text_encoder, pipe.text_encoder_2
    max_len = 75
    ids1 = tok1(prompt, truncation=False, add_special_tokens=False).input_ids
    ids2 = tok2(prompt, truncation=False, add_special_tokens=False).input_ids
    n_chunks = max(1, (max(len(ids1), len(ids2)) + max_len - 1) // max_len)

    chunk_embeds: list[Any] = []
    pooled_list: list[Any] = []
    bos1, eos1 = tok1.bos_token_id or 49406, tok1.eos_token_id or 49407
    bos2, eos2 = tok2.bos_token_id or 49406, tok2.eos_token_id or 49407
    pad1 = tok1.pad_token_id if tok1.pad_token_id is not None else eos1
    pad2 = tok2.pad_token_id if tok2.pad_token_id is not None else eos2

    for ci in range(n_chunks):
        s, e = ci * max_len, (ci + 1) * max_len
        c1 = [bos1, *ids1[s:e], eos1]
        c1 += [pad1] * max(0, 77 - len(c1))
        c2 = [bos2, *ids2[s:e], eos2]
        c2 += [pad2] * max(0, 77 - len(c2))
        t1 = torch.tensor([c1[:77]], device=device, dtype=torch.long)
        t2 = torch.tensor([c2[:77]], device=device, dtype=torch.long)
        o1 = enc1(t1, output_hidden_states=True)
        o2 = enc2(t2, output_hidden_states=True)
        h1 = o1.hidden_states[-2]
        h2 = o2.hidden_states[-2]
        weight = max(0.75, 1.0 - 0.04 * ci)
        chunk_embeds.append(torch.cat([h1, h2], dim=-1) * weight)
        pooled_list.append(o2[0])

    prompt_embeds = torch.cat(chunk_embeds, dim=1)
    pooled_prompt_embeds = torch.stack(pooled_list, dim=0).mean(dim=0)
    return prompt_embeds, pooled_prompt_embeds


def _execute_sdxl_batch_in_process(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    watermark = manifest.get("watermark_ratio")
    if watermark is not None:
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{float(watermark):.2f}"
        os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

    import gc

    import torch  # type: ignore

    if sys.platform == "darwin" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple Silicon MPS backend is required on macOS (CPU fallback refused).")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    weights_path = Path(manifest["weights_path"])
    tasks: list[dict[str, Any]] = list(manifest.get("tasks") or [])
    if not tasks:
        return []

    t_load0 = time.perf_counter()
    pipe = _load_sdxl_turbo_uncensored(weights_path, dtype)
    load_s = round(time.perf_counter() - t_load0, 3)

    results: list[dict[str, Any]] = []
    try:
        # Phase 1: Encode all batch prompts with multi-chunk CLIP (destroys 76-token limit!), then free text encoders
        encoded_prompts: list[tuple[Any, Any]] = []
        if hasattr(pipe, "tokenizer") and hasattr(pipe, "tokenizer_2") and hasattr(pipe, "text_encoder") and hasattr(pipe, "text_encoder_2"):
            pipe.text_encoder.to(device)
            pipe.text_encoder_2.to(device)
            with torch.inference_mode():
                for task in tasks:
                    pe, ppe = _encode_sdxl_long_prompt(pipe, str(task["prompt"]), device)
                    encoded_prompts.append((pe.detach().to("cpu"), ppe.detach().to("cpu")))
            pipe.text_encoder = None
            pipe.text_encoder_2 = None
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
        else:
            pipe.to(device)

        # Phase 2: Move ONLY UNet onto MPS (~4.8 GB) and apply dynamic LoRAs if specified
        lora_adapters = list(manifest.get("lora_adapters") or [])
        for la in lora_adapters:
            with contextlib.suppress(Exception):
                pipe.load_lora_weights(str(la["path"]))
        pipe.unet.to(device)
        if device == "mps":
            torch.mps.empty_cache()

        latents_batch: list[tuple[dict[str, Any], Any, float]] = []
        with torch.inference_mode():
            for idx, task in enumerate(tasks):
                t0 = time.perf_counter()
                prompt = str(task["prompt"])
                w = int(task.get("width", 768))
                h = int(task.get("height", 432))
                seed = int(task.get("seed", 42)) & 0x7FFFFFFF

                gen = torch.Generator(device="cpu").manual_seed(seed)
                call_kw: dict[str, Any] = {
                    "width": w,
                    "height": h,
                    "num_inference_steps": 4,
                    "guidance_scale": 0.0,
                    "generator": gen,
                    "output_type": "latent",
                }
                if encoded_prompts:
                    pe_cpu, ppe_cpu = encoded_prompts[idx]
                    call_kw["prompt_embeds"] = pe_cpu.to(device=device, dtype=dtype)
                    call_kw["pooled_prompt_embeds"] = ppe_cpu.to(device=device, dtype=dtype)
                else:
                    call_kw["prompt"] = prompt

                out = pipe(**call_kw)
                latents_cpu = out.images.detach().to("cpu")
                denoise_s = time.perf_counter() - t0
                latents_batch.append((task, latents_cpu, denoise_s))

        # Offload UNet completely before VAE decode so peak MPS stays <= ~4.8 GiB
        if device == "mps":
            pipe.unet = None
            gc.collect()
            torch.mps.empty_cache()

        # Phase 3: Move ONLY VAE onto MPS (FP32 + slicing) and decode latents to PNG
        if pipe.vae is not None:
            if device == "mps":
                pipe.vae.to(device=device, dtype=torch.float32)
            else:
                pipe.vae.to(device=device)
            if hasattr(pipe.vae, "enable_slicing"):
                with contextlib.suppress(RuntimeError, AttributeError):
                    pipe.vae.enable_slicing()

        with torch.inference_mode():
            for idx, (task, latents_cpu, denoise_s) in enumerate(latents_batch):
                t_dec = time.perf_counter()
                w = int(task.get("width", 768))
                h = int(task.get("height", 432))
                out_path = Path(task["out_path"])
                out_path.parent.mkdir(parents=True, exist_ok=True)

                vae_dtype = pipe.vae.dtype if pipe.vae is not None else dtype
                latents_dev = latents_cpu.to(device=device, dtype=vae_dtype)
                scaling = getattr(pipe.vae.config, "scaling_factor", 0.13025) if pipe.vae is not None else 0.13025
                shift = getattr(pipe.vae.config, "shift_factor", 0.0) if pipe.vae is not None else 0.0
                if shift:
                    latents_dev = latents_dev / scaling + shift
                else:
                    latents_dev = latents_dev / scaling

                decoded = pipe.vae.decode(latents_dev, return_dict=False)[0]
                img = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
                var = _pixel_variance(img)
                img.save(out_path, format="PNG")
                total_img_s = denoise_s + (time.perf_counter() - t_dec)
                results.append(
                    {
                        "index": idx,
                        "out_path": str(out_path),
                        "width": w,
                        "height": h,
                        "bytes": out_path.stat().st_size,
                        "variance": round(var, 2),
                        "elapsed_s": round(total_img_s, 3),
                        "load_s": load_s if idx == 0 else 0.0,
                        "device": device,
                    }
                )
        if device == "mps":
            pipe.vae = None
            gc.collect()
            torch.mps.empty_cache()
    finally:
        del pipe
        gc.collect()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return results


def _execute_mflux_in_process(manifest: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompt = str(manifest["prompt"])
    width = int(manifest.get("width", 1024))
    height = int(manifest.get("height", 576))
    seed = int(manifest.get("seed", 42)) & 0x7FFFFFFF
    out_path = Path(manifest["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path = manifest.get("weights_path")

    from mflux.models.common.config.model_config import ModelConfig  # type: ignore
    from mflux.models.flux.variants.txt2img.flux import Flux1  # type: ignore

    mpath = str(weights_path) if (weights_path and Path(weights_path).is_dir()) else None
    flux = Flux1(quantize=4, model_path=mpath, model_config=ModelConfig.schnell())
    try:
        image = flux.generate_image(
            seed=seed,
            prompt=prompt,
            num_inference_steps=4,
            height=height,
            width=width,
        )
        image.save(path=str(out_path))
        return {
            "ok": True,
            "out_path": str(out_path),
            "width": width,
            "height": height,
            "bytes": out_path.stat().st_size,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "engine": "mflux_flux1_schnell_4bit",
        }
    finally:
        del flux
        with contextlib.suppress(ImportError, RuntimeError, AttributeError):
            import mlx.core as mx  # type: ignore

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()


def render_sdxl_turbo_batch(
    tasks: list[dict[str, Any]],
    weights_path: Path,
    *,
    watermark_ratio: float | None = None,
    timeout_s: float = 180.0,
) -> list[dict[str, Any]]:
    """Spawns ONE isolated single-load SDXL-Turbo MPS child worker for all batch frames."""
    if not tasks:
        return []
    with tempfile.TemporaryDirectory(prefix="rhen_sdxl_batch_") as tmp_dir:
        tmp = Path(tmp_dir)
        manifest_path = tmp / "manifest.json"
        result_path = tmp / "result.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "kind": "sdxl_batch",
                    "weights_path": str(weights_path),
                    "watermark_ratio": watermark_ratio,
                    "tasks": tasks,
                    "result_path": str(result_path),
                }
            ),
            encoding="utf-8",
        )
        env = dict(os.environ)
        if watermark_ratio is not None:
            env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{float(watermark_ratio):.2f}"
            env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--batch-json", str(manifest_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        if proc.returncode != 0 or not result_path.is_file():
            err = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"SDXL-Turbo MPS worker failed (rc={proc.returncode}): {err}")
        return list(json.loads(result_path.read_text(encoding="utf-8")).get("results") or [])


def render_flux_schnell_mlx(
    prompt: str,
    width: int,
    height: int,
    seed: int,
    out_path: Path,
    *,
    weights_path: Path | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Spawns an isolated Apple Silicon MLX mflux child worker and reclaims 100% RAM on exit."""
    with tempfile.TemporaryDirectory(prefix="rhen_mflux_") as tmp_dir:
        tmp = Path(tmp_dir)
        manifest_path = tmp / "manifest.json"
        result_path = tmp / "result.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "kind": "mflux",
                    "prompt": prompt,
                    "width": int(width),
                    "height": int(height),
                    "seed": int(seed),
                    "out_path": str(out_path),
                    "weights_path": str(weights_path) if weights_path else None,
                    "result_path": str(result_path),
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "rhenium_stack.mlx_image_engine", "--batch-json", str(manifest_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not result_path.is_file():
            err = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"mflux MLX worker failed (rc={proc.returncode}): {err}")
        return dict(json.loads(result_path.read_text(encoding="utf-8")).get("result") or {})


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="RHENIUM Isolated Metal Diffusion Worker")
    parser.add_argument("--batch-json", required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
    result_path = Path(manifest["result_path"])

    if manifest.get("kind") == "mflux":
        res = _execute_mflux_in_process(manifest)
        result_path.write_text(json.dumps({"result": res}), encoding="utf-8")
    else:
        rows = _execute_sdxl_batch_in_process(manifest)
        result_path.write_text(json.dumps({"results": rows}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
