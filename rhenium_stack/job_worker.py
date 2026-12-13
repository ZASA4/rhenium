"""Isolated OS child-process worker executed by JobSupervisor."""
from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

_CANCEL_EVENT = threading.Event()


def _handle_term(_signum: int, _frame: Any) -> None:
    _CANCEL_EVENT.set()


def _run_job(job: dict[str, Any], vault_dir: Path, supervisor: Any) -> dict[str, Any]:
    kind = str(job["kind"])
    target_id = str(job["target_id"])
    payload: dict[str, Any] = dict(job.get("payload") or {})
    job_id = str(job["id"])

    if kind == "sleep_test":
        secs = float(payload.get("seconds", 10.0))
        steps = max(1, int(secs / 0.1))
        for i in range(steps):
            if _CANCEL_EVENT.is_set():
                raise InterruptedError("Cancelled by signal")
            time.sleep(0.1)
            supervisor.update_job(job_id, progress_pct=round(100.0 * (i + 1) / steps, 1), detail=f"tick {i + 1}/{steps}")
        return {"slept": secs}

    if kind == "model_download":
        from rhenium_stack.atomic_model_store import download_model_atomic

        def on_prog(info: dict[str, Any]) -> None:
            supervisor.update_job(
                job_id,
                progress_pct=float(info.get("percent") or 0.0),
                speed_mbps=info.get("speed_mbps"),
                detail=str(info.get("file") or "downloading"),
            )

        return download_model_atomic(
            target_id,
            models_root=vault_dir / "models",
            progress_cb=on_prog,
            cancel_event=_CANCEL_EVENT,
        )

    from backend.app import db, paths
    db.init_db()
    paths.ensure_dirs()

    if kind == "media_download":
        from rhenium_stack.media_downloader import download_media_url

        def on_dl(info: dict[str, Any]) -> None:
            supervisor.update_job(
                job_id,
                progress_pct=float(info.get("percent") or 0.0),
                speed_mbps=info.get("speed_mbps"),
                detail=str(info.get("status") or "downloading"),
            )

        dl = download_media_url(
            str(payload.get("url") or target_id),
            format_id=str(payload.get("format_id") or "best"),
            output_dir=paths.MEDIA_DIR,
            use_safari_cookies=bool(payload.get("use_safari_cookies", False)),
            progress_cb=on_dl,
        )
        out_name = Path(dl["file_path"]).name
        media = db.add_media(
            "video",
            out_name,
            dl.get("title") or target_id,
            {
                "source": "downloaded",
                "media_type": "download",
                "source_url": dl.get("url") or target_id,
                "media_subkind": dl["kind"],
                "format_id": dl["format_id"],
                "quality": dl["format_id"],
                "duration_sec": dl.get("duration_sec"),
                "size_bytes": dl.get("size_bytes"),
            },
            payload.get("conversation_id") or None,
        )
        return {"media": media, "file_name": out_name, "title": dl.get("title")}

    if kind == "vocal_remove":
        from rhenium_stack.memory_governor import acquire_compute_slot
        from rhenium_stack.vocal_isolator import remove_music_from_video

        src_id = str(payload.get("media_id") or target_id)
        src_item = db.media_item(src_id)
        if not src_item:
            raise FileNotFoundError("Source video not found in Library.")
        src_path = paths.MEDIA_DIR / src_item["file_name"]
        out_name = f"{src_path.stem}_no_music.mp4"
        out_path = paths.MEDIA_DIR / out_name
        with acquire_compute_slot("demucs", vault_dir=vault_dir):
            supervisor.update_job(job_id, progress_pct=25.0, detail="Isolating vocals")
            res = remove_music_from_video(src_path, out_path, prefer_neural=bool(payload.get("prefer_neural", True)))
        media = db.add_media(
            "video",
            out_name,
            f"{src_item['prompt']} (No Music)",
            {
                **src_item.get("meta", {}),
                "media_domain": "downloads",
                "media_type": "no_music",
                "source": "vocal_isolated",
                "derived_from": src_item["id"],
                "tier": res["tier"],
                "tier_label": res["tier_label"],
                "video_stream_copied": res["video_stream_copied"],
                "duration_sec": res.get("duration_sec"),
                "size_bytes": res["size_bytes"],
            },
            payload.get("conversation_id") or src_item.get("conversation_id"),
        )
        return {"media": media, "tier_label": res["tier_label"]}

    if kind == "image_gen":
        from rhenium_stack.atomic_model_store import model_final_dir
        from rhenium_stack.media_downloader import sanitize_media_filename
        from rhenium_stack.memory_governor import acquire_compute_slot
        from rhenium_stack.neural_image_ensemble import generate_neural_image
        from rhenium_stack.precision_gate import sanitize_title
        from rhenium_stack.provenance_seal import seal_file

        prompt = str(payload.get("prompt") or target_id)
        model_id = str(payload.get("model_id") or "sdxl-turbo-local")
        ref_raw = payload.get("reference_image")
        ref_path = Path(ref_raw) if ref_raw and Path(ref_raw).is_file() else None
        clean_label = sanitize_title(prompt, prompt)
        out_name = sanitize_media_filename(clean_label, ext=".png", dest_dir=paths.MEDIA_DIR)
        out_path = paths.MEDIA_DIR / out_name
        wdir = model_final_dir(model_id, models_root=vault_dir / "models")
        with acquire_compute_slot("diffusion", vault_dir=vault_dir):
            res = generate_neural_image(
                prompt=prompt,
                model_id=model_id,
                weights_path=wdir,
                out_path=out_path,
                aspect=str(payload.get("aspect") or "1:1"),
                seed=int(payload.get("seed") or 42),
                reference_image=ref_path,
                progress_cb=lambda pct, st: supervisor.update_job(job_id, progress_pct=float(pct), detail=st),
                manage_memory=False,
            )
        pq_seal = seal_file(out_path, artifact_id=out_path.stem, media_kind="image", title=clean_label)
        media = db.add_media(
            "image",
            out_name,
            clean_label,
            {
                "media_domain": "generated_image",
                "source": "generated",
                "model_id": model_id,
                "is_neural": True,
                "size_bytes": out_path.stat().st_size,
                "pq_seal": pq_seal,
                "pq_verified": bool(pq_seal.get("valid")),
                **res,
            },
            payload.get("conversation_id"),
        )
        return {"media": media}

    raise ValueError(f"Unsupported job kind: {kind}")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        return 2
    job_id = argv[1]
    vault_dir = Path(argv[2]).resolve()
    os.environ["RHENIUM_DATA_DIR"] = str(vault_dir)
    os.environ["RHENIUM_VAULT_DIR"] = str(vault_dir)
    from rhenium_stack.thermal_scheduler import apply_background_nice, worker_nice_env

    apply_background_nice(12)
    os.environ.update(worker_nice_env())
    signal.signal(signal.SIGTERM, _handle_term)

    from rhenium_stack.job_supervisor import JobSupervisor

    supervisor = JobSupervisor(vault_dir=vault_dir)
    job = supervisor.get_job(job_id)
    if not job:
        return 1
    try:
        result = _run_job(job, vault_dir, supervisor)
        if _CANCEL_EVENT.is_set():
            supervisor.update_job(job_id, status="cancelled", detail="Cancelled by user")
            return 0
        supervisor.update_job(job_id, status="completed", progress_pct=100.0, detail="Done", result_json=result, error=None)
        return 0
    except InterruptedError:
        supervisor.update_job(job_id, status="cancelled", detail="Cancelled by user")
        return 0
    except Exception as exc:  # noqa: BLE001
        supervisor.update_job(job_id, status="failed", detail="Failed", error=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
