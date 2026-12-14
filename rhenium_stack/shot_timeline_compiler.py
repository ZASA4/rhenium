"""Video Layer 1: Shot & Timeline Compiler with WorldBible State & Concurrent Neural TTS."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from rhenium_stack import constraint_solver, neural_tts
from rhenium_stack.blackboard_os import BlackboardOS
from rhenium_stack.world_contracts import MotionSpec, ShotSpec, ShotTimeline, WorldBible


def compile_shot_timeline(
    prompt: str,
    *,
    duration_sec: float = 12.0,
    aspect: str = "16:9",
    fps: int = 24,
    seed: int = 42,
    world_bible: WorldBible | None = None,
    voice_id: str = neural_tts.DEFAULT_VOICE_ID,
    work_dir: Path | None = None,
    synthesize_tts: bool = True,
) -> ShotTimeline:
    """Compiles a multi-shot 4-6s ShotTimeline grounded in WorldBible + StateLedger + Blackboard."""
    dur = max(4.0, min(float(duration_sec), 75.0))
    n_shots = max(2, min(10, round(dur / 5.0)))
    shot_len = round(dur / n_shots, 2)
    cameras = ("zoom_in", "pan_left", "orbit", "pan_right")

    bb = BlackboardOS(vault_dir=work_dir)
    shots: list[ShotSpec] = []
    cur_t = 0.0
    prev_ir = None

    for idx in range(n_shots):
        end_t = dur if idx == n_shots - 1 else round(cur_t + shot_len, 2)
        world_t = round(idx * 1.0, 2)
        cam = cameras[idx % len(cameras)]
        shot_prompt = f"{prompt.strip()} (shot {idx + 1}/{n_shots}, camera {cam})"
        state = bb.run_session(
            shot_prompt,
            world_bible=world_bible,
            time_t=world_t,
            camera_style=cam,
            seed=(seed + idx * 97) & 0x7FFFFFFF,
        )
        assert state.scene_ir is not None
        sc = state.scene_ir
        if prev_ir is not None:
            sc.era_tag = prev_ir.era_tag
            sc.optics.sun_azimuth_deg = prev_ir.optics.sun_azimuth_deg
            sc.optics.sun_vector = prev_ir.optics.sun_vector
        prev_ir = sc

        motion = MotionSpec(
            actor_motion={"type": "walking_stride", "velocity_mps": 1.1, "direction": [0.4, 0.2, 0.0]},
            machine_motion={"type": "mechanical_sweep", "rpm": 12.0} if "factory" in sc.era_tag or "aerospace" in sc.era_tag else {},
            nature_motion={"dust_drift": [0.35, -0.1, 0.08], "cloud_shift": 0.15},
        )
        first_p = f"{sc.visual_prompt_en}, opening frame along {cam} trajectory"
        last_p = f"{sc.visual_prompt_en}, progressed motion end frame along {cam} trajectory"
        shots.append(
            ShotSpec(
                shot_id=f"shot_{idx:02d}",
                index=idx,
                start_sec=round(cur_t, 2),
                end_sec=round(end_t, 2),
                time_t=world_t,
                scene_ir=sc,
                first_frame_prompt_en=first_p,
                last_frame_prompt_en=last_p,
                motion=motion,
                narration=prompt.strip(),
                engine="neural_fast",
            )
        )
        cur_t = end_t

    audio_tracks: list[dict[str, Any]] = []
    if synthesize_tts and work_dir is not None:
        tts_inputs = [
            {"narration_ar": s.narration or "مشهد تاريخي واقعي.", "target_sec": max(2.0, s.end_sec - s.start_sec)}
            for s in shots
        ]
        tts_res = neural_tts.synthesize_scenes_concurrent(tts_inputs, work_dir / "tts", voice_id=voice_id)
        audio_tracks = list(tts_res.get("clips") or [])

    timeline = ShotTimeline(
        timeline_id=f"tl_{uuid.uuid4().hex[:8]}",
        bible_id=world_bible.bible_id if world_bible else None,
        duration_sec=dur,
        fps=max(8, min(int(fps), 30)),
        aspect=aspect,
        shots=shots,
        audio_tracks=audio_tracks,
        engine_config={"primary_video_dit": "ltx-video-2b", "adapters": ["ltx-video-2b", "wan2.1-t2v-1.3b", "hunyuan-video"]},
    )
    constraint_solver.audit_timeline(timeline, world_bible=world_bible)
    return timeline
