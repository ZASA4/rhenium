"""System 2: Self-Learning Visual Entity Grounding System (Dec 2026).

Resolves modern vehicles, tech hardware, landmarks, and historical architecture/attire
from `backend/data/world_entities_2026.json` plus a user-writable learned cache
(`~/Library/Application Support/Rhenium/knowledge/learned_entities.json`), with a fast
2.5s non-blocking online factual lookup fallback and atomic persistence.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]+")
_EXPLICIT_CANDIDATE_RE = re.compile(
    r"\b(?:[A-Z0-9]{2,}(?:\s+[A-Z0-9][A-Za-z0-9\-]*){0,3}|[A-Z][a-z]+(?:\s+[A-Z0-9][A-Za-z0-9\-]*){1,3})\b"
)
_COMMON_NON_ENTITIES = {
    "cinematic", "video", "image", "photo", "photorealistic", "golden", "sunset",
    "sunrise", "night", "camera", "static", "zoom", "pan", "make", "create",
    "generate", "near", "roads", "road", "highway", "desert", "modern", "car",
}
_AMBIGUOUS_SINGLE_ALIASES = {"han", "هان", "tang", "تانج"}
_MODERN_ENTITY_CATEGORIES = {
    "automotive_ev",
    "automotive_supercar",
    "automotive_suv",
    "hardware",
    "industrial_tech",
    "landmark_modern",
}


def _default_kb_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "world_entities_2026.json"


def _default_learned_cache_path() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        base = Path(override).expanduser().resolve()
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Rhenium"
    else:
        base = Path.home() / ".local" / "share" / "rhenium"
    return base / "knowledge" / "learned_entities.json"


def normalize_entity_text(text: str) -> str:
    s = _DIACRITICS_RE.sub("", (text or "").lower())
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".rhen_ent_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class EntityGroundingEngine:
    """Bilingual local + self-learning entity-to-visual-geometry resolver."""

    def __init__(
        self,
        *,
        kb_path: Path | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.kb_path = kb_path or _default_kb_path()
        self.cache_path = cache_path or _default_learned_cache_path()
        self._kb_version, self._base_entities = self._load_entities_file(self.kb_path)
        _, self._learned_entities = self._load_entities_file(self.cache_path)

    @staticmethod
    def _load_entities_file(path: Path) -> tuple[str, list[dict[str, Any]]]:
        if not path.is_file():
            return "0", []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return str(data.get("version") or "1"), list(data.get("entities") or [])
        except (OSError, ValueError, TypeError):
            return "0", []

    def all_entities(self) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for item in self._base_entities:
            eid = str(item.get("id") or "")
            if eid:
                merged[eid] = item
        for item in self._learned_entities:
            eid = str(item.get("id") or "")
            if eid:
                merged[eid] = item
        return list(merged.values())

    def _match_local(self, prompt: str, *, era_classification: str | None = None) -> list[dict[str, Any]]:
        norm_prompt = f" {normalize_entity_text(prompt)} "
        if not norm_prompt.strip():
            return []
        scored: list[tuple[int, dict[str, Any]]] = []
        for ent in self.all_entities():
            if era_classification == "pre_1900_historical" and (
                ent.get("era") == "modern_contemporary" or ent.get("category") in _MODERN_ENTITY_CATEGORIES
            ):
                continue
            aliases = [str(ent.get("canonical_name") or ""), *(ent.get("aliases") or [])]
            best_len = 0
            matched_alias = ""
            for al in aliases:
                n_al = normalize_entity_text(al)
                if not n_al or len(n_al) < 2 or n_al in _AMBIGUOUS_SINGLE_ALIASES:
                    continue
                if f" {n_al} " in norm_prompt and len(n_al) > best_len:
                    best_len = len(n_al)
                    matched_alias = al
            if best_len > 0:
                scored.append((best_len, {**ent, "matched_alias": matched_alias, "source": ent.get("source") or "local_kb"}))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        # Deduplicate while preserving longest-match specificity
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for _, ent in scored:
            eid = str(ent.get("id") or "")
            if eid and eid not in seen_ids:
                seen_ids.add(eid)
                out.append(ent)
        return out

    def _extract_unmatched_query(self, prompt: str, matched: list[dict[str, Any]]) -> str | None:
        matched_norm = " ".join(
            normalize_entity_text(str(m.get("canonical_name") or "")) + " " + normalize_entity_text(str(m.get("matched_alias") or ""))
            for m in matched
        )
        for m in _EXPLICIT_CANDIDATE_RE.finditer(prompt or ""):
            cand = re.sub(r"\s+", " ", m.group(0)).strip()
            n_cand = normalize_entity_text(cand)
            if not n_cand or n_cand in _COMMON_NON_ENTITIES:
                continue
            if len(n_cand) < 4:
                continue
            if n_cand in matched_norm:
                continue
            return cand
        return None

    def _online_lookup(self, query: str, timeout_s: float = 2.5) -> dict[str, Any] | None:
        slug = re.sub(r"\s+", "_", query.strip())
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        try:
            with httpx.Client(timeout=min(2.5, max(0.3, float(timeout_s))), trust_env=False, follow_redirects=True) as client:
                resp = client.get(url, headers={"Accept": "application/json", "User-Agent": "RheniumEntityGrounder/1.0"})
                if resp.status_code != 200:
                    return None
                data = resp.json()
        except (httpx.HTTPError, ValueError, OSError, TimeoutError):
            return None

        extract = re.sub(r"\s+", " ", str(data.get("extract") or "")).strip()
        title = str(data.get("title") or query).strip()
        if not extract or len(extract) < 20:
            return None
        thumb = (data.get("thumbnail") or {}).get("source") or (data.get("originalimage") or {}).get("source")
        eid = "learned_" + re.sub(r"[^a-z0-9]+", "_", normalize_entity_text(title)).strip("_")[:48]
        return {
            "id": eid,
            "canonical_name": title,
            "category": "learned_entity",
            "era": "modern_contemporary" if re.search(r"20\d\d|electric|company|sedan|suv|aircraft|chip", extract, re.IGNORECASE) else "timeless",
            "aliases": [query.lower(), title.lower()],
            "visual_geometry": extract[:260],
            "lighting_signature": "natural environmental lighting",
            "materials": "authentic physical surface materials",
            "proportions": "accurate real-world scale",
            "reference_image_url": str(thumb) if thumb else None,
            "source": "online_learned",
        }

    def persist_learned_entity(self, entity: dict[str, Any]) -> dict[str, Any]:
        eid = str(entity.get("id") or "").strip()
        if not eid:
            raise ValueError("Learned entity requires a non-empty id.")
        existing = [e for e in self._learned_entities if str(e.get("id") or "") != eid]
        existing.append(entity)
        self._learned_entities = existing
        _atomic_write_json(
            self.cache_path,
            {"version": self._kb_version, "entities": self._learned_entities},
        )
        return entity

    def resolve(
        self,
        prompt: str,
        *,
        allow_online: bool = True,
        timeout_s: float = 2.5,
        era_classification: str | None = None,
    ) -> dict[str, Any]:
        eff_era = era_classification
        if eff_era is None:
            from backend.services.prompt_contract import PromptContractExtractor

            eff_era = PromptContractExtractor.extract(prompt).era_classification
        matched = self._match_local(prompt, era_classification=eff_era)
        online_used = False
        if (
            not matched
            and allow_online
            and os.environ.get("RHENIUM_HEADLESS") != "1"
        ):
            candidate = self._extract_unmatched_query(prompt, matched)
            if candidate:
                learned = self._online_lookup(candidate, timeout_s=timeout_s)
                if learned is not None:
                    self.persist_learned_entity(learned)
                    matched.append(learned)
                    online_used = True
        return {
            "kb_version": self._kb_version,
            "entities": matched,
            "entity_ids": [str(e["id"]) for e in matched if e.get("id")],
            "online_lookup_used": online_used,
        }

    @staticmethod
    def compose_grounded_prompt(prompt: str, grounding: dict[str, Any]) -> str:
        """Weaves concrete visual geometry into the prompt while compiling Arabic/mixed/historical scenes cleanly."""
        from backend.services.bilingual_visual_compiler import compile_visual_prompt

        era_cls = str(grounding.get("era_classification") or "timeless")
        base = compile_visual_prompt(prompt or "", era_classification=era_cls, allow_ollama=True)
        entities = list(grounding.get("entities") or [])
        if not entities:
            return base
        geo_parts: list[str] = []
        for ent in entities[:3]:
            cname = str(ent.get("canonical_name") or "").strip()
            geo = str(ent.get("visual_geometry") or "").strip()
            light = str(ent.get("lighting_signature") or "").strip()
            if cname and geo:
                seg = f"{cname}: {geo}"
                if light:
                    seg += f", {light}"
                geo_parts.append(seg)
        if not geo_parts:
            return base
        injected = "; ".join(geo_parts)
        return f"{base}. Visual geometry: {injected}"[:720]
