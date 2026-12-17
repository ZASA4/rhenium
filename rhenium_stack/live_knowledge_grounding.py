"""Live 5-Source World Knowledge & Cross-Lingual Temporal Grounding Engine for RHENIUM v1.0.

Grounds ANY documentary topic (cutting-edge technologies, world countries, past/present/future
history, geopolitics, science, medicine, space, economy) with up-to-the-month facts from:
  1) Google News RSS (Arabic + English, last 45 days)
  2) Wikipedia REST & Search API (Arabic + English concurrently)
  3) arXiv Live Research API (via automatic Arabic->English scientific concept bridge)
  4) Hacker News Algolia Live Tech/AI Pulse (last 45 days)
  5) Dynamic UTC Calendar Clock + Dual RAM/Disk 6h SHA-256 Cache + Graceful Offline Fallback
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import datetime
import hashlib
import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx

_AR_MONTHS: tuple[str, ...] = (
    "يناير",
    "فبراير",
    "مارس",
    "أبريل",
    "مايو",
    "يونيو",
    "يوليو",
    "أغسطس",
    "سبتمبر",
    "أكتوبر",
    "نوفمبر",
    "ديسمبر",
)

_SCI_TECH_RE = re.compile(
    r"(?:ذكاء\s+اصطناعي|تقني|فيزياء|كم|فضاء|مريخ|بطاري|طاقة|نووي|اندماج|طب|جين|روبوت|قطار|سيار|طائر|شرائح|رقائق|"
    r"ai|quantum|space|battery|fusion|nuclear|biotech|crispr|robot|semiconductor|evtol|maglev|physics|chip)",
    flags=re.IGNORECASE,
)

# Cross-lingual Arabic -> English concept bridge so pure Arabic prompts retrieve arXiv, EN Wikipedia & global tech news
_AR_TO_EN_CONCEPTS: tuple[tuple[str, str], ...] = (
    (r"الذكاء\s+الاصطناعي|ذكاء\s+اصطناعي", "artificial intelligence"),
    (r"الرقائق|الشرائح|أشباه\s+الموصلات", "semiconductor chips"),
    (r"السيارات\s+الكهربائية|سيارات\s+كهربائية", "electric vehicles"),
    (r"السيارات\s+الطائرة|طائرات\s+عمودية", "eVTOL flying car"),
    (r"القطارات\s+فائقة\s+السرعة|الماجليف|القطار\s+المغناطيسي", "maglev high-speed rail"),
    (r"بطاريات\s+الحالة\s+الصلبة|البطاريات", "solid-state battery"),
    (r"الحوسبة\s+الكمية|الكم", "quantum computing"),
    (r"الاندماج\s+النووي|الطاقة\s+النووية", "nuclear fusion energy"),
    (r"الفضاء|المريخ|جيمس\s+ويب", "space exploration Mars JWST"),
    (r"تعديل\s+الجينات|الطب|العلاج\s+الجيني", "CRISPR gene therapy medicine"),
    (r"الروبوتات|روبوت", "humanoid robotics"),
    (r"العراق|بغداد|سامراء|الملوية", "Iraq Baghdad Samarra history"),
    (r"الصين|سور\s+الصين", "China history technology"),
    (r"اليابان", "Japan"),
    (r"تركيا|إسطنبول", "Turkey Istanbul"),
    (r"مصر|الإسكندرية", "Egypt Alexandria"),
    (r"السعودية", "Saudi Arabia"),
    (r"الولايات\s+المتحدة|أمريكا", "United States"),
    (r"أوروبا", "Europe"),
    (r"الاقتصاد\s+العالمي|التجارة\s+العالمية", "global economy trade"),
)

_CACHE_TTL_SEC = 6 * 3600
_MEM_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_HTTP_HEADERS = {"User-Agent": "RHENIUM-v1.0-DocumentaryGrounder/1.0 (+local-research)"}


def get_temporal_context(now: datetime.datetime | None = None) -> dict[str, Any]:
    """Returns exact current calendar context so narration distinguishes past, latest-month present & future."""
    dt = now or datetime.datetime.now(datetime.UTC)
    month_ar = _AR_MONTHS[dt.month - 1]
    return {
        "iso_date": dt.strftime("%Y-%m-%d"),
        "year": dt.year,
        "month": dt.month,
        "month_ar": month_ar,
        "month_en": dt.strftime("%B"),
        "label_ar": f"{month_ar} {dt.year}",
        "label_en": dt.strftime("%B %Y"),
    }


def _knowledge_cache_dir() -> Path:
    override = os.environ.get("RHENIUM_KNOWLEDGE_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / "Library" / "Application Support" / "Rhenium" / "knowledge_cache_v1"


def _clean_topic_for_search(topic: str) -> str:
    txt = str(topic or "").strip()
    txt = re.sub(
        r"(?:اصنع|اعمل|سوي|انشئ|أنشئ|اكتب)\s+(?:لي\s+)?(?:فيديو|فيلم|وثائقي|مقطع)\s*(?:عن|حول)?",
        " ",
        txt,
        flags=re.IGNORECASE,
    )
    txt = re.sub(
        r"(?:بما\s+يتوافق\s+مع|بمدة|مدة\s+فيديو)[^\n.,،؛]{0,30}",
        " ",
        txt,
        flags=re.IGNORECASE,
    )
    txt = re.sub(r"\s+", " ", txt).strip(" .,،؛:؟!-\n\t")
    return txt[:140] or str(topic or "").strip()[:140]


def _extract_english_search_terms(query: str) -> str:
    """Extracts ASCII terms and bridges key Arabic scientific/geopolitical concepts into English search terms."""
    parts: list[str] = []
    ascii_toks = re.findall(r"[A-Za-z0-9\-]{2,}", query or "")
    if ascii_toks:
        parts.append(" ".join(ascii_toks[:8]))
    for ar_pat, en_gloss in _AR_TO_EN_CONCEPTS:
        if re.search(ar_pat, query or "", flags=re.IGNORECASE):
            parts.append(en_gloss)
        if len(parts) >= 4:
            break
    merged = " ".join(parts).strip()
    # Deduplicate tokens while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for tok in merged.split():
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(tok)
    return " ".join(uniq[:10])


def _strip_xml_tags(raw: str) -> str:
    txt = re.sub(r"<!\[CDATA\[([\s\S]*?)\]\]>", r"\1", raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", html.unescape(txt)).strip()


def _parse_google_news_rss(xml_text: str, *, max_items: int = 4) -> list[dict[str, str]]:
    """Dependency-free, Ruff-safe RSS parser extracting verified headlines, dates & publishers."""
    items: list[dict[str, str]] = []
    for m_item in re.finditer(r"<item\b[^>]*>([\s\S]*?)</item>", xml_text or "", flags=re.IGNORECASE):
        block = m_item.group(1)
        m_title = re.search(r"<title\b[^>]*>([\s\S]*?)</title>", block, flags=re.IGNORECASE)
        if not m_title:
            continue
        title = _strip_xml_tags(m_title.group(1))
        if not title or len(title) < 12:
            continue
        m_pub = re.search(r"<pubDate\b[^>]*>([\s\S]*?)</pubDate>", block, flags=re.IGNORECASE)
        m_src = re.search(r"<source\b[^>]*>([\s\S]*?)</source>", block, flags=re.IGNORECASE)
        pub_date = _strip_xml_tags(m_pub.group(1))[:16] if m_pub else ""
        source = _strip_xml_tags(m_src.group(1)) if m_src else ""
        items.append({"title": title[:180], "pub_date": pub_date, "source": source[:60]})
        if len(items) >= max_items:
            break
    return items


def _fetch_google_news(query: str, *, lang: str = "ar", timeout_s: float = 3.0) -> list[dict[str, str]]:
    if not query.strip():
        return []
    q = quote_plus(f"{query} when:45d")
    if lang == "ar":
        url = f"https://news.google.com/rss/search?q={q}&hl=ar&gl=EG&ceid=EG:ar"
    else:
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    with (
        contextlib.suppress(httpx.HTTPError, ValueError, OSError, TimeoutError),
        httpx.Client(timeout=timeout_s, headers=_HTTP_HEADERS, follow_redirects=True) as client,
    ):
        resp = client.get(url)
        if resp.status_code == 200 and "<item" in resp.text:
            return _parse_google_news_rss(resp.text, max_items=4)
    return []


def _fetch_wikipedia_summary(query: str, *, lang: str = "ar", timeout_s: float = 3.0) -> list[dict[str, str]]:
    if not query.strip():
        return []
    q = quote_plus(query)
    search_url = (
        f"https://{lang}.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={q}&srlimit=2&utf8=1&format=json"
    )
    out: list[dict[str, str]] = []
    with (
        contextlib.suppress(httpx.HTTPError, ValueError, KeyError, OSError, TimeoutError),
        httpx.Client(timeout=timeout_s, headers=_HTTP_HEADERS, follow_redirects=True) as client,
    ):
        s_resp = client.get(search_url)
        if s_resp.status_code != 200:
            return []
        hits = ((s_resp.json().get("query") or {}).get("search") or [])[:2]
        for hit in hits:
            title = str(hit.get("title") or "").strip()
            if not title:
                continue
            sum_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote_plus(title.replace(' ', '_'))}"
            r_sum = client.get(sum_url)
            if r_sum.status_code == 200:
                extract = str(r_sum.json().get("extract") or "").strip()
                if extract:
                    out.append({"title": title, "summary": extract[:360], "source": f"Wikipedia ({lang.upper()})"})
    return out


def _fetch_arxiv_latest(en_query: str, *, timeout_s: float = 3.0) -> list[dict[str, str]]:
    if len(en_query.strip()) < 4:
        return []
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{quote_plus(en_query)}"
        "&sortBy=submittedDate&sortOrder=descending&max_results=2"
    )
    items: list[dict[str, str]] = []
    with (
        contextlib.suppress(httpx.HTTPError, ValueError, OSError, TimeoutError),
        httpx.Client(timeout=timeout_s, headers=_HTTP_HEADERS, follow_redirects=True) as client,
    ):
        resp = client.get(url)
        if resp.status_code != 200:
            return []
        for m_ent in re.finditer(r"<entry\b[^>]*>([\s\S]*?)</entry>", resp.text, flags=re.IGNORECASE):
            blk = m_ent.group(1)
            mt = re.search(r"<title\b[^>]*>([\s\S]*?)</title>", blk, flags=re.IGNORECASE)
            mp = re.search(r"<published\b[^>]*>([\s\S]*?)</published>", blk, flags=re.IGNORECASE)
            if mt:
                items.append({
                    "title": _strip_xml_tags(mt.group(1))[:180],
                    "published": _strip_xml_tags(mp.group(1))[:10] if mp else "",
                    "source": "arXiv",
                })
    return items


def _fetch_hn_tech_pulse(en_query: str, *, timeout_s: float = 2.6) -> list[dict[str, str]]:
    """Fetches high-signal recent 45-day engineering/AI developments via Algolia HN public API (zero key)."""
    if len(en_query.strip()) < 4:
        return []
    cutoff_ts = int(time.time()) - 45 * 86400
    url = (
        f"https://hn.algolia.com/api/v1/search?query={quote_plus(en_query)}"
        f"&tags=story&numericFilters=created_at_i>{cutoff_ts},points>20&hitsPerPage=3"
    )
    out: list[dict[str, str]] = []
    with (
        contextlib.suppress(httpx.HTTPError, ValueError, KeyError, OSError, TimeoutError),
        httpx.Client(timeout=timeout_s, headers=_HTTP_HEADERS, follow_redirects=True) as client,
    ):
        resp = client.get(url)
        if resp.status_code != 200:
            return []
        for hit in (resp.json().get("hits") or [])[:3]:
            title = str(hit.get("title") or "").strip()
            created = str(hit.get("created_at") or "")[:10]
            if title and len(title) >= 12:
                out.append({"title": title[:180], "published": created, "source": "TechPulse"})
    return out


def _local_knowledge_vault_dir() -> Path:
    override = os.environ.get("RHENIUM_LOCAL_KNOWLEDGE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / "Library" / "Application Support" / "Rhenium" / "local_knowledge"


def _search_local_offline_vault(query: str, *, vault_dir: Path | None = None, max_items: int = 3) -> list[dict[str, str]]:
    """100% offline local knowledge retrieval from user's on-device markdown/text/json vault (0ms network)."""
    v_dir = vault_dir or _local_knowledge_vault_dir()
    if not v_dir.is_dir():
        return []
    tokens = {
        tok.lower()
        for tok in re.findall(r"[\u0621-\u064A]{3,}|[A-Za-z0-9]{3,}", query or "")
    }
    if not tokens:
        return []
    scored: list[tuple[int, dict[str, str]]] = []
    for fp in sorted(v_dir.glob("*")):
        if not fp.is_file() or fp.suffix.lower() not in {".txt", ".md", ".json"}:
            continue
        with contextlib.suppress(OSError, UnicodeDecodeError):
            body = fp.read_text(encoding="utf-8")[:4000]
            low = body.lower()
            hits = sum(1 for t in tokens if t in low)
            if hits > 0:
                snippet = re.sub(r"\s+", " ", body).strip()[:280]
                scored.append((hits, {"title": fp.stem, "summary": snippet, "source": "Local Vault"}))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:max_items]]


def fetch_live_knowledge_pack(
    topic: str,
    *,
    force_live: bool = False,
    timeout_s: float = 3.0,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """100% Offline-First local world-context gatherer (local clock + local vault; optional online ONLY if explicitly enabled)."""
    temporal = get_temporal_context()
    clean_q = _clean_topic_for_search(topic)
    en_q = _extract_english_search_terms(clean_q)
    local_notes = _search_local_offline_vault(clean_q)
    pack: dict[str, Any] = {
        "query": clean_q,
        "en_query": en_q,
        "temporal": temporal,
        "local_notes": local_notes,
        "news_recent": [],
        "encyclopedia": [],
        "research": [],
        "tech_pulse": [],
        "offline_mode": True,
        "live_fetched": False,
        "cache_hit": False,
    }

    # STRICT OFFLINE-FIRST DEFAULT: zero network calls unless user explicitly enables RHENIUM_ONLINE_GROUNDING=1
    online_enabled = os.environ.get("RHENIUM_ONLINE_GROUNDING", "0").strip().lower() in {"1", "true", "yes"}
    offline_flag = os.environ.get("RHENIUM_OFFLINE_KNOWLEDGE", "0").strip().lower() in {"1", "true", "yes"}
    if offline_flag or (not online_enabled and not force_live) or (os.environ.get("PYTEST_CURRENT_TEST") and not force_live):
        return pack

    pack["offline_mode"] = False
    c_key = hashlib.sha256(f"{clean_q}|{temporal['iso_date']}".encode()).hexdigest()[:24]
    mem_entry = _MEM_CACHE.get(c_key)
    if mem_entry is not None and (time.time() - mem_entry[0]) < _CACHE_TTL_SEC:
        hit_copy = dict(mem_entry[1])
        hit_copy["cache_hit"] = True
        return hit_copy

    c_dir = cache_dir or _knowledge_cache_dir()
    c_file = c_dir / f"lkg_{c_key}.json"
    if c_file.is_file():
        with contextlib.suppress(OSError, ValueError):
            if (time.time() - c_file.stat().st_mtime) < _CACHE_TTL_SEC:
                cached = json.loads(c_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("temporal"):
                    cached["cache_hit"] = True
                    _MEM_CACHE[c_key] = (time.time(), cached)
                    return cached

    is_ar = bool(re.search(r"[\u0600-\u06FF]", clean_q))
    is_sci = bool(_SCI_TECH_RE.search(clean_q))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        f_news_ar = pool.submit(_fetch_google_news, clean_q, lang="ar", timeout_s=timeout_s) if is_ar else None
        f_news_en = pool.submit(_fetch_google_news, en_q or clean_q, lang="en", timeout_s=timeout_s)
        f_wiki_ar = pool.submit(_fetch_wikipedia_summary, clean_q, lang="ar", timeout_s=timeout_s) if is_ar else None
        f_wiki_en = pool.submit(_fetch_wikipedia_summary, en_q or clean_q, lang="en", timeout_s=timeout_s) if (en_q or not is_ar) else None
        f_arxiv = pool.submit(_fetch_arxiv_latest, en_q, timeout_s=timeout_s) if (is_sci and en_q) else None
        f_hn = pool.submit(_fetch_hn_tech_pulse, en_q, timeout_s=min(2.6, timeout_s)) if (is_sci and en_q) else None

        news: list[dict[str, str]] = []
        for fut in (f_news_ar, f_news_en):
            if fut is not None:
                with contextlib.suppress(TimeoutError, OSError, RuntimeError):
                    news.extend(fut.result(timeout=timeout_s + 0.6))

        wiki: list[dict[str, str]] = []
        for fut in (f_wiki_ar, f_wiki_en):
            if fut is not None:
                with contextlib.suppress(TimeoutError, OSError, RuntimeError):
                    wiki.extend(fut.result(timeout=timeout_s + 0.6))

        research: list[dict[str, str]] = []
        if f_arxiv is not None:
            with contextlib.suppress(TimeoutError, OSError, RuntimeError):
                research.extend(f_arxiv.result(timeout=timeout_s + 0.6))

        tech_pulse: list[dict[str, str]] = []
        if f_hn is not None:
            with contextlib.suppress(TimeoutError, OSError, RuntimeError):
                tech_pulse.extend(f_hn.result(timeout=timeout_s + 0.6))

    seen_titles: set[str] = set()
    dedup_news: list[dict[str, str]] = []
    for item in news:
        key = item["title"].lower()[:60]
        if key not in seen_titles:
            seen_titles.add(key)
            dedup_news.append(item)

    pack["news_recent"] = dedup_news[:5]
    pack["encyclopedia"] = wiki[:3]
    pack["research"] = research[:2]
    pack["tech_pulse"] = tech_pulse[:2]
    pack["live_fetched"] = bool(pack["news_recent"] or pack["encyclopedia"] or pack["research"] or pack["tech_pulse"])

    if pack["live_fetched"]:
        _MEM_CACHE[c_key] = (time.time(), pack)
        with contextlib.suppress(OSError):
            c_dir.mkdir(parents=True, exist_ok=True)
            c_file.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    return pack


def format_live_grounding_prompt_block(pack: dict[str, Any]) -> str:
    """Formats local temporal clock + on-device local vault (and optional live evidence) compactly (<=1200 chars)."""
    t = pack.get("temporal") or get_temporal_context()
    lines = [
        f"CURRENT PRODUCTION DATE (الوعي الزمني المحلي): {t['iso_date']} ({t['label_ar']} / {t['label_en']}).",
        "OPERATING MODE: 100% Local Sovereign Intelligence—synthesize deep, verified historical, scientific, geopolitical, and technical knowledge for ANY requested topic directly on-device.",
    ]
    local_notes = list(pack.get("local_notes") or [])[:2]
    if local_notes:
        lines.append("ON-DEVICE LOCAL KNOWLEDGE VAULT:")
        for item in local_notes:
            lines.append(f"  * {item.get('title', '')}: {str(item.get('summary') or '')[:200]}")
    news = list(pack.get("news_recent") or [])[:3]
    if news:
        lines.append(f"LATEST VERIFIED DEVELOPMENTS (آخر مستجدات {t['label_ar']}):")
        for item in news:
            meta = " | ".join(x for x in (item.get("source"), item.get("pub_date")) if x)
            lines.append(f"  * {str(item.get('title') or '')[:120]}" + (f" [{meta}]" if meta else ""))
    wiki = list(pack.get("encyclopedia") or [])[:2]
    if wiki:
        lines.append("AUTHORITATIVE ENCYCLOPEDIA CONTEXT (الموسوعة والتاريخ ودول العالم):")
        for item in wiki:
            lines.append(f"  * {item.get('title', '')} ({item.get('source', 'Wikipedia')}): {str(item.get('summary') or '')[:200]}")
    research = list(pack.get("research") or [])[:1]
    if research:
        lines.append("LATEST SCIENTIFIC RESEARCH (أحدث الأبحاث):")
        for item in research:
            lines.append(f"  * {str(item.get('title') or '')[:120]} [arXiv {item.get('published', '')}]")
    pulse = list(pack.get("tech_pulse") or [])[:1]
    if pulse:
        lines.append("RECENT ENGINEERING & AI MILESTONES (نبض التقنية):")
        for item in pulse:
            lines.append(f"  * {str(item.get('title') or '')[:120]} [{item.get('published', '')}]")
    return "\n".join(lines)[:1200]
