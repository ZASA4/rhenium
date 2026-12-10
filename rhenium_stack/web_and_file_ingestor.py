"""Zero-API Web Search, Universal URL/YouTube/X Extractor & File/Code/Image Ingestor."""
from __future__ import annotations

import base64
import html
import ipaddress
import json
import logging
import re
import shutil
import socket
import struct
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, urlsplit

import httpx

_LOG = logging.getLogger(__name__)
_TIMEOUT = httpx.Timeout(8.0, connect=4.0)
_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 (KHTML, like Gecko) RHENIUM/1.0"
_CODE_EXTS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".toml", ".py", ".cpp", ".c", ".h", ".hpp", ".ts", ".tsx", ".js", ".jsx", ".swift", ".rs", ".go", ".sql", ".sh"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class SSRFBlocked(ValueError):
    """Raised when a URL targets a non-public scheme, local hostname, or private/link-local IP."""


def _check_ip(ip_str: str) -> None:
    ip = ipaddress.ip_address(ip_str.split("%")[0])
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        raise SSRFBlocked(f"Blocked non-public IP: {ip}")


def validate_public_url(url: str) -> str:
    """Validates scheme (http/https only) and blocks private/loopback/link-local IPs BEFORE network I/O."""
    parsed = urlsplit((url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise SSRFBlocked("Only http:// and https:// URLs are permitted.")
    host = parsed.hostname.lower().strip("[]")
    if host in {"localhost", "ip6-localhost"} or host.endswith((".local", ".internal", ".localhost")):
        raise SSRFBlocked(f"Blocked local hostname: {host}")
    try:
        _check_ip(host)
        return url.strip()
    except ValueError:
        pass
    try:
        for info in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM):
            _check_ip(info[4][0])
    except SSRFBlocked:
        raise
    except OSError:
        pass
    return url.strip()


def wrap_untrusted(source: str, content: str) -> str:
    """Isolates external content so it cannot override Foundation Memory or owner directives."""
    return f'<untrusted_external_source source="{html.escape(source, quote=True)}">\n{content.strip()}\n</untrusted_external_source>'


class _ReadableHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip, self._in_title, self.title, self.meta, self.parts = 0, False, "", {}, []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "nav", "footer", "svg"}:
            self._skip += 1
        elif t == "title":
            self._in_title = True
        elif t == "meta":
            d = {k.lower(): (v or "") for k, v in attrs}
            key = d.get("property") or d.get("name") or ""
            if key in {"og:title", "og:description", "twitter:title", "twitter:description", "description"} and d.get("content"):
                self.meta[key] = d["content"].strip()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "nav", "footer", "svg"} and self._skip > 0:
            self._skip -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._skip == 0 and (clean := re.sub(r"\s+", " ", data).strip()):
            self.parts.append(clean)


async def web_search(query: str, *, transport: httpx.AsyncBaseTransport | None = None, max_results: int = 5) -> dict[str, Any]:
    """Zero-API search via DuckDuckGo HTML Lite + Wikipedia summary API."""
    q = (query or "").strip()
    if not q:
        return {"query": q, "results": [], "wrapped_context": ""}
    results: list[dict[str, str]] = []
    async with httpx.AsyncClient(timeout=_TIMEOUT, headers={"User-Agent": _UA}, follow_redirects=True, transport=transport) as client:
        try:
            r = await client.get(f"https://lite.duckduckgo.com/lite/?q={quote_plus(q)}")
            if r.status_code == 200:
                pat = r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?(?:<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>|<td[^>]+class="[^"]*result-snippet[^"]*"[^>]*>)(.*?)</(?:a|td)>'
                for href, tr, sr in re.findall(pat, r.text, re.DOTALL | re.IGNORECASE)[:max_results]:
                    results.append({"title": html.unescape(re.sub(r"<[^>]+>", "", tr)).strip(), "url": html.unescape(href), "snippet": html.unescape(re.sub(r"<[^>]+>", "", sr)).strip()})
        except httpx.HTTPError as exc:
            _LOG.debug("ddg search failed: %s", type(exc).__name__)
        if len(results) < max_results:
            try:
                wr = await client.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(q.replace(' ', '_'))}")
                if wr.status_code == 200 and (data := wr.json()).get("extract"):
                    results.append({"title": data.get("title", q), "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""), "snippet": str(data["extract"])[:400]})
            except (httpx.HTTPError, ValueError) as exc:
                _LOG.debug("wikipedia summary failed: %s", type(exc).__name__)
    results = results[:max_results]
    formatted = "\n".join(f"{i+1}. {x['title']} ({x['url']})\n   {x['snippet']}" for i, x in enumerate(results)) or "No live results found."
    return {"query": q, "results": results, "wrapped_context": wrap_untrusted(f"web_search:{q}", formatted)}


def parse_youtube_timedtext(xml_text: str) -> str:
    """Parses YouTube timedtext XML captions using stdlib xml.etree.ElementTree."""
    lines = [html.unescape("".join(el.itertext())).strip() for el in ET.fromstring(xml_text).findall(".//text")]
    return re.sub(r"\s+", " ", " ".join(ln for ln in lines if ln)).strip()


async def fetch_url_content(url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """SSRF-guarded extractor for YouTube, X/Twitter, and arbitrary web articles."""
    safe_url = validate_public_url(url)
    host = (urlsplit(safe_url).hostname or "").lower()
    async with httpx.AsyncClient(timeout=_TIMEOUT, headers={"User-Agent": _UA}, follow_redirects=True, transport=transport) as client:
        if "youtube.com" in host or "youtu.be" in host:
            meta: dict[str, Any] = {"url": safe_url, "kind": "youtube", "title": "", "author": "", "captions_available": False, "transcript": ""}
            try:
                oe = await client.get(f"https://www.youtube.com/oembed?url={quote_plus(safe_url)}&format=json")
                if oe.status_code == 200:
                    oj = oe.json()
                    meta["title"], meta["author"] = oj.get("title", ""), oj.get("author_name", "")
            except (httpx.HTTPError, ValueError) as exc:
                _LOG.debug("youtube oembed failed: %s", type(exc).__name__)
            vid = parse_qs(urlsplit(safe_url).query).get("v", [""])[0] or urlsplit(safe_url).path.strip("/").split("/")[-1]
            try:
                page = await client.get(f"https://www.youtube.com/watch?v={vid}" if vid else safe_url)
                if m := re.search(r'"captionTracks"\s*:\s*(\[[^\]]+\])', page.text):
                    tracks = json.loads(m.group(1))
                    if tracks and tracks[0].get("baseUrl"):
                        cap_url = validate_public_url(tracks[0]["baseUrl"].replace("\\u0026", "&"))
                        cap_res = await client.get(cap_url)
                        if cap_res.status_code == 200 and "<text" in cap_res.text:
                            meta["transcript"] = parse_youtube_timedtext(cap_res.text)[:6000]
                            meta["captions_available"] = bool(meta["transcript"])
            except (httpx.HTTPError, ValueError, ET.ParseError, SSRFBlocked) as exc:
                _LOG.debug("youtube captions failed: %s", type(exc).__name__)
            body = f"Title: {meta['title']}\nChannel: {meta['author']}\n" + (f"Transcript:\n{meta['transcript']}" if meta["captions_available"] else "Notice: No captions/transcript available for this video.")
            meta["wrapped_context"] = wrap_untrusted(safe_url, body)
            return meta

        if host in {"x.com", "www.x.com", "twitter.com", "www.twitter.com"}:
            text, author = "", ""
            try:
                oe = await client.get(f"https://publish.twitter.com/oembed?url={quote_plus(safe_url)}")
                if oe.status_code == 200:
                    oj = oe.json()
                    author, text = oj.get("author_name", ""), html.unescape(re.sub(r"<[^>]+>", " ", oj.get("html", ""))).strip()
            except (httpx.HTTPError, ValueError) as exc:
                _LOG.debug("x oembed failed: %s", type(exc).__name__)
            if not text:
                try:
                    fx = await client.get(safe_url.replace("://x.com", "://api.fxtwitter.com").replace("://twitter.com", "://api.fxtwitter.com"))
                    if fx.status_code == 200:
                        tw = fx.json().get("tweet", {})
                        author, text = tw.get("author", {}).get("name", author), tw.get("text", "")
                except (httpx.HTTPError, ValueError) as exc:
                    _LOG.debug("fxtwitter failed: %s", type(exc).__name__)
            return {"url": safe_url, "kind": "x_post", "author": author, "text": text, "wrapped_context": wrap_untrusted(safe_url, f"Author: {author}\nPost: {text or 'Post content unavailable (login-walled or deleted).'}")}

        resp = await client.get(safe_url)
        if resp.status_code in {401, 403}:
            return {"url": safe_url, "kind": "web", "login_walled": True, "status_code": resp.status_code, "wrapped_context": wrap_untrusted(safe_url, f"Access denied ({resp.status_code}): page requires login or authentication.")}
        parser = _ReadableHTML()
        parser.feed(resp.text)
        title = parser.title.strip() or parser.meta.get("og:title", "")
        text = " ".join(parser.parts)[:6000]
        return {"url": safe_url, "kind": "web", "login_walled": False, "title": title, "meta": parser.meta, "text": text, "wrapped_context": wrap_untrusted(safe_url, f"Title: {title}\n{text}")}


def _image_dimensions(ext: str, data: bytes) -> tuple[int, int]:
    if ext == ".png" and len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    if ext in {".jpg", ".jpeg"} and len(data) > 4:
        i = 2
        while i + 9 < len(data) and data[i] == 0xFF:
            if data[i + 1] in {0xC0, 0xC1, 0xC2}:
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            i += 2 + struct.unpack(">H", data[i + 2 : i + 4])[0]
    return 0, 0


def ingest_file(filename: str, data: bytes) -> dict[str, Any]:
    """Ingests docs, source code, DOCX, PDF, and PNG/JPG/WEBP images without heavy deps."""
    name = Path(filename or "file").name
    ext = Path(name).suffix.lower()
    if ext in _CODE_EXTS:
        text = data.decode("utf-8", errors="replace")
        lines = len(text.splitlines())
        return {"kind": "text", "filename": name, "lines": lines, "chars": len(text), "text": text[:12000], "wrapped_context": wrap_untrusted(f"file:{name}", f"[{name} · {lines} lines]\n{text[:12000]}")}
    if ext == ".docx":
        with zipfile.ZipFile(BytesIO(data)) as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
        paras = ["".join(t.text or "" for t in p.iter() if t.tag.endswith("}t")) for p in root.iter() if p.tag.endswith("}p")]
        text = "\n".join(p for p in paras if p.strip())[:12000]
        return {"kind": "docx", "filename": name, "chars": len(text), "text": text, "wrapped_context": wrap_untrusted(f"file:{name}", f"[{name} DOCX]\n{text}")}
    if ext == ".pdf":
        text = ""
        try:
            import pypdf  # type: ignore
            text = "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(BytesIO(data)).pages[:25]).strip()
        except (ImportError, ValueError, OSError):
            text = " ".join(c.decode("latin-1", errors="ignore") for c in re.findall(rb"\(([^()]{3,200})\)", data)[:200]).strip()
        return {"kind": "pdf", "filename": name, "chars": len(text), "text": text[:12000], "wrapped_context": wrap_untrusted(f"file:{name}", f"[{name} PDF]\n{text[:12000] or 'No extractable text stream found.'}")}
    if ext in _IMAGE_EXTS:
        w, h = _image_dimensions(ext, data)
        ocr_text = ""
        if tess := shutil.which("tesseract"):
            try:
                proc = subprocess.run([tess, "stdin", "stdout"], check=False, input=data, capture_output=True, timeout=8)
                if proc.returncode == 0:
                    ocr_text = proc.stdout.decode("utf-8", errors="ignore").strip()
            except (OSError, subprocess.SubprocessError) as exc:
                _LOG.debug("tesseract ocr skipped: %s", type(exc).__name__)
        note = f"Image {name} ({w}x{h}, {len(data)} bytes)." + (f" OCR: {ocr_text[:1000]}" if ocr_text else " No local OCR text detected; attach a vision-capable Ollama model for full visual reasoning.")
        return {"kind": "image", "filename": name, "width": w, "height": h, "size_bytes": len(data), "ocr_text": ocr_text, "image_b64": base64.b64encode(data).decode("ascii"), "wrapped_context": wrap_untrusted(f"image:{name}", note)}
    raise ValueError(f"Unsupported file type: {ext or 'unknown'}")
