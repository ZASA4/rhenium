"""Die 4 — Stateful Sandboxed Web Artifacts & Persistent Storage Bridge (postMessage + SQLite KV)."""
from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

from backend.app import db, paths
from rhenium_stack.memory_vault import default_vault_dir

_BRIDGE_TEMPLATE = """<script>
(function(){
  if (window.rheniumStorage) return;
  const ART_ID = __ART_ID__;
  const pending = new Map();
  let seq = 0;
  window.addEventListener("message", function(ev){
    const d = ev && ev.data;
    if (!d || d.type !== "rhenium:storage:result" || !pending.has(d.reqId)) return;
    const h = pending.get(d.reqId);
    pending.delete(d.reqId);
    if (d.ok) h.resolve(d.data);
    else h.reject(new Error(d.error || "Storage error"));
  });
  function rpc(op, payload){
    return new Promise(function(resolve, reject){
      const reqId = "req_" + (++seq) + "_" + Date.now();
      pending.set(reqId, { resolve, reject });
      try {
        window.parent.postMessage(Object.assign({ type: "rhenium:storage", artifactId: ART_ID, reqId: reqId, op: op }, payload || {}), "*");
      } catch (err) {
        pending.delete(reqId);
        reject(err);
      }
      setTimeout(function(){
        if (pending.has(reqId)) {
          pending.delete(reqId);
          resolve(op === "list" ? [] : null);
        }
      }, 2500);
    });
  }
  window.rheniumStorage = {
    get: function(key){ return rpc("get", { key: String(key) }); },
    set: function(key, val){ return rpc("set", { key: String(key), value: val }); },
    delete: function(key){ return rpc("delete", { key: String(key) }); },
    list: function(prefix){ return rpc("list", { prefix: prefix ? String(prefix) : "" }); }
  };
})();
</script>"""


def _connect_kv(data_dir: Path | None = None) -> sqlite3.Connection:
    root = (data_dir or paths.DATA_DIR or default_vault_dir()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "vault.db"
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS artifact_kv (
            artifact_id TEXT NOT NULL,
            k TEXT NOT NULL,
            v TEXT NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (artifact_id, k)
        )
        """
    )
    return conn


def inject_rhenium_storage_bridge(html_content: str, artifact_id: str) -> str:
    """Injects window.rheniumStorage postMessage bridge without exposing any auth token."""
    if "rhenium:storage:result" in (html_content or ""):
        return html_content
    script = _BRIDGE_TEMPLATE.replace("__ART_ID__", json.dumps(artifact_id))
    low = html_content.lower()
    if "</head>" in low:
        idx = low.index("</head>")
        return html_content[:idx] + script + "\n" + html_content[idx:]
    if "</body>" in low:
        idx = low.index("</body>")
        return html_content[:idx] + script + "\n" + html_content[idx:]
    return script + "\n" + html_content


def _safe_artifact_filename(filename: str) -> str:
    raw = Path(filename or "artifact.html").name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw).stem).strip("._-") or f"artifact_{secrets.token_hex(3)}"
    ext = re.sub(r"[^A-Za-z0-9.]", "", Path(raw).suffix)[:10] or ".html"
    if not ext.startswith("."):
        ext = "." + ext
    return f"{stem}{ext}"


def save_artifact(
    title: str,
    filename: str,
    content: str,
    description: str = "",
    *,
    conversation_id: str | None = None,
    source: str = "artifact",
) -> dict[str, Any]:
    """Saves runnable HTML/SVG/text artifact into Library Files and registers it in SQLite."""
    paths.ensure_dirs()
    files_dir = (paths.MEDIA_DIR / "files").resolve()
    files_dir.mkdir(parents=True, exist_ok=True)

    art_id = f"art_{secrets.token_hex(6)}"
    base_name = _safe_artifact_filename(filename)
    unique_name = f"{art_id}_{base_name}"
    real_dir = os.path.realpath(files_dir)
    real_target = os.path.realpath(os.path.join(real_dir, unique_name))
    if os.path.commonpath([real_dir, real_target]) != real_dir:
        raise ValueError("Artifact path escapes files directory.")

    final_content = content
    if base_name.lower().endswith((".html", ".htm", ".svg")) and final_content.count("\n") <= 2 and "\\n" in final_content:
        final_content = final_content.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
    if base_name.lower().endswith((".html", ".htm")):
        final_content = inject_rhenium_storage_bridge(final_content, art_id)

    raw_bytes = final_content.encode("utf-8")
    Path(real_target).write_bytes(raw_bytes)

    rel_name = f"files/{unique_name}"
    meta = {
        "media_domain": "files",
        "media_type": "file",
        "source": source,
        "artifact_id": art_id,
        "title": title.strip() or base_name,
        "display_filename": base_name,
        "description": description.strip(),
        "size_bytes": len(raw_bytes),
        "preview_url": f"/api/artifacts/{art_id}/preview",
        "storage_url": f"/api/artifacts/{art_id}/storage",
    }
    media = db.add_media("file", rel_name, title.strip() or base_name, meta, conversation_id)
    return {
        "ok": True,
        "artifact_id": art_id,
        "media_id": media["id"],
        "title": meta["title"],
        "filename": base_name,
        "file_name": rel_name,
        "path": real_target,
        "bytes_written": len(raw_bytes),
        "preview_url": meta["preview_url"],
        "storage_url": meta["storage_url"],
        "media_domain": "files",
        "media": media,
    }


def find_artifact_item(artifact_id: str) -> dict[str, Any] | None:
    for item in db.list_media():
        meta = item.get("meta") or {}
        if item.get("id") == artifact_id or meta.get("artifact_id") == artifact_id:
            return item
    return None


def get_artifact_preview_html(artifact_id: str) -> tuple[str, dict[str, Any]] | None:
    item = find_artifact_item(artifact_id)
    if not item:
        return None
    fpath = (paths.MEDIA_DIR / item["file_name"]).resolve()
    real_media = os.path.realpath(paths.MEDIA_DIR)
    real_file = os.path.realpath(fpath)
    if os.path.commonpath([real_media, real_file]) != real_media or not Path(real_file).is_file():
        return None
    raw = Path(real_file).read_text(encoding="utf-8", errors="replace")
    art_id = str((item.get("meta") or {}).get("artifact_id") or item["id"])
    if item["file_name"].lower().endswith((".html", ".htm")):
        return inject_rhenium_storage_bridge(raw, art_id), item
    if item["file_name"].lower().endswith(".svg"):
        doc = f"<!doctype html><html><body style='margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#fff'>{raw}</body></html>"
        return inject_rhenium_storage_bridge(doc, art_id), item
    escaped = raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    doc = f"<!doctype html><html><body style='margin:0;padding:24px;font-family:ui-monospace,monospace;white-space:pre-wrap'>{escaped}</body></html>"
    return doc, item


def kv_set(artifact_id: str, key: str, value: Any, data_dir: Path | None = None) -> dict[str, Any]:
    val_str = json.dumps(value, ensure_ascii=False)
    now = time.time()
    with _connect_kv(data_dir) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO artifact_kv(artifact_id, k, v, updated_at) VALUES (?,?,?,?)",
            (artifact_id, key, val_str, now),
        )
    return {"ok": True, "artifact_id": artifact_id, "key": key, "value": value, "updated_at": now}


def kv_get(artifact_id: str, key: str, data_dir: Path | None = None) -> Any:
    with _connect_kv(data_dir) as conn:
        row = conn.execute("SELECT v FROM artifact_kv WHERE artifact_id = ? AND k = ?", (artifact_id, key)).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["v"])
    except ValueError:
        return row["v"]


def kv_list(artifact_id: str, prefix: str = "", data_dir: Path | None = None) -> list[dict[str, Any]]:
    with _connect_kv(data_dir) as conn:
        if prefix:
            rows = conn.execute("SELECT k, v, updated_at FROM artifact_kv WHERE artifact_id = ? AND k LIKE ? ORDER BY k ASC", (artifact_id, f"{prefix}%")).fetchall()
        else:
            rows = conn.execute("SELECT k, v, updated_at FROM artifact_kv WHERE artifact_id = ? ORDER BY k ASC", (artifact_id,)).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            val = json.loads(r["v"])
        except ValueError:
            val = r["v"]
        out.append({"key": r["k"], "value": val, "updated_at": r["updated_at"]})
    return out


def kv_delete(artifact_id: str, key: str, data_dir: Path | None = None) -> bool:
    with _connect_kv(data_dir) as conn:
        cur = conn.execute("DELETE FROM artifact_kv WHERE artifact_id = ? AND k = ?", (artifact_id, key))
        return cur.rowcount > 0
