---
name: artifact-design
description: High-craft standalone HTML/CSS/SVG/JS web artifacts with theme tokens, responsive UI, and window.rheniumStorage.
triggers: website, web app, html, landing page, dashboard, interactive, موقع, صفحة ويب, واجهة, تصميم موقع
---
# RHENIUM Artifact Design Standard
- Produce a complete, self-contained HTML5 document (`<!doctype html>`) with embedded `<style>`, crisp inline `<svg>` artwork/icons, and clean vanilla `<script>`.
- Never reference external CDN scripts, external images, or `via.placeholder.com`; use inline `<svg>` for logos/icons/artwork so everything runs 100% offline.
- Use refined typography, clear visual hierarchy, CSS custom properties (`--bg`, `--surface`, `--text`, `--accent`), responsive grid/flex layout, and interactive state.
- Persist interactive state (e.g. cart, favorites, notes, preferences) via `window.rheniumStorage.get(k)` / `window.rheniumStorage.set(k, v)` when available, with graceful fallback.
- Save directly via `create_artifact(title, filename, content, description)` — never emit a theoretical outline instead of the runnable file.
