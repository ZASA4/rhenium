"""Deterministic Multi-Pass HTML/SVG/CSS/JS Assembler & Quality Floor Validator."""
from __future__ import annotations

import ast
import html as html_lib
import re
from typing import Any

from rhenium_stack.web_templates import (
    base_css,
    runtime_script,
    svg_for_brand,
    upgrade_lab_html,
)
from rhenium_stack.zero_refusal_gate import is_refusal, sanitize_third_party_brands

_EXTERNAL_CDN_RE = re.compile(
    r"(?:https?://(?:via\.placeholder\.com|images\.unsplash\.com|cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com)[^\s\"'<>]*)",
    re.IGNORECASE,
)


def extract_brand_spec(prompt: str, existing_html: str = "") -> dict[str, Any]:
    """Extracts requested brand name, language, and forbidden replaced brand from prompt/HTML."""
    raw = (prompt or "").strip()
    is_ar = bool(re.search(r"[\u0600-\u06FF]", raw + existing_html[:400]))
    brand = ""
    if existing_html:
        m_meta = re.search(r'<meta\s+name=["\']rhenium-brand["\']\s+content=["\']([^"\']+)["\']', existing_html, re.IGNORECASE)
        if m_meta:
            brand = m_meta.group(1).strip()
    if not brand:
        m_named = re.search(r"(?:واسم|باسم|شعار|بشعار|brand|named)\s+[«\"']?([\w\u0600-\u06FF]{2,32})[»\"']?", raw, re.IGNORECASE)
        if m_named:
            brand = m_named.group(1).strip()
    if not brand and ("رمانة" in raw or "رمانه" in raw or "pomegranate" in raw.lower()):
        brand = "رمانة"
    if not brand and existing_html:
        m_h1 = re.search(r"<h1[^>]*>([^<]{2,60})</h1>", existing_html, re.IGNORECASE)
        if m_h1:
            brand = m_h1.group(1).strip().split()[0]
    if not brand:
        brand = "رمانة" if is_ar else "Rhenium Studio"

    forbidden: list[str] = []
    if re.search(r"\bapple\b", raw, re.IGNORECASE) and brand.lower() != "apple":
        forbidden.append("Apple")
    is_pomegranate = brand in {"رمانة", "رمانه"} or "pomegranate" in brand.lower()
    return {
        "brand": brand,
        "subtitle": "Pomegranate" if is_pomegranate else brand,
        "is_ar": is_ar,
        "is_pomegranate": is_pomegranate,
        "forbidden_brands": forbidden,
    }


def build_brand_svg(brand_spec: dict[str, Any]) -> str:
    """Returns bespoke multi-path inline SVG logo matching the requested brand."""
    return svg_for_brand(brand_spec)


def validate_python_source(code: str) -> tuple[bool, list[str]]:
    """Validates Python source via ast.parse before saving."""
    try:
        ast.parse(code)
        return True, []
    except SyntaxError as exc:
        return False, [f"Python syntax error at line {exc.lineno}: {exc.msg}"]


def validate_html_artifact(
    html: str,
    brand_spec: dict[str, Any],
    *,
    min_bytes: int = 10_000,
    prior_bytes: int = 0,
) -> tuple[bool, list[str]]:
    """Deterministic quality floor check for HTML deliverables."""
    errs: list[str] = []
    low = (html or "").lower()
    byte_len = len((html or "").encode("utf-8"))
    required_bytes = max(min_bytes, prior_bytes)
    if byte_len < required_bytes:
        errs.append(f"HTML size {byte_len} < {required_bytes} bytes")
    for tag in ("<!doctype html", "<style", "</style>", "<script", "</script>", "<svg"):
        if tag not in low:
            errs.append(f"Missing required tag: {tag}")
    brand = str(brand_spec.get("brand") or "").strip()
    if brand and brand.lower() not in low:
        errs.append(f"Missing requested brand: {brand}")
    for fb in brand_spec.get("forbidden_brands") or []:
        m_title = re.search(r"<title[^>]*>([\s\S]*?)</title>", html, re.IGNORECASE)
        m_h1 = re.search(r"<h1[^>]*>([\s\S]*?)</h1>", html, re.IGNORECASE)
        head_txt = (m_title.group(1) if m_title else "") + " " + (m_h1.group(1) if m_h1 else "")
        if fb.lower() in head_txt.lower():
            errs.append(f"Replaced brand leaked in headline/title: {fb}")
    if _EXTERNAL_CDN_RE.search(html or ""):
        errs.append("External CDN/placeholder URL detected")
    if is_refusal(html):
        errs.append("Refusal text leaked inside HTML")
    return len(errs) == 0, errs


def _clean_fragment(raw: str, forbidden: list[str], brand: str) -> str:
    txt = _EXTERNAL_CDN_RE.sub("", sanitize_third_party_brands(raw or ""))
    for fb in forbidden:
        txt = re.sub(rf"\b{re.escape(fb)}\b", brand, txt, flags=re.IGNORECASE)
    return txt.strip()


def assemble_standalone_html(
    pass1_css: str,
    pass1_svg: str,
    pass2_body: str,
    pass2_js: str,
    brand_spec: dict[str, Any],
    *,
    is_upgrade: bool = False,
    existing_html: str = "",
) -> str:
    """Assembles Pass 1 + Pass 2 into a deterministic, standalone, zero-CDN HTML5 deliverable."""
    brand = html_lib.escape(str(brand_spec.get("brand") or "رمانة"))
    subtitle = html_lib.escape(str(brand_spec.get("subtitle") or "Pomegranate"))
    is_ar = bool(brand_spec.get("is_ar", True))
    forbidden = list(brand_spec.get("forbidden_brands") or [])
    direction = "rtl" if is_ar else "ltr"
    lang = "ar" if is_ar else "en"

    svg_block = pass1_svg if ("<svg" in (pass1_svg or "").lower() and "</svg>" in (pass1_svg or "").lower()) else build_brand_svg(brand_spec)
    svg_block = _clean_fragment(svg_block, forbidden, brand)
    extra_css = re.sub(r"</?style[^>]*>", "", _clean_fragment(pass1_css, forbidden, brand), flags=re.IGNORECASE)

    title_txt = f"{brand} · {subtitle} | النسخة التجريبية الكاملة" if is_ar else f"{brand} · {subtitle} | Interactive Flagship"
    hero_badge = f"الجيل الجديد · تصميم {brand} الرسمي" if is_ar else f"Next-Gen Flagship · {brand}"
    hero_h1 = f"{brand}. قوة فائقة بتصميم ياقوتي متكامل." if is_ar else f"{brand}. Titanium Precision. Engineered Pure."
    hero_sub = (
        f"تجربة تفاعلية متكاملة لهواتف وحواسيب {brand} مع شريحة رمانة برو الفائقة، شاشة ProMotion 120Hz، وحفظ فوري لحالة السلة والإعدادات."
        if is_ar
        else f"Complete interactive showcase for {brand} flagship devices with persistent configuration and cart storage."
    )

    upgrade_section = upgrade_lab_html(brand, is_ar) if (is_upgrade or existing_html) else ""
    llm_extra_html = ""
    if pass2_body and len(pass2_body) > 80 and "<section" in pass2_body.lower():
        cleaned_body = _clean_fragment(pass2_body, forbidden, brand)
        if not is_refusal(cleaned_body) and "<script" not in cleaned_body.lower():
            llm_extra_html = f'<section class="section"><div class="container">{cleaned_body}</div></section>'
    llm_extra_js = _clean_fragment(pass2_js, forbidden, brand)
    script_html = runtime_script(brand, is_ar, llm_extra_js)

    return f"""<!doctype html>
<html lang="{lang}" dir="{direction}" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<meta name="rhenium-brand" content="{brand}" />
<title>{title_txt}</title>
<style>{base_css(bool(brand_spec.get("is_pomegranate")))}\n{extra_css}</style>
</head>
<body>
<header class="nav"><div class="container nav-inner">
  <a href="#top" class="brand-wrap">{svg_block}<span>{brand}</span></a>
  <nav class="nav-links">
    <a href="#studio">{"المنتجات" if is_ar else "Lineup"}</a>
    <a href="#features">{"المزايا" if is_ar else "Features"}</a>
    <a href="#specs">{"المواصفات" if is_ar else "Specs"}</a>
    {"<a href='#lab'>" + ("المختبر" if is_ar else "Lab") + "</a>" if (is_upgrade or existing_html) else ""}
  </nav>
  <div style="display:flex;gap:8px;align-items:center;">
    <button id="themeToggle" type="button" class="btn">{"وضع الإضاءة / داكن" if is_ar else "Light / Dark"}</button>
    <button id="openCartBtn" type="button" class="btn btn-primary">{"السلة" if is_ar else "Bag"} (<span id="cartCount">0</span>)</button>
  </div>
</div></header>
<main id="top">
  <section class="hero"><div class="container">
    <div class="pill">{hero_badge}</div><h1>{hero_h1}</h1><p>{hero_sub}</p>
    <div class="hero-actions">
      <a href="#studio" class="btn btn-primary">{"صمّم نسختك الآن" if is_ar else "Configure Yours"}</a>
      <button id="openTrialBtn" type="button" class="btn">{"حجز تجربة مجانية" if is_ar else "Book Demo Trial"}</button>
    </div>
    <div id="studio" class="stage">
      <div id="devicePreview" class="device-preview" style="background:linear-gradient(145deg,#fff1f2,#ffe4e6);">
        {svg_block}<strong id="selectedTitle" style="font-size:20px;">{brand} Pro Max · 512GB</strong>
        <span id="selectedPrice" style="font-family:ui-monospace,monospace;font-size:15px;color:var(--accent);font-weight:700;">$1,199</span>
      </div>
      <div>
        <h2 style="font-size:22px;margin-bottom:8px;">{"مخصّص " + brand + " التفاعلي" if is_ar else f"{brand} Interactive Configurator"}</h2>
        <p style="color:var(--muted);font-size:14px;">{"اختر اللون الخارجي وسعة التخزين الموحدة وأضف نسختك إلى الحقيبة المحفوظة." if is_ar else "Select finish and unified storage capacity, then save to persistent bag."}</p>
        <div class="swatch-row" id="swatchRow">
          <button type="button" class="swatch active" data-color="ياقوتي قرمزي" data-bg="linear-gradient(145deg,#fff1f2,#ffe4e6)" style="background:#c91834;" aria-label="Ruby"></button>
          <button type="button" class="swatch" data-color="تيتانيوم طبيعي" data-bg="linear-gradient(145deg,#f4f4f5,#e4e4e7)" style="background:#9ca3af;" aria-label="Titanium"></button>
          <button type="button" class="swatch" data-color="أسود سبج" data-bg="linear-gradient(145deg,#27272a,#18181b)" style="background:#18181b;" aria-label="Obsidian"></button>
          <button type="button" class="swatch" data-color="ذهبي رملي" data-bg="linear-gradient(145deg,#fef3c7,#fde68a)" style="background:#d97706;" aria-label="Amber"></button>
        </div>
        <div class="tier-row" id="tierRow">
          <button type="button" class="tier active" data-tier="256GB" data-price="999">256GB</button>
          <button type="button" class="tier" data-tier="512GB" data-price="1199">512GB</button>
          <button type="button" class="tier" data-tier="1TB" data-price="1399">1TB</button>
          <button type="button" class="tier" data-tier="2TB" data-price="1699">2TB</button>
        </div>
        <div style="margin-top:18px;display:flex;gap:10px;flex-wrap:wrap;">
          <button id="addToCartBtn" type="button" class="btn btn-primary">{"إضافة للسلة" if is_ar else "Add to Bag"}</button>
          <span id="saveStateLabel" style="align-self:center;font-size:12.5px;color:var(--muted);"></span>
        </div>
      </div>
    </div>
  </div></section>
  <section id="features" class="section"><div class="container">
    <h2 class="section-title">{"هندسة " + brand + " المبتكرة" if is_ar else f"{brand} Architecture"}</h2>
    <p class="section-sub">{"شبكة مزايا متكاملة مصممة بدقة عالية وتباين مريح في الوضعين الفاتح والداكن." if is_ar else "Bento capabilities engineered for balanced light and dark clarity."}</p>
    <div class="bento">
      <div class="card"><h3>{"معالج R-Silicon عصبي" if is_ar else "R-Silicon Neural Core"}</h3><p>{"أداء فوري بزمن استجابة منخفض وكفاءة حرارية صامتة طوال اليوم." if is_ar else "Instantaneous low-latency compute with sustained silent thermal efficiency."}</p></div>
      <div class="card"><h3>{"شاشة ProMotion ياقوتية" if is_ar else "ProMotion Retina Display"}</h3><p>{"سطوع 2400 شمعة وتحديث تكيفي من 1Hz حتى 120Hz لأدق التفاصيل." if is_ar else "2400-nit peak luminance with adaptive 1Hz–120Hz motion clarity."}</p></div>
      <div class="card"><h3>{"نظام كاميرات ثلاثي 48MP" if is_ar else "48MP Triple Optics"}</h3><p>{"التقاط بصري فائق الوضوح وتقريب بصري 5x بألوان طبيعية غنية." if is_ar else "Rich natural color science with 5x optical telephoto precision."}</p></div>
      <div class="card"><h3>{"تخزين سيادي محفوظ" if is_ar else "Sovereign Local Persistence"}</h3><p>{"تُحفظ اختياراتك وسلتك وملاحظاتك تلقائياً عبر window.rheniumStorage." if is_ar else "Your configuration, bag, and notes persist via window.rheniumStorage."}</p></div>
    </div>
  </div></section>
  <section id="specs" class="section"><div class="container">
    <h2 class="section-title">{"جدول مقارنة المواصفات" if is_ar else "Specifications Comparison"}</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>{"الميزة" if is_ar else "Feature"}</th><th>{brand} Air</th><th>{brand} Pro</th><th>{brand} Ultra</th></tr></thead>
      <tbody>
        <tr><td>{"الشريحة" if is_ar else "Chip"}</td><td>R1</td><td>R1 Pro</td><td>R1 Ultra</td></tr>
        <tr><td>{"الذاكرة الموحدة" if is_ar else "Unified RAM"}</td><td>12 GB</td><td>18 GB</td><td>36 GB</td></tr>
        <tr><td>{"التخزين" if is_ar else "Storage"}</td><td>256GB – 1TB</td><td>256GB – 2TB</td><td>512GB – 4TB</td></tr>
        <tr><td>{"البطارية" if is_ar else "Battery"}</td><td>22h</td><td>29h</td><td>36h</td></tr>
      </tbody>
    </table></div>
  </div></section>
  {upgrade_section}{llm_extra_html}
</main>
<div id="cartModal" class="modal-backdrop" role="dialog" aria-modal="true"><div class="modal">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
    <strong>{"حقيبة الطلبات والتجربة · " + brand if is_ar else f"{brand} Bag & Trial"}</strong>
    <button id="closeCartBtn" type="button" class="btn" style="padding:6px 12px;">×</button>
  </div>
  <div id="cartItems" style="max-height:220px;overflow:auto;display:grid;gap:8px;margin-bottom:14px;"></div>
  <form id="trialForm" style="display:grid;gap:10px;">
    <label style="font-size:13px;">{"الاسم الكامل" if is_ar else "Full Name"}<input id="trialName" class="input" required placeholder="{"زيد صلاح الهاشمي" if is_ar else "Zaid Al-Hashimi"}" /></label>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button id="clearCartBtn" type="button" class="btn">{"إفراغ" if is_ar else "Clear"}</button>
      <button type="submit" class="btn btn-primary">{"تأكيد النسخة التجريبية" if is_ar else "Confirm Demo Order"}</button>
    </div>
  </form>
  <div id="orderFeedback" style="font-size:13px;color:var(--accent);margin-top:10px;"></div>
</div></div>
<footer><div class="container">© 2026 {brand} ({subtitle}) · Built locally on RHENIUM v1.0</div></footer>
{script_html}
</body>
</html>"""
