"""Clean Standalone Light+Dark HTML5/CSS/SVG/JS Templates for RHENIUM Code Pipeline."""
from __future__ import annotations

import html as html_lib
import re
from typing import Any

_POMEGRANATE_SVG = """<svg viewBox="0 0 64 64" width="44" height="44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Pomegranate Logo">
  <defs>
    <radialGradient id="rumGrad" cx="38%" cy="32%" r="68%">
      <stop offset="0%" stop-color="#ff6b7a"/>
      <stop offset="52%" stop-color="#c91834"/>
      <stop offset="100%" stop-color="#6b0718"/>
    </radialGradient>
    <linearGradient id="crownGrad" x1="20" y1="4" x2="44" y2="18" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#e11d48"/><stop offset="100%" stop-color="#881337"/>
    </linearGradient>
  </defs>
  <path d="M24 14L21 6L27.5 11L32 4.5L36.5 11L43 6L40 14C37.5 15.2 26.5 15.2 24 14Z" fill="url(#crownGrad)"/>
  <path d="M32 14.5C18.5 14.5 10.5 24.5 10.5 37C10.5 50.2 19.8 59.5 32 59.5C44.2 59.5 53.5 50.2 53.5 37C53.5 24.5 45.5 14.5 32 14.5Z" fill="url(#rumGrad)"/>
  <path d="M23.5 24C19.2 27.5 17 33 17.5 39.5" stroke="#ffffff" stroke-opacity="0.38" stroke-width="2.6" stroke-linecap="round"/>
  <circle cx="32" cy="36" r="10.5" fill="#4c0519" fill-opacity="0.36"/>
  <path d="M28 31.5L31.5 29L35 31.5L34 35.5H29L28 31.5Z" fill="#fda4af"/>
  <path d="M25.5 37.5L29 35.8L31.5 39.2L28.8 42.5L25.5 40.5V37.5Z" fill="#fb7185"/>
  <path d="M33 36.8L36.8 35.5L39 39.2L35.8 42.6L32.8 40.2L33 36.8Z" fill="#f43f5e"/>
  <circle cx="32" cy="44.2" r="2.2" fill="#ffe4e6"/>
</svg>"""

_GENERIC_SVG = """<svg viewBox="0 0 64 64" width="44" height="44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Brand Emblem">
  <defs>
    <linearGradient id="rhBrandGrad" x1="8" y1="8" x2="56" y2="56" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#475569"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="48" height="48" rx="14" fill="url(#rhBrandGrad)"/>
  <path d="M22 42V22H33.5C38.5 22 41.5 24.8 41.5 29C41.5 32.5 39.2 35 35.5 35.8L42.5 42H36.2L30 36.2H27V42H22ZM27 31.8H33C35.2 31.8 36.5 30.7 36.5 29C36.5 27.2 35.2 26.2 33 26.2H27V31.8Z" fill="#f8fafc"/>
  <circle cx="46" cy="18" r="4" fill="#bbf246"/>
</svg>"""


def base_css(is_pomegranate: bool) -> str:
    """Returns responsive Light+Dark CSS token sheet for standalone web apps."""
    accent = "#c91834" if is_pomegranate else "#0f172a"
    accent_2 = "#f43f5e" if is_pomegranate else "#334155"
    return (
        f':root{{--bg:#fbfbfd;--fg:#111216;--muted:#5b606b;--card:#ffffff;--surface:#f2f3f7;--border:rgba(17,18,22,0.10);--accent:{accent};--accent2:{accent_2};--nav:rgba(251,251,253,0.82);}}'
        'html[data-theme="dark"]{--bg:#090a0d;--fg:#f5f6f8;--muted:#9aa1ad;--card:#12141a;--surface:#191c24;--border:rgba(255,255,255,0.12);--nav:rgba(9,10,13,0.82);}'
        '*{box-sizing:border-box;margin:0;padding:0;}html{scroll-behavior:smooth;}'
        'body{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","IBM Plex Sans Arabic",system-ui,sans-serif;background:var(--bg);color:var(--fg);line-height:1.6;transition:background .25s,color .25s;}'
        'a{color:inherit;text-decoration:none;}.container{max-width:1160px;margin:0 auto;padding:0 24px;}'
        '.nav{position:sticky;top:0;z-index:40;backdrop-filter:blur(18px);background:var(--nav);border-bottom:1px solid var(--border);}'
        '.nav-inner{height:64px;display:flex;align-items:center;justify-content:space-between;gap:16px;}'
        '.brand-wrap{display:flex;align-items:center;gap:10px;font-weight:700;font-size:18px;letter-spacing:-.02em;}'
        '.nav-links{display:flex;gap:20px;font-size:13.5px;color:var(--muted);flex-wrap:wrap;}.nav-links a:hover{color:var(--fg);}'
        '.btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;padding:10px 20px;border-radius:999px;font-weight:600;font-size:14px;border:1px solid var(--border);background:var(--card);color:var(--fg);cursor:pointer;transition:transform .18s;}'
        '.btn:hover{transform:translateY(-1px);}.btn-primary{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff;border-color:transparent;box-shadow:0 10px 28px rgba(201,24,52,.24);}'
        '.hero{padding:72px 0 56px;text-align:center;}.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;background:var(--surface);border:1px solid var(--border);font-size:12.5px;color:var(--muted);margin-bottom:18px;}'
        '.hero h1{font-size:clamp(34px,6vw,62px);line-height:1.08;letter-spacing:-.03em;margin-bottom:16px;}.hero p{max-width:660px;margin:0 auto 28px;color:var(--muted);font-size:18px;}'
        '.hero-actions{display:flex;justify-content:center;gap:12px;flex-wrap:wrap;margin-bottom:38px;}'
        '.stage{background:var(--card);border:1px solid var(--border);border-radius:28px;padding:28px;display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:24px;align-items:center;text-align:start;box-shadow:0 24px 60px rgba(0,0,0,.06);}'
        '.device-preview{min-height:240px;border-radius:22px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;padding:24px;border:1px solid var(--border);transition:background .35s;}'
        '.swatch-row,.tier-row{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px;}'
        '.swatch{width:28px;height:28px;border-radius:50%;border:2px solid transparent;cursor:pointer;transition:transform .15s;}.swatch.active{border-color:var(--fg);transform:scale(1.12);}'
        '.tier{padding:8px 14px;border-radius:12px;border:1px solid var(--border);background:var(--surface);font-size:13px;font-weight:600;cursor:pointer;color:var(--fg);}.tier.active{background:var(--accent);color:#fff;border-color:transparent;}'
        '.section{padding:52px 0;}.section-title{font-size:clamp(24px,3.6vw,38px);letter-spacing:-.02em;margin-bottom:10px;}.section-sub{color:var(--muted);margin-bottom:26px;font-size:15.5px;}'
        '.bento{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;}'
        '.card{background:var(--card);border:1px solid var(--border);border-radius:22px;padding:22px;transition:transform .2s,border-color .2s;}.card:hover{transform:translateY(-3px);border-color:var(--accent);}'
        '.card h3{font-size:17px;margin-bottom:8px;}.card p{color:var(--muted);font-size:14px;}'
        '.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:20px;background:var(--card);}table{width:100%;border-collapse:collapse;font-size:14px;}'
        'th,td{padding:14px 16px;border-bottom:1px solid var(--border);text-align:start;}th{background:var(--surface);font-weight:700;}'
        '.modal-backdrop{position:fixed;inset:0;background:rgba(0,0,0,.55);display:none;align-items:center;justify-content:center;padding:20px;z-index:60;}.modal-backdrop.open{display:flex;}'
        '.modal{width:100%;max-width:460px;background:var(--card);border:1px solid var(--border);border-radius:24px;padding:24px;box-shadow:0 24px 64px rgba(0,0,0,.28);}'
        '.input{width:100%;padding:10px 14px;border-radius:12px;border:1px solid var(--border);background:var(--surface);color:var(--fg);font:inherit;margin-top:6px;}'
        '.faq-item{border:1px solid var(--border);border-radius:16px;background:var(--card);margin-bottom:10px;overflow:hidden;}'
        '.faq-q{width:100%;text-align:start;padding:15px 18px;background:transparent;border:0;color:var(--fg);font-weight:600;font-size:14.5px;cursor:pointer;display:flex;justify-content:space-between;}'
        '.faq-a{padding:0 18px 16px;color:var(--muted);font-size:13.5px;display:none;}.faq-item.open .faq-a{display:block;}'
        'footer{border-top:1px solid var(--border);padding:34px 0 48px;color:var(--muted);font-size:13px;text-align:center;margin-top:32px;}'
    )


def svg_for_brand(brand_spec: dict[str, Any]) -> str:
    """Returns bespoke inline multi-path SVG emblem."""
    return _POMEGRANATE_SVG if brand_spec.get("is_pomegranate") else _GENERIC_SVG


def upgrade_lab_html(brand: str, is_ar: bool) -> str:
    """Generates interactive v2.0 lab section for real architectural upgrades."""
    return f"""
<section id="lab" class="section">
  <div class="container">
    <h2 class="section-title">{"مختبر التطوير والمقارنة الفورية · الإصدار ٢.٠" if is_ar else "Interactive Configurator & Benchmark Lab · v2.0"}</h2>
    <p class="section-sub">{"عدّل مواصفات المعالج والذاكرة وشاهد الأداء والسعر لحظياً مع حفظ الملاحظات والمفضلة." if is_ar else "Tune CPU/RAM tiers live with instant benchmark telemetry and persistent wishlist notes."}</p>
    <div class="bento">
      <div class="card">
        <h3>{"بحث وتصفية الطرازات" if is_ar else "Live Catalog Filter"}</h3>
        <input id="catalogFilter" class="input" type="search" placeholder="{"ابحث: Pro, Ultra, Air..." if is_ar else "Filter: Pro, Ultra, Air..."}" />
        <div id="catalogGrid" class="tier-row"></div>
      </div>
      <div class="card">
        <h3>{"محاكاة الأداء الحراري والرسومي" if is_ar else "Live Neural Benchmark"}</h3>
        <p id="benchSummary">{"النواة العصبية: 38 TOPS · كفاءة الطاقة: +42%" if is_ar else "Neural Engine: 38 TOPS · Efficiency: +42%"}</p>
        <div style="margin-top:12px;height:10px;border-radius:999px;background:var(--surface);overflow:hidden;">
          <div id="benchBar" style="height:100%;width:78%;background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .3s;"></div>
        </div>
        <button id="wishlistBtn" type="button" class="btn" style="margin-top:14px;">{"إضافة للمفضلة" if is_ar else "Save to Wishlist"}</button>
      </div>
      <div class="card">
        <h3>{"مفكرة المالك المحفوظة" if is_ar else "Persistent Studio Notes"}</h3>
        <textarea id="ownerNotes" class="input" rows="3" placeholder="{"اكتب ملاحظاتك هنا (تُحفظ تلقائياً)..." if is_ar else "Write persisted notes..."}"></textarea>
        <div id="noteStatus" style="font-size:12px;color:var(--muted);margin-top:6px;"></div>
      </div>
    </div>
    <div style="margin-top:24px;">
      <div class="faq-item open"><button type="button" class="faq-q"><span>{"هل يدعم متجر " + brand + " حفظ السلة والإعدادات محلياً؟"}</span><span>+</span></button><div class="faq-a">{"نعم، عبر جسر window.rheniumStorage المشفّر محلياً بدون أي خوادم خارجية."}</div></div>
      <div class="faq-item"><button type="button" class="faq-q"><span>{"ما الجديد في التطوير المعماري للإصدار الثاني؟"}</span><span>+</span></button><div class="faq-a">{"تمت إضافة مختبر المقارنة الفورية، بحث الطرازات، مفكرة المالك، وتبديل المظهر الفاتح والداكن."}</div></div>
    </div>
  </div>
</section>"""


def runtime_script(brand: str, is_ar: bool, extra_js: str) -> str:
    """Returns interactive JavaScript wired to window.rheniumStorage."""
    clean_extra = re.sub(r"</?script[^>]*>", "", extra_js or "", flags=re.IGNORECASE)
    return f"""<script>
(function(){{
  const store = window.rheniumStorage || {{
    async get(k){{ try {{ return JSON.parse(localStorage.getItem(k) || "null"); }} catch {{ return null; }} }},
    async set(k,v){{ try {{ localStorage.setItem(k, JSON.stringify(v)); }} catch {{}} return true; }}
  }};
  let state = {{ color:"ياقوتي قرمزي", bg:"linear-gradient(145deg,#fff1f2,#ffe4e6)", tier:"512GB", price:1199, theme:"light", cart:[], wishlist:[], note:"" }};
  const el = (id) => document.getElementById(id);

  function render(){{
    document.documentElement.setAttribute("data-theme", state.theme);
    el("selectedTitle").textContent = "{html_lib.escape(brand)} Pro Max · " + state.tier + " (" + state.color + ")";
    el("selectedPrice").textContent = "$" + Number(state.price).toLocaleString();
    el("devicePreview").style.background = state.bg;
    el("cartCount").textContent = String(state.cart.length);
    const list = el("cartItems");
    list.innerHTML = state.cart.length ? state.cart.map((it) => "<div style='padding:10px;border-radius:12px;background:var(--surface);display:flex;justify-content:space-between;'><span>"+it.tier+" · "+it.color+"</span><strong>$"+it.price+"</strong></div>").join("") : "<div style='color:var(--muted);font-size:13px;'>{"السلة فارغة حالياً." if is_ar else "Your bag is empty."}</div>";
    if (el("ownerNotes") && el("ownerNotes").value !== state.note) el("ownerNotes").value = state.note || "";
  }}
  async function persist(){{ await store.set("pomegranate_state", state); el("saveStateLabel").textContent = "{"تم الحفظ محلياً ✓" if is_ar else "Saved ✓"}"; }}

  el("themeToggle").addEventListener("click", () => {{ state.theme = state.theme === "light" ? "dark" : "light"; render(); persist(); }});
  el("swatchRow").querySelectorAll(".swatch").forEach(btn => btn.addEventListener("click", () => {{
    el("swatchRow").querySelectorAll(".swatch").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); state.color = btn.dataset.color; state.bg = btn.dataset.bg; render(); persist();
  }}));
  el("tierRow").querySelectorAll(".tier").forEach(btn => btn.addEventListener("click", () => {{
    el("tierRow").querySelectorAll(".tier").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); state.tier = btn.dataset.tier; state.price = Number(btn.dataset.price);
    if (el("benchBar")) el("benchBar").style.width = state.tier === "2TB" ? "98%" : state.tier === "1TB" ? "90%" : "78%";
    render(); persist();
  }}));
  el("addToCartBtn").addEventListener("click", () => {{ state.cart.push({{ tier:state.tier, color:state.color, price:state.price }}); render(); persist(); }});
  el("openCartBtn").addEventListener("click", () => el("cartModal").classList.add("open"));
  el("openTrialBtn").addEventListener("click", () => el("cartModal").classList.add("open"));
  el("closeCartBtn").addEventListener("click", () => el("cartModal").classList.remove("open"));
  el("clearCartBtn").addEventListener("click", () => {{ state.cart = []; render(); persist(); }});
  el("trialForm").addEventListener("submit", (e) => {{
    e.preventDefault();
    el("orderFeedback").textContent = "{"تم تسجيل طلب التجربة بنجاح باسم " if is_ar else "Confirmed trial request for "}" + el("trialName").value.trim() + " ✓";
    persist();
  }});
  if (el("catalogFilter") && el("catalogGrid")) {{
    const models = ["{html_lib.escape(brand)} Air · $899", "{html_lib.escape(brand)} Pro · $1,199", "{html_lib.escape(brand)} Ultra · $1,699", "{html_lib.escape(brand)} Studio · $2,199"];
    const paint = (q) => {{
      const f = models.filter(m => m.toLowerCase().includes((q||"").toLowerCase()));
      el("catalogGrid").innerHTML = f.map(m => "<span class='tier'>"+m+"</span>").join("") || "<span style='color:var(--muted)'>No match</span>";
    }};
    paint(""); el("catalogFilter").addEventListener("input", (e) => paint(e.target.value));
  }}
  if (el("ownerNotes")) el("ownerNotes").addEventListener("input", (e) => {{ state.note = e.target.value; if (el("noteStatus")) el("noteStatus").textContent = "Synced ✓"; persist(); }});
  if (el("wishlistBtn")) el("wishlistBtn").addEventListener("click", () => {{ state.wishlist.push(state.tier + " " + state.color); el("wishlistBtn").textContent = "{"في المفضلة ✓" if is_ar else "Wishlisted ✓"}"; persist(); }});
  document.querySelectorAll(".faq-q").forEach(q => q.addEventListener("click", () => q.parentElement.classList.toggle("open")));
  store.get("pomegranate_state").then(s => {{ if (s && typeof s === "object") state = Object.assign(state, s); render(); }}).catch(render);
  try {{ {clean_extra} }} catch(_e) {{}}
}})();
</script>"""
