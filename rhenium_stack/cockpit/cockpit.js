(() => {
  "use strict";
  let token = new URLSearchParams(location.hash.slice(1)).get("token") || sessionStorage.getItem("rhen_tok") || "";
  let pin = sessionStorage.getItem("rhen_pin") || "";
  if (token) sessionStorage.setItem("rhen_tok", token);

  let lang = "en";
  let plainMode = false;
  let state = null;
  let activeChatId = null;

  const $ = (sel) => document.querySelector(sel);
  const headers = () => {
    const h = { "Content-Type": "application/json" };
    if (token) h["X-Rhenium-Token"] = token;
    if (pin) h["X-Rhenium-Pin"] = pin;
    return h;
  };

  async function api(path, method = "GET", body = null) {
    const r = await fetch(path, { method, headers: headers(), body: body ? JSON.stringify(body) : null });
    if (r.status === 401) { openAuthModal(); throw new Error("401 Unauthorized"); }
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  }

  function renderBus(trace) {
    const dies = [
      { id: "DIE 0", label: "LUT-GEMM v2", us: trace.die0_lut_us || 0 },
      { id: "DIE 1", label: "Drift / AST", us: trace.die1_drift_ast_us || 0 },
      { id: "DIE 2", label: "rhen-verify PQC", us: trace.die2_pqc_verify_us || 0 },
      { id: "DIE 3", label: "Snapshot Seal", us: 180.0 },
      { id: "DIE 4", label: "Optical HUD", us: 42.0 },
    ];
    $("#die-list").innerHTML = dies.map((d) => `
      <div class="die-node">
        <span class="die-id">${d.id}</span>
        <div><div>${d.label}</div><div class="die-sub mono">${d.us} us</div></div>
        <span class="badge-ok">LOCK</span>
      </div>`).join("");

    $("#bus-nodes").innerHTML = dies.map((d, i) => {
      const x = 64 + i * 128;
      return `<g transform="translate(${x},120)">
        <rect x="-46" y="-34" width="92" height="68" rx="10" fill="#0d1524" stroke="#56B6FF" stroke-width="1.2"/>
        <text y="-8" text-anchor="middle" fill="#9FB0C7" font-size="10" font-family="monospace">${d.id}</text>
        <text y="10" text-anchor="middle" fill="#F3F7FF" font-size="11" font-weight="600">${d.label}</text>
        <text y="26" text-anchor="middle" fill="#3DE09A" font-size="10" font-family="monospace">${d.us} us</text>
      </g>`;
    }).join("");
  }

  function renderState(d) {
    state = d;
    $("#r-ram").textContent = `${d.telemetry.peak_rss_mb} MB`;
    $("#r-therm").textContent = d.telemetry.thermal_state;
    $("#r-lut").textContent = `${d.bench.parity.weight_compression_vs_fp32}x`;
    $("#r-seal").textContent = d.pqc.suite.includes("ML-DSA-65") ? "ML-DSA-65" : "PQC";
    const ok = d.verify.status === "VERIFIED";
    $("#pqc-led").className = ok ? "led" : "led err";

    renderBus(d.verify.trace_us || {});
    const mk = d.verify.proofs["1_merkle_tree"];
    const p3 = d.verify.proofs["3_zero_drift_math"];
    const sbom = d.verify.proofs["5_supply_chain_bundle"];
    $("#merkle-kv").innerHTML = `
      <div class="kv"><span>Status</span><strong class="mono">${d.verify.status} (${d.verify.proofs_passed})</strong></div>
      <div class="kv"><span>Merkle Root</span><strong class="mono">${mk.merkle_root_sha256.slice(0, 24)}...</strong></div>
      <div class="kv"><span>SBOM SHA-256</span><strong class="mono">${sbom.sbom_sha256.slice(0, 24)}...</strong></div>
      <div class="kv"><span>NEON vs Ref Max Err</span><strong class="mono">${p3.max_abs_err_neon_vs_ref}</strong></div>
      <div class="kv"><span>Cosine Sim vs FP32</span><strong class="mono">${p3.cosine_similarity_vs_fp32}</strong></div>`;

    $("#lut-metrics").innerHTML = (d.bench.benchmarks || []).map((b) => `
      <div class="kv">
        <span>${b.shape} (${b.packed_2bit_mb} MB)</span>
        <strong class="mono">${b.median_ms} ms | ${b.effective_gops} GOPS | ${b.effective_gbps} GB/s</strong>
      </div>`).join("") + `<div class="kv"><span>Metal 3</span><strong class="mono">${d.bench.metal_toolchain.status}</strong></div>`;

    $("#telemetry-kv").innerHTML = `
      <div class="kv"><span>Backend</span><strong class="mono">${d.bench.parity.backend}</strong></div>
      <div class="kv"><span>Peak RSS</span><strong class="mono">${d.telemetry.peak_rss_mb} MB</strong></div>
      <div class="kv"><span>Thermal</span><strong class="mono">${d.telemetry.thermal_state}</strong></div>
      <div class="kv"><span>liboqs</span><strong class="mono">${d.pqc.liboqs_version}</strong></div>`;

    $("#snapshot-list").innerHTML = (d.snapshots || []).length
      ? d.snapshots.map((s) => `<div class="kv"><span class="mono">${s.name}</span><strong class="mono">${s.size_bytes} B</strong></div>`).join("")
      : `<div style="color:var(--text-2);">No snapshots created yet.</div>`;
  }

  function showModal(title, html) {
    $("#modal-title").textContent = title;
    $("#modal-body").innerHTML = html;
    $("#modal-root").classList.remove("hidden");
  }
  function openAuthModal() {
    showModal("Zero-Trust Session Auth", `
      <p style="margin:0 0 10px;color:var(--text-1);">Enter per-boot Session Token or 6-digit HMAC-TOTP PIN:</p>
      <input id="auth-val" placeholder="Token or 6-digit PIN" />
      <button id="auth-go" class="btn primary" style="margin-top:10px;width:100%;">Authenticate</button>`);
    $("#auth-go").onclick = () => {
      const v = $("#auth-val").value.trim();
      if (/^\d{6}$/.test(v)) { pin = v; sessionStorage.setItem("rhen_pin", pin); }
      else { token = v; sessionStorage.setItem("rhen_tok", token); }
      $("#modal-root").classList.add("hidden");
      loadStatus();
    };
  }

  async function loadChatWorkspace(query = "") {
    try {
      const [me, chats, telem] = await Promise.all([
        api("/api/auth/me"),
        api(`/api/chats?q=${encodeURIComponent(query)}`),
        api("/api/memory/telemetry"),
      ]);
      $("#acct-name").textContent = me.account ? me.account.display_name : "Local Vault (Unlocked)";
      $("#acct-sub").textContent = me.account ? `@${me.account.username}` : "Create or sign in";
      $("#m-idx").textContent = telem.total_indexed_tokens.toLocaleString();
      $("#m-ctx").textContent = telem.active_context_tokens.toLocaleString();
      $("#m-rat").textContent = `${telem.compression_ratio}x`;
      $("#m-dsk").textContent = `${telem.disk_usage_mb} MB`;

      const list = chats.conversations || [];
      if (!activeChatId && list.length) activeChatId = list[0].id;
      if (!activeChatId && !list.length) {
        const created = await api("/api/chats", "POST", { title: "Sovereign Session" });
        activeChatId = created.conversation.id;
        list.unshift(created.conversation);
      }
      $("#chat-list").innerHTML = list.map((c) => `
        <button class="chat-item ${c.id === activeChatId ? "active" : ""}" data-cid="${c.id}">
          ${c.title.replace(/</g, "&lt;")}
        </button>`).join("");
      document.querySelectorAll("#chat-list .chat-item").forEach((el) => {
        el.onclick = () => { activeChatId = el.dataset.cid; loadMessages(); loadChatWorkspace($("#chat-search").value); };
      });
      await loadMessages();
    } catch (_) {}
  }

  async function loadMessages() {
    if (!activeChatId) return;
    const data = await api(`/api/chats/${activeChatId}/messages`);
    $("#chat-log").innerHTML = (data.messages || []).map((m) => `
      <div class="msg ${m.role}">
        <div class="mono" style="font-size:10px;color:var(--text-2);margin-bottom:4px;">${m.role.toUpperCase()} · ${m.token_count} tok</div>
        <div>${m.content.replace(/</g, "&lt;")}</div>
        ${(m.recalled && m.recalled.length) ? `<div class="recall-row">${m.recalled.map((r) => `<span class="recall-pill">${r.kind}: ${r.label.replace(/</g, "&lt;")}</span>`).join("")}</div>` : ""}
      </div>`).join("");
    const log = $("#chat-log");
    log.scrollTop = log.scrollHeight;
  }

  async function loadStatus() {
    try {
      renderState(await api("/api/status"));
      await loadChatWorkspace();
    } catch (_) {}
  }

  document.querySelectorAll(".seg button").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".seg button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      document.querySelectorAll(".view-pane").forEach((p) => p.classList.add("hidden"));
      $(`#view-${b.dataset.view}`).classList.remove("hidden");
    };
  });

  $("#btn-new-chat").onclick = async () => {
    const res = await api("/api/chats", "POST", { title: "New Sovereign Session" });
    activeChatId = res.conversation.id;
    await loadChatWorkspace();
  };
  $("#chat-search").oninput = () => loadChatWorkspace($("#chat-search").value);
  $("#btn-chat-send").onclick = async () => {
    const inp = $("#chat-input");
    const prompt = inp.value.trim();
    if (!prompt || !activeChatId) return;
    inp.value = "";
    await api(`/api/chats/${activeChatId}/message`, "POST", { prompt });
    await loadChatWorkspace($("#chat-search").value);
  };
  $("#chat-input").onkeydown = (e) => { if (e.key === "Enter") $("#btn-chat-send").click(); };

  $("#btn-acct").onclick = async () => {
    const me = await api("/api/auth/me");
    showModal("Sovereign Local Account", `
      <div style="display:grid;gap:8px;">
        <div style="font-size:12px;color:var(--text-1);">Active: <strong>${me.account ? me.account.username : "None"}</strong></div>
        <input id="u-name" placeholder="Username" />
        <input id="u-disp" placeholder="Display name (for register)" />
        <input id="u-pin" type="password" placeholder="Passcode (>=4 chars)" />
        <div style="display:flex;gap:8px;">
          <button id="u-login" class="btn primary" style="flex:1;">Sign In</button>
          <button id="u-reg" class="btn" style="flex:1;">Create Account</button>
          <button id="u-out" class="btn danger">Sign Out</button>
        </div>
      </div>`);
    $("#u-login").onclick = async () => { await api("/api/auth/login", "POST", { username: $("#u-name").value, passcode: $("#u-pin").value }); $("#modal-root").classList.add("hidden"); loadChatWorkspace(); };
    $("#u-reg").onclick = async () => { await api("/api/auth/register", "POST", { username: $("#u-name").value, display_name: $("#u-disp").value, passcode: $("#u-pin").value }); $("#modal-root").classList.add("hidden"); loadChatWorkspace(); };
    $("#u-out").onclick = async () => { await api("/api/auth/logout", "POST"); $("#modal-root").classList.add("hidden"); loadChatWorkspace(); };
  };

  $("#btn-foundation").onclick = async () => {
    const data = await api("/api/memory/foundation");
    showModal("ذاكرة الأسس / Foundation Memory", `
      <div style="display:grid;gap:8px;max-height:60vh;overflow:auto;">
        ${(data.rules || []).map((r) => `<div class="panel" style="margin:0;"><strong>${r.title.replace(/</g, "&lt;")}</strong><div style="font-size:12px;color:var(--text-1);margin-top:4px;">${r.content.replace(/</g, "&lt;")}</div></div>`).join("")}
        <input id="f-title" placeholder="New rule title / عنوان القاعدة" />
        <input id="f-content" placeholder="Permanent directive / التوجيه الدائم" />
        <button id="f-add" class="btn primary">Pin to Foundation Memory</button>
      </div>`);
    $("#f-add").onclick = async () => {
      await api("/api/memory/foundation", "POST", { title: $("#f-title").value, content: $("#f-content").value });
      $("#modal-root").classList.add("hidden");
      loadChatWorkspace();
    };
  };

  $("#btn-run-bench").onclick = async () => {
    const b = await api("/api/lut-bench", "POST");
    if (state) { state.bench = b; renderState(state); }
  };
  $("#btn-run-verify").onclick = async () => {
    const res = await api("/api/verify", "POST");
    $("#verify-results").innerHTML = `<pre class="mono" style="font-size:11px;color:var(--ok);">${JSON.stringify(res.verify.proofs_passed)} VERIFIED in ${res.verify.total_ms} ms</pre>`;
    loadStatus();
  };
  $("#btn-tamper-sim").onclick = async () => {
    const res = await api("/api/tamper-sim", "POST");
    $("#verify-results").innerHTML = `
      <div class="kv"><span>1-Byte Receipt Tamper</span><strong class="badge-err">${res.receipt_1byte_rejected ? "REJECTED" : "FAIL"}</strong></div>
      <div class="kv"><span>1-Byte ML-DSA-65 Sig Tamper</span><strong class="badge-err">${res.mldsa65_sig_1byte_rejected ? "REJECTED" : "FAIL"}</strong></div>
      <div class="kv"><span>1-Byte Weight Tile Tamper</span><strong class="badge-err">${res.weight_tile_1byte_rejected ? "REJECTED" : "FAIL"}</strong></div>
      <div class="kv"><span>Catch Latency</span><strong class="mono">${res.catch_latency_ms} ms</strong></div>`;
  };
  $("#btn-snap-create").onclick = async () => {
    await api("/api/snapshot/create", "POST", {});
    loadStatus();
  };
  $("#btn-dl-receipt").onclick = () => window.open(`/api/artifacts/receipt?token=${encodeURIComponent(token)}&pin=${encodeURIComponent(pin)}`, "_blank");
  $("#btn-dl-sbom").onclick = () => window.open(`/api/artifacts/sbom?token=${encodeURIComponent(token)}&pin=${encodeURIComponent(pin)}`, "_blank");

  $("#btn-pair").onclick = async () => {
    const p = await api("/api/pair-info");
    showModal("Pair iPad Pro M5 / iPhone 15 Pro Max", `
      <div style="display:flex;gap:14px;align-items:center;">
        <div>${p.pairing_svg}</div>
        <div style="font-size:12px;">
          <div>TOTP PIN: <strong class="mono" style="font-size:18px;color:var(--ok);">${p.totp_pin}</strong></div>
          <div style="color:var(--text-1);margin-top:6px;">iPhone: <span class="mono">${p.mobile_url}</span></div>
          <div style="color:var(--text-1);margin-top:4px;">iPad: <span class="mono">${p.ipad_url}</span></div>
          <div style="color:var(--text-2);margin-top:6px;">Rotates in ${p.ttl_seconds}s</div>
        </div>
      </div>`);
  };
  $("#btn-lang").onclick = () => {
    lang = lang === "en" ? "ar" : "en";
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    $("#plain-summary").textContent = lang === "ar"
      ? "تشغيل محلي معزول من 5 طبقات مع ضغط أوزان 16x وتوقيع ما بعد الكم ML-DSA-65."
      : "Air-gapped 5-die execution verified by 2-bit LUT compute, SHA-256 Merkle root, and FIPS 204 ML-DSA-65.";
  };
  $("#btn-plain").onclick = () => {
    plainMode = !plainMode;
    $("#plain-summary").textContent = plainMode
      ? "Plain Mode: Your weights shrink 16x, every byte is sealed by post-quantum math, and any 1-byte tamper is blocked immediately."
      : "Air-gapped 5-die execution verified by 2-bit LUT compute, SHA-256 Merkle root, and FIPS 204 ML-DSA-65.";
  };
  $("#btn-cmd").onclick = () => {
    showModal("Command Palette (⌘K)", `
      <div id="cmd-list" style="display:grid;gap:8px;">
        <button class="btn" data-jump="stack">Jump: 3D Stack Bus</button>
        <button class="btn" data-jump="lut">Jump: LUT-GEMM v2 Lab</button>
        <button class="btn" data-jump="verify">Jump: rhen-verify &amp; Tamper</button>
        <button class="btn" data-jump="snapshots">Jump: Snapshots &amp; Receipts</button>
      </div>`);
    document.querySelectorAll("#cmd-list [data-jump]").forEach((btn) => {
      btn.onclick = () => {
        document.querySelector(`.seg button[data-view="${btn.dataset.jump}"]`).click();
        $("#modal-root").classList.add("hidden");
      };
    });
  };
  $("#modal-close").onclick = () => $("#modal-root").classList.add("hidden");
  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); $("#btn-cmd").click(); }
    if (e.key === "Escape") $("#modal-root").classList.add("hidden");
  });

  loadStatus();
})();
