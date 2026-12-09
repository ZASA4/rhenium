(() => {
  "use strict";
  const statusEl = document.getElementById("m-status");
  let pin = sessionStorage.getItem("rhen_pin") || "";
  if (pin) document.getElementById("pin-in").value = pin;

  async function api(path, method = "GET", body = null) {
    const headers = { "X-Rhenium-Pin": pin };
    if (body) headers["Content-Type"] = "application/json";
    const r = await fetch(path, { method, headers, body: body ? JSON.stringify(body) : null });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }

  async function refresh() {
    try {
      const d = await api("/api/status");
      const p = d.verify.proofs["1_merkle_tree"].merkle_root_sha256.slice(0, 16);
      statusEl.textContent = `VERIFIED ${d.verify.proofs_passed} | MERKLE ${p}... | RAM ${d.telemetry.peak_rss_mb} MB | ${d.telemetry.thermal_state}`;
    } catch (e) {
      statusEl.textContent = "Auth required or invalid PIN (" + e.message + ")";
    }
  }

  document.getElementById("btn-auth").onclick = () => {
    pin = document.getElementById("pin-in").value.trim();
    sessionStorage.setItem("rhen_pin", pin);
    refresh();
  };

  let holdTimer = null;
  const holdBtn = document.getElementById("btn-hold");
  const runVerifyLock = async () => {
    statusEl.textContent = "Running 5-proof rhen-verify + atomic snapshot...";
    try {
      const v = await api("/api/verify", "POST");
      const s = await api("/api/snapshot/create", "POST", {});
      statusEl.textContent = `LOCKED ${s.snapshot_id} | ${v.verify.proofs_passed} VERIFIED`;
    } catch (e) {
      statusEl.textContent = "Failed: " + e.message;
    }
  };
  holdBtn.onpointerdown = () => { holdTimer = setTimeout(runVerifyLock, 900); };
  holdBtn.onpointerup = () => { clearTimeout(holdTimer); };
  holdBtn.onpointerleave = () => { clearTimeout(holdTimer); };
})();
