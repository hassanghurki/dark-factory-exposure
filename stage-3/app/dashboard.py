"""Self-contained operations dashboard HTML/CSS/JS for Exposure Stage 2."""
from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Exposure — Operations Dashboard</title>
  <link rel="icon" href="data:,">
  <style>
    :root {
      --bg: #f4f6f9;
      --surface: #ffffff;
      --surface-subtle: #f8fafc;
      --border: #d8e0ea;
      --border-strong: #c0ccd9;
      --text: #0f172a;
      --text-muted: #475569;
      --header-bg: #0f172a;
      --header-text: #f8fafc;
      --accent: #1d4ed8;
      --accent-hover: #1e40af;
      --danger-bg: #fef2f2;
      --danger-border: #fecaca;
      --danger-text: #991b1b;
      --warn-bg: #fffbeb;
      --warn-border: #fde68a;
      --warn-text: #92400e;
      --open-bg: #eff6ff;
      --open-border: #bfdbfe;
      --open-text: #1e40af;
      --radius: 8px;
      --shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    *, *::before, *::after {
      box-sizing: border-box;
    }

    [hidden] {
      display: none !important;
    }

    body {
      margin: 0;
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
      color: var(--text);
      background: var(--bg);
      min-height: 100vh;
    }

    .topbar {
      background: var(--header-bg);
      color: var(--header-text);
      padding: 14px 24px;
      border-bottom: 1px solid #1e293b;
    }

    .topbar-inner {
      max-width: 1280px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px 20px;
    }

    .brand {
      display: flex;
      align-items: baseline;
      gap: 10px;
    }

    .brand h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }

    .brand-tag {
      font-size: 12px;
      color: #94a3b8;
      font-weight: 500;
    }

    .auth-form {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      flex: 1 1 360px;
      justify-content: flex-end;
    }

    .auth-form label {
      font-size: 12px;
      color: #cbd5e1;
      font-weight: 500;
    }

    .token-input {
      flex: 1 1 220px;
      max-width: 340px;
      min-width: 160px;
      height: 36px;
      padding: 0 12px;
      border: 1px solid #334155;
      border-radius: 6px;
      background: #1e293b;
      color: #f8fafc;
      font-family: var(--mono);
      font-size: 13px;
    }

    .token-input::placeholder {
      color: #94a3b8;
    }

    .token-input:focus {
      outline: 2px solid #60a5fa;
      outline-offset: 1px;
      border-color: #60a5fa;
    }

    .btn {
      height: 36px;
      padding: 0 14px;
      border-radius: 6px;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid transparent;
      transition: background-color 0.12s ease, border-color 0.12s ease;
      white-space: nowrap;
    }

    .btn:focus-visible {
      outline: 2px solid #60a5fa;
      outline-offset: 2px;
    }

    .btn-primary {
      background: var(--accent);
      color: #ffffff;
    }

    .btn-primary:hover {
      background: var(--accent-hover);
    }

    .btn-secondary {
      background: #1e293b;
      color: #e2e8f0;
      border-color: #475569;
    }

    .btn-secondary:hover {
      background: #334155;
    }

    .container {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 24px 40px;
    }

    .status-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      min-height: 24px;
      margin-bottom: 12px;
      font-size: 13px;
      color: var(--text-muted);
    }

    .alert-error {
      background: var(--danger-bg);
      border: 1px solid var(--danger-border);
      color: var(--danger-text);
      border-radius: var(--radius);
      padding: 12px 16px;
      margin-bottom: 16px;
      font-weight: 500;
    }

    .initial-prompt {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 36px 24px;
      text-align: center;
      color: var(--text-muted);
      box-shadow: var(--shadow);
    }

    .initial-prompt h2 {
      margin: 0 0 6px;
      font-size: 16px;
      color: var(--text);
    }

    .initial-prompt p {
      margin: 0;
      font-size: 14px;
    }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }

    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
      box-shadow: var(--shadow);
    }

    .kpi-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 6px;
    }

    .kpi-value {
      font-size: 26px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
      color: var(--text);
      line-height: 1.2;
    }

    .kpi-card.kpi-danger .kpi-value {
      color: var(--danger-text);
    }

    .kpi-card.kpi-warn .kpi-value {
      color: var(--warn-text);
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }

    .panel-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 16px;
      background: var(--surface-subtle);
      border-bottom: 1px solid var(--border);
    }

    .panel-title-group {
      display: flex;
      align-items: baseline;
      gap: 10px;
    }

    .panel-title {
      margin: 0;
      font-size: 15px;
      font-weight: 600;
    }

    .panel-subtitle {
      font-size: 12px;
      color: var(--text-muted);
    }

    .filter-group {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .filter-group label {
      font-size: 13px;
      font-weight: 500;
      color: var(--text-muted);
    }

    .filter-select {
      height: 34px;
      padding: 0 10px;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      background: var(--surface);
      color: var(--text);
      font-family: var(--sans);
      font-size: 13px;
      cursor: pointer;
    }

    .filter-select:focus {
      outline: 2px solid var(--accent);
      outline-offset: 1px;
    }

    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      min-width: 680px;
    }

    thead th {
      text-align: left;
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      background: var(--surface-subtle);
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }

    tbody td {
      padding: 10px 14px;
      border-bottom: 1px solid #eef2f6;
      vertical-align: middle;
    }

    tbody tr:last-child td {
      border-bottom: none;
    }

    tbody tr:hover {
      background: #f8fafc;
    }

    .mono {
      font-family: var(--mono);
      font-size: 13px;
    }

    .num {
      font-variant-numeric: tabular-nums;
    }

    /* IMPORTANT: never apply text-transform: uppercase so innerText matches spec exactly */
    .state-badge {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid transparent;
      line-height: 1.4;
    }

    .state-exploited {
      background: var(--danger-bg);
      border-color: var(--danger-border);
      color: var(--danger-text);
    }

    .state-overdue {
      background: var(--warn-bg);
      border-color: var(--warn-border);
      color: var(--warn-text);
    }

    .state-open {
      background: var(--open-bg);
      border-color: var(--open-border);
      color: var(--open-text);
    }

    .empty-state {
      padding: 32px 16px;
      text-align: center;
      color: var(--text-muted);
      font-size: 14px;
    }

    .more-notice {
      padding: 10px 16px;
      background: var(--surface-subtle);
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-muted);
    }

    @media (max-width: 960px) {
      .kpi-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }
    }

    @media (max-width: 640px) {
      .topbar {
        padding: 12px 14px;
      }
      .container {
        padding: 14px 14px 32px;
      }
      .auth-form {
        justify-content: stretch;
      }
      .token-input {
        max-width: none;
      }
      .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <h1>Exposure</h1>
        <span class="brand-tag">Operations Dashboard</span>
      </div>
      <form id="auth-form" class="auth-form" autocomplete="off">
        <label for="token-input">Ops Token</label>
        <input
          id="token-input"
          class="token-input"
          type="text"
          data-testid="dashboard-token"
          placeholder="Enter ops bearer token"
          autocomplete="off"
          spellcheck="false"
        >
        <button id="open-btn" class="btn btn-primary" type="submit" data-testid="dashboard-open">Open</button>
        <button id="refresh-btn" class="btn btn-secondary" type="button" data-testid="dashboard-refresh">Refresh</button>
      </form>
    </div>
  </header>

  <div class="container">
    <div class="status-bar" aria-live="polite">
      <span id="status-text"></span>
    </div>

    <div id="error-banner" class="alert-error" data-testid="dashboard-error" role="alert" hidden></div>

    <section id="initial-prompt" class="initial-prompt">
      <h2>Fleet Exposure Overview</h2>
      <p>Enter an operations token above and click Open to inspect current fleet risk and open exposures.</p>
    </section>

    <main id="fleet-panel" hidden>
      <section class="kpi-grid" aria-label="Fleet summary">
        <div class="kpi-card">
          <div class="kpi-label">Day</div>
          <div id="summary-day" class="kpi-value" data-testid="summary-day"></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Open Exposures</div>
          <div id="summary-open-exposures" class="kpi-value" data-testid="summary-open-exposures"></div>
        </div>
        <div class="kpi-card kpi-warn">
          <div class="kpi-label">Overdue</div>
          <div id="summary-overdue" class="kpi-value" data-testid="summary-overdue"></div>
        </div>
        <div class="kpi-card kpi-danger">
          <div class="kpi-label">Exploited Open</div>
          <div id="summary-exploited-open" class="kpi-value" data-testid="summary-exploited-open"></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Total Risk</div>
          <div id="summary-risk" class="kpi-value" data-testid="summary-risk"></div>
        </div>
      </section>

      <section class="panel" aria-label="Open exposures">
        <div class="panel-header">
          <div class="panel-title-group">
            <h2 class="panel-title">Open Exposures</h2>
            <span id="exposures-count" class="panel-subtitle"></span>
          </div>
          <div class="filter-group">
            <label for="ecosystem-select">Ecosystem</label>
            <select id="ecosystem-select" class="filter-select" data-testid="exposures-ecosystem">
              <option value="">All ecosystems</option>
              <option value="plain">plain</option>
              <option value="wren">wren</option>
              <option value="heron">heron</option>
              <option value="crane">crane</option>
            </select>
          </div>
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Deployment</th>
                <th>Advisory</th>
                <th>Package</th>
                <th>Version</th>
                <th>Due Day</th>
                <th>State</th>
              </tr>
            </thead>
            <tbody id="exposures-body" data-testid="exposures"></tbody>
          </table>
        </div>

        <div id="empty-state" class="empty-state" hidden>No open exposures match the current filter.</div>
        <div id="more-notice" class="more-notice" hidden>Showing the first 50 exposures in API order. Additional exposures exist.</div>
      </section>
    </main>
  </div>

  <script>
    (function () {
      "use strict";

      const authForm = document.getElementById("auth-form");
      const tokenInput = document.getElementById("token-input");
      const refreshBtn = document.getElementById("refresh-btn");
      const statusText = document.getElementById("status-text");
      const errorBanner = document.getElementById("error-banner");
      const initialPrompt = document.getElementById("initial-prompt");
      const fleetPanel = document.getElementById("fleet-panel");

      const sumDay = document.getElementById("summary-day");
      const sumOpen = document.getElementById("summary-open-exposures");
      const sumOverdue = document.getElementById("summary-overdue");
      const sumExploited = document.getElementById("summary-exploited-open");
      const sumRisk = document.getElementById("summary-risk");

      const ecoSelect = document.getElementById("ecosystem-select");
      const exposuresBody = document.getElementById("exposures-body");
      const exposuresCount = document.getElementById("exposures-count");
      const emptyState = document.getElementById("empty-state");
      const moreNotice = document.getElementById("more-notice");

      let activeToken = "";
      let reqSeq = 0;
      let activeController = null;

      function clearFleet() {
        fleetPanel.hidden = true;
        sumDay.textContent = "";
        sumOpen.textContent = "";
        sumOverdue.textContent = "";
        sumExploited.textContent = "";
        sumRisk.textContent = "";
        exposuresBody.replaceChildren();
        exposuresCount.textContent = "";
        emptyState.hidden = true;
        moreNotice.hidden = true;
      }

      function showError(message) {
        clearFleet();
        initialPrompt.hidden = true;
        errorBanner.textContent = message;
        errorBanner.hidden = false;
        statusText.textContent = "";
      }

      async function extractErrorMessage(res) {
        try {
          const data = await res.json();
          if (data && data.error && typeof data.error.message === "string") {
            return data.error.message;
          }
        } catch (_err) {
          // ignore JSON parse failure
        }
        if (res.status === 401) {
          return "Authentication failed: invalid or missing operations token.";
        }
        if (res.status === 403) {
          return "Access denied: an operations token is required.";
        }
        return "Request failed with HTTP status " + String(res.status) + ".";
      }

      async function loadFleet(token, ecosystem) {
        const mySeq = ++reqSeq;
        if (activeController) {
          activeController.abort();
        }

        if (!token) {
          showError("Please enter an operations token.");
          return;
        }

        activeController = new AbortController();
        const signal = activeController.signal;
        statusText.textContent = "Loading fleet data...";

        const headers = { Authorization: "Bearer " + token };
        let expUrl = "/exposures?limit=50";
        if (ecosystem) {
          expUrl += "&ecosystem=" + encodeURIComponent(ecosystem);
        }

        try {
          const [sumRes, expRes] = await Promise.all([
            fetch("/summary", { headers, cache: "no-store", signal }),
            fetch(expUrl, { headers, cache: "no-store", signal })
          ]);

          if (mySeq !== reqSeq) {
            return;
          }

          if (!sumRes.ok) {
            showError(await extractErrorMessage(sumRes));
            return;
          }
          if (!expRes.ok) {
            showError(await extractErrorMessage(expRes));
            return;
          }

          const [summary, expData] = await Promise.all([sumRes.json(), expRes.json()]);
          if (mySeq !== reqSeq) {
            return;
          }

          // Populate all summary metrics as plain decimal integers before revealing fleet
          sumDay.textContent = String(summary.day);
          sumOpen.textContent = String(summary.open_exposures);
          sumOverdue.textContent = String(summary.overdue);
          sumExploited.textContent = String(summary.exploited_open);
          sumRisk.textContent = String(summary.risk);

          const items = Array.isArray(expData.exposures) ? expData.exposures.slice(0, 50) : [];
          const frag = document.createDocumentFragment();

          for (let i = 0; i < items.length; i++) {
            const e = items[i];
            const key = String(e.deployment_id) + "/" + String(e.advisory_id);
            const stateLabel = e.exploited ? "exploited" : (e.overdue ? "overdue" : "open");

            const tr = document.createElement("tr");
            tr.setAttribute("data-testid", "exposure-" + key);

            const tdDep = document.createElement("td");
            tdDep.className = "mono";
            tdDep.textContent = String(e.deployment_id);

            const tdAdv = document.createElement("td");
            tdAdv.className = "mono";
            tdAdv.textContent = String(e.advisory_id);

            const tdPkg = document.createElement("td");
            tdPkg.className = "mono";
            tdPkg.setAttribute("data-testid", "exposure-" + key + "-package");
            tdPkg.textContent = String(e.ecosystem) + " " + String(e.package);

            const tdVer = document.createElement("td");
            tdVer.className = "mono";
            tdVer.setAttribute("data-testid", "exposure-" + key + "-version");
            tdVer.textContent = String(e.version);

            const tdDue = document.createElement("td");
            tdDue.className = "num";
            tdDue.setAttribute("data-testid", "exposure-" + key + "-due");
            tdDue.textContent = String(e.fix_by);

            const tdState = document.createElement("td");
            const badge = document.createElement("span");
            badge.className = "state-badge state-" + stateLabel;
            badge.setAttribute("data-testid", "exposure-" + key + "-state");
            badge.textContent = stateLabel;
            tdState.appendChild(badge);

            tr.appendChild(tdDep);
            tr.appendChild(tdAdv);
            tr.appendChild(tdPkg);
            tr.appendChild(tdVer);
            tr.appendChild(tdDue);
            tr.appendChild(tdState);
            frag.appendChild(tr);
          }

          exposuresBody.replaceChildren(frag);
          exposuresCount.textContent = String(items.length) + (items.length === 1 ? " row shown" : " rows shown");
          emptyState.hidden = items.length > 0;
          moreNotice.hidden = !expData.has_more;

          errorBanner.hidden = true;
          errorBanner.textContent = "";
          initialPrompt.hidden = true;
          fleetPanel.hidden = false;
          statusText.textContent = "Updated for day " + String(summary.day) + (ecosystem ? " (" + ecosystem + ")" : " (all ecosystems)");
        } catch (err) {
          if (err && err.name === "AbortError") {
            return;
          }
          if (mySeq !== reqSeq) {
            return;
          }
          showError("Unable to reach the Exposure API. Check service availability and retry.");
        }
      }

      authForm.addEventListener("submit", function (event) {
        event.preventDefault();
        activeToken = tokenInput.value;
        loadFleet(activeToken, ecoSelect.value);
      });

      refreshBtn.addEventListener("click", function () {
        const tok = activeToken || tokenInput.value;
        activeToken = tok;
        loadFleet(tok, ecoSelect.value);
      });

      ecoSelect.addEventListener("change", function () {
        const tok = activeToken || tokenInput.value;
        if (!tok) {
          return;
        }
        activeToken = tok;
        loadFleet(tok, ecoSelect.value);
      });
    })();
  </script>
</body>
</html>
"""
