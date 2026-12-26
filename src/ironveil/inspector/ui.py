"""Self-contained HTML/CSS/vanilla-JS UI for the Live Redaction Inspector."""

from __future__ import annotations

import json
from dataclasses import asdict

from ironveil.inspector.service import INSPECTOR_PRESETS


def render_inspector_html() -> str:
    """Render the thin, zero-dependency Live Redaction Inspector HTML page."""
    presets_json = json.dumps(
        [asdict(preset) for preset in INSPECTOR_PRESETS],
        ensure_ascii=False,
    ).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>IronVeil — Live Redaction Inspector</title>
  <style>
    :root {{
      --bg: #0f172a;
      --surface: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --danger: #f87171;
      --ok: #34d399;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
    }}
    main {{ max-width: 1120px; margin: 0 auto; }}
    header {{ margin-bottom: 20px; }}
    h1 {{ margin: 0 0 6px; font-size: 1.5rem; }}
    .subtitle {{ margin: 0; color: var(--muted); font-size: 0.92rem; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      background: #1e3a5f;
      color: var(--accent);
      margin-left: 8px;
      vertical-align: middle;
    }}
    .presets {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }}
    button.preset {{
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      cursor: pointer;
      font-size: 0.85rem;
    }}
    button.preset:hover {{ border-color: var(--accent); }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }}
    @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
    }}
    .card h2 {{
      margin: 0 0 10px;
      font-size: 0.95rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    textarea, pre.output {{
      width: 100%;
      min-height: 170px;
      padding: 12px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #0b1220;
      color: var(--text);
      font-family: var(--mono);
      font-size: 0.9rem;
      white-space: pre-wrap;
      word-break: break-word;
      margin: 0;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 12px;
    }}
    label.toggle {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 0.9rem;
      color: var(--muted);
      cursor: pointer;
    }}
    button.primary {{
      background: var(--accent);
      color: #082f49;
      font-weight: 600;
      border: none;
      border-radius: 6px;
      padding: 8px 18px;
      cursor: pointer;
    }}
    button.primary:hover {{ background: var(--accent-hover); }}
    button.primary:disabled {{ opacity: 0.6; cursor: wait; }}
    .metrics {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      margin: 16px 0;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .metrics strong {{ color: var(--text); }}
    .error-banner {{
      display: none;
      padding: 10px 14px;
      border-radius: 6px;
      background: rgba(248, 113, 113, 0.14);
      border: 1px solid var(--danger);
      color: #fecaca;
      margin-bottom: 14px;
      font-size: 0.9rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    td code {{ font-family: var(--mono); color: var(--ok); }}
    .empty {{ color: var(--muted); font-style: italic; }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>IronVeil Live Redaction Inspector <span class="badge">Dev / Demo Only</span></h1>
      <p class="subtitle">
        Inspect Masking and Redaction locally with zero Upstream Provider calls,
        zero Ephemeral Vault writes, and zero Audit Record persistence.
      </p>
    </header>

    <div class="presets" id="presets"></div>
    <div class="error-banner" id="error-banner" role="alert"></div>

    <div class="grid">
      <section class="card">
        <h2>Original Input</h2>
        <textarea
          id="input-text"
          placeholder="Paste synthetic Indonesian text to inspect..."
        ></textarea>
        <div class="controls">
          <label class="toggle">
            <input type="checkbox" id="strict-block-secrets" name="strict_block_secrets">
            <span>strict_block_secrets (HTTP 400 on Secret)</span>
          </label>
          <button type="button" class="primary" id="inspect-btn">Inspect</button>
        </div>
      </section>

      <section class="card">
        <h2>Sanitized Output</h2>
        <pre class="output" id="sanitized-output"></pre>
      </section>
    </div>

    <div class="metrics">
      <span>Inspection latency: <strong id="metric-ms">-</strong></span>
      <span>Entity counts: <strong id="metric-entities">-</strong></span>
      <span>Secrets redacted: <strong id="metric-secrets">0</strong></span>
    </div>

    <section class="card">
      <h2>Detected Sensitive Entity Spans</h2>
      <table>
        <thead>
          <tr>
            <th>Entity Type</th>
            <th>Detection Layer</th>
            <th>Offsets</th>
            <th>Score</th>
            <th>Placeholder / Marker</th>
          </tr>
        </thead>
        <tbody id="spans-body">
          <tr><td colspan="5" class="empty">Run an inspection to view detected spans.</td></tr>
        </tbody>
      </table>
    </section>
  </main>

  <script>
    const PRESETS = {presets_json};
    const presetsEl = document.getElementById("presets");
    const inputEl = document.getElementById("input-text");
    const strictEl = document.getElementById("strict-block-secrets");
    const inspectBtn = document.getElementById("inspect-btn");
    const outputEl = document.getElementById("sanitized-output");
    const errorEl = document.getElementById("error-banner");
    const metricMsEl = document.getElementById("metric-ms");
    const metricEntitiesEl = document.getElementById("metric-entities");
    const metricSecretsEl = document.getElementById("metric-secrets");
    const spansBodyEl = document.getElementById("spans-body");

    function showError(message) {{
      errorEl.textContent = message;
      errorEl.style.display = "block";
    }}

    function clearError() {{
      errorEl.textContent = "";
      errorEl.style.display = "none";
    }}

    function renderSpans(spans) {{
      spansBodyEl.innerHTML = "";
      if (!spans.length) {{
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 5;
        cell.className = "empty";
        cell.textContent = "No Sensitive Entities detected.";
        row.appendChild(cell);
        spansBodyEl.appendChild(row);
        return;
      }}
      for (const span of spans) {{
        const row = document.createElement("tr");
        const cells = [
          span.entity_type,
          span.source,
          `${{span.start}}..${{span.end}}`,
          Number(span.score).toFixed(2),
        ];
        for (const text of cells) {{
          const td = document.createElement("td");
          td.textContent = text;
          row.appendChild(td);
        }}
        const placeholderTd = document.createElement("td");
        const code = document.createElement("code");
        code.textContent = span.placeholder;
        placeholderTd.appendChild(code);
        row.appendChild(placeholderTd);
        spansBodyEl.appendChild(row);
      }}
    }}

    function resetResultDisplay() {{
      outputEl.textContent = "";
      metricMsEl.textContent = "-";
      metricEntitiesEl.textContent = "-";
      metricSecretsEl.textContent = "0";
      renderSpans([]);
    }}

    async function runInspection() {{
      clearError();
      inspectBtn.disabled = true;
      try {{
        const response = await fetch("/inspector/inspect", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            text: inputEl.value,
            strict_block_secrets: strictEl.checked,
          }}),
        }});
        const data = await response.json();
        if (!response.ok) {{
          const err = data && data.error ? data.error : {{}};
          const code = err.code || "error";
          const msg = err.message || "Inspection failed.";
          showError(`HTTP ${{response.status}} (${{code}}): ${{msg}}`);
          resetResultDisplay();
          return;
        }}
        outputEl.textContent = data.sanitized_text || "";
        metricMsEl.textContent = `${{data.inspection_ms}} ms`;
        const entries = Object.entries(data.entity_counts || {{}});
        metricEntitiesEl.textContent = entries.length
          ? entries.map(([k, v]) => `${{k}}: ${{v}}`).join(", ")
          : "none";
        metricSecretsEl.textContent = String(data.secrets_redacted || 0);
        renderSpans(data.spans || []);
      }} catch (err) {{
        showError(`Network error: ${{err}}`);
        resetResultDisplay();
      }} finally {{
        inspectBtn.disabled = false;
      }}
    }}

    for (const preset of PRESETS) {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset";
      btn.textContent = preset.label;
      btn.title = preset.description;
      btn.addEventListener("click", () => {{
        inputEl.value = preset.text;
        strictEl.checked = Boolean(preset.strict_block_secrets);
        runInspection();
      }});
      presetsEl.appendChild(btn);
    }}

    if (PRESETS.length) {{
      inputEl.value = PRESETS[0].text;
    }}
    inspectBtn.addEventListener("click", runInspection);
  </script>
</body>
</html>
"""
