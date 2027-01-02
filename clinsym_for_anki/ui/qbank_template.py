"""
ClinSym interactive HTML/CSS/JS SPA template for `AnkiWebView`.
- Self-contained (zero CDN dependencies), harmonized with Anki Light & Dark palette
- Full `ui_language` localization + live `question_language` parameter + 4-level `ui_scale` (`rem`-based typography)
- On-demand one-at-a-time question generation with live editable Quiz Parameters (including independent `exclude_suspended`)
- Incremental DOM patching for option selection, strike-out, and Tutor AI chat + character-offset `(start, end)` highlights
- Clean full-width clinical vignette, vitals monitor, inline pertinent labs, quantitative EGA SVG,
  multi-projection Open-Access medical image gallery + lightbox, direct solution reveal (`V`),
  Gemini Web Search verified sources, Local RAG citations, and interactive AI Tutor chat.
"""

from __future__ import annotations

import json
from typing import Any

from ..core.visuals import PEDIATRIC_VITAL_THRESHOLDS, VITAL_THRESHOLDS


def encode_safe_js_json(obj: Any) -> str:
    """Serialize `obj` safely for `<script>` blocks and `web.eval(...)` (escapes HTML & JS line separators)."""
    raw = json.dumps(obj, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


QBANK_HEAD_CSS = """
<style>
:root {
  color-scheme: light;
  --bg: #f7f7f6;
  --surface: #ffffff;
  --surface-alt: #f7f7f6;
  --surface-hover: #ededec;
  --border: #e3e4e7;
  --border-soft: #ededec;
  --text: #202124;
  --text-muted: #63666c;
  --accent: #1B6F7B;
  --accent-ui: #33AEBF;
  --accent-2: #008E72;
  --accent-bg: rgba(51, 174, 191, 0.13);
  --cta-start: #00C49A;
  --cta-end: #008E72;
  --cta-hover-start: #00D4A7;
  --cta-hover-end: #009B7D;
  --on-cta: #0B1120;
  --on-solid: #ffffff;
  --ok: #1b7a38;
  --ok-bg: rgba(163, 232, 184, 0.34);
  --ok-border: rgba(27, 122, 56, 0.40);
  --warn: #8a5300;
  --warn-bg: rgba(255, 224, 179, 0.46);
  --warn-border: rgba(160, 100, 10, 0.42);
  --crit: #a61e1e;
  --crit-bg: rgba(232, 163, 163, 0.30);
  --crit-border: rgba(166, 30, 30, 0.42);
  --low: #13375b;
  --low-bg: rgba(163, 197, 232, 0.34);
  --low-border: rgba(47, 87, 175, 0.38);
  --violet: #a72c9c;
  --violet-bg: rgba(167, 44, 156, 0.11);
  --clue-bg: rgba(255, 184, 0, 0.28);
  --clue-border: #b45309;
  --user-hl-bg: rgba(51, 174, 191, 0.24);
  --user-hl-border: #1B6F7B;
  --code-bg: #eff1f4;
  --code-border: #d8dce2;
  --shadow: 0 2px 10px rgba(0, 0, 0, 0.06);
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}

html.dark, body.dark {
  color-scheme: dark;
  --bg: #171717;
  --surface: #202020;
  --surface-alt: #1d1d1d;
  --surface-hover: #2c2c2c;
  --border: #45464b;
  --border-soft: #35363a;
  --text: #f1f2f4;
  --text-muted: #b0b3ba;
  --accent: #4ec0d0;
  --accent-ui: #33AEBF;
  --accent-2: #00C49A;
  --accent-bg: rgba(51, 174, 191, 0.18);
  --cta-start: #00C49A;
  --cta-end: #008E72;
  --cta-hover-start: #00D4A7;
  --cta-hover-end: #009B7D;
  --on-cta: #0B1120;
  --on-solid: #171717;
  --ok: #68d98a;
  --ok-bg: rgba(104, 217, 138, 0.16);
  --ok-border: rgba(104, 217, 138, 0.44);
  --warn: #ffd699;
  --warn-bg: rgba(255, 214, 153, 0.15);
  --warn-border: rgba(255, 214, 153, 0.44);
  --crit: #ff8080;
  --crit-bg: rgba(217, 104, 104, 0.18);
  --crit-border: rgba(217, 104, 104, 0.48);
  --low: #82b4e8;
  --low-bg: rgba(104, 160, 217, 0.18);
  --low-border: rgba(104, 160, 217, 0.44);
  --violet: #e484db;
  --violet-bg: rgba(208, 78, 196, 0.18);
  --clue-bg: rgba(255, 184, 0, 0.22);
  --clue-border: #FFB800;
  --user-hl-bg: rgba(51, 174, 191, 0.26);
  --user-hl-border: #33AEBF;
  --code-bg: #2a2d33;
  --code-border: #3d4149;
  --shadow: 0 4px 16px rgba(0, 0, 0, 0.34);
}

* { box-sizing: border-box; }
html { font-size: 16px; }
html.scale-compact { font-size: 14.4px; }
html.scale-normal { font-size: 16px; }
html.scale-large { font-size: 18.4px; }
html.scale-xlarge { font-size: 20.8px; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  line-height: 1.56;
  -webkit-font-smoothing: antialiased;
}
body {
  font-size: 0.875rem;
}
input[type="checkbox"] {
  accent-color: var(--accent-ui);
}

/* Top Bar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 10px 18px;
  box-shadow: var(--shadow);
}
.topbar-inner {
  max-width: 1180px;
  margin: 0 auto;
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.topbar-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.brand-group {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
  flex: 1 1 220px;
}
.brand-text-wrap {
  min-width: 0;
  flex: 1;
}
.brand-icon {
  width: 32px;
  height: 32px;
  border-radius: 9px;
  background: linear-gradient(135deg, #33AEBF, #008E72);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.brand-title {
  font-weight: 800;
  font-size: 1.06rem;
  letter-spacing: -0.02em;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.toolbar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  flex-shrink: 0;
}
.pill-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.42rem;
  height: 2.15rem;
  min-height: 2.15rem;
  padding: 0 0.85rem;
  background: var(--surface-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  font-family: var(--font-sans);
  font-size: 0.81rem;
  font-weight: 600;
  line-height: 1;
  white-space: nowrap;
  cursor: pointer;
  transition: background 0.14s ease, border-color 0.14s ease, opacity 0.14s ease;
}
.pill-btn.lg {
  height: 2.5rem;
  min-height: 2.5rem;
  padding: 0 1.35rem;
  font-size: 0.88rem;
}
.pill-btn svg, .card-title svg, .params-title svg, .q-pill svg, .source-title-link svg, .result-banner svg, .support-btn svg, .legal-link svg {
  width: 0.96rem;
  height: 0.96rem;
  flex-shrink: 0;
  display: block;
}
.pill-btn:hover:not(:disabled) {
  border-color: var(--accent-ui);
  background: var(--surface-hover);
}
.pill-btn:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}
.pill-btn.tutor-chip {
  height: auto;
  min-height: 2.15rem;
  padding: 0.42rem 0.85rem;
  white-space: normal;
  text-align: left;
  line-height: 1.3;
}
.pill-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.pill-btn.active {
  background: var(--accent-bg);
  border-color: var(--accent-ui);
  color: var(--accent);
}
.pill-btn.primary {
  background: linear-gradient(135deg, var(--cta-start), var(--cta-end));
  color: var(--on-cta);
  border: 1px solid transparent;
  font-weight: 700;
}
.pill-btn.primary:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--cta-hover-start), var(--cta-hover-end));
}
.pill-btn.warn-btn {
  background: var(--warn-bg);
  border-color: var(--warn-border);
  color: var(--warn);
}

/* Question Rail */
.q-rail {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  padding: 3px 2px 4px 2px;
  scrollbar-width: thin;
}
.q-pill {
  min-width: 2.35rem;
  height: 1.92rem;
  padding: 0 0.62rem;
  border-radius: 7px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  font-family: var(--font-mono);
  font-size: 0.77rem;
  font-weight: 700;
  line-height: 1;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.3rem;
  flex-shrink: 0;
}
.q-pill:hover:not(:disabled) { border-color: var(--accent-ui); }
.q-pill:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.q-pill:disabled { opacity: 0.45; cursor: not-allowed; }
.q-pill.correct { background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok); }
.q-pill.wrong { background: var(--crit-bg); border-color: var(--crit-border); color: var(--crit); }
.q-pill.revealed { background: var(--accent-bg); border-color: var(--accent-ui); color: var(--accent); }
.q-pill.generating { opacity: 0.82; border-style: dashed; }
.q-pill.current { outline: 2px solid var(--accent); outline-offset: 1px; border-color: var(--accent); }
.q-pill.current:not(.correct):not(.wrong):not(.revealed) { background: var(--accent-bg); color: var(--accent); }
.q-pill.add-next { border-style: dashed; border-color: var(--accent-ui); color: var(--accent); font-family: var(--font-sans); padding: 0 0.72rem; }

.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.status-dot.ok { background: var(--ok); }
.status-dot.warn { background: var(--warn); }
.status-dot.neutral { background: var(--text-muted); }

/* Clinical Presentation Split Layout with Full-Body Realistic Patient Illustration */
.clinical-grid {
  display: grid;
  grid-template-columns: clamp(268px, 28.5%, 326px) minmax(0, 1fr);
  gap: 14px;
  align-items: start;
}
.patient-svg-card {
  padding: 5px;
}
.patient-svg-frame {
  position: relative;
  cursor: zoom-in;
  border-radius: 9px;
  overflow: hidden;
  aspect-ratio: 280 / 436;
  outline: none;
}
.patient-svg-frame:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; box-shadow: 0 0 0 2px var(--accent); }
.patient-svg-frame img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
  user-select: none;
  -webkit-user-drag: none;
  transition: transform 0.16s ease;
}
.patient-svg-frame:hover img, .patient-svg-frame:focus-visible img { transform: scale(1.015); }
.patient-svg-zoom {
  position: absolute;
  right: 8px;
  bottom: 8px;
  width: 28px;
  height: 28px;
  border-radius: 7px;
  background: rgba(20, 24, 28, 0.72);
  color: #f1f2f4;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  opacity: 0;
  transition: opacity 0.16s ease;
  pointer-events: none;
}
.patient-svg-frame:hover .patient-svg-zoom, .patient-svg-frame:focus-visible .patient-svg-zoom { opacity: 0.92; }
@media (max-width: 860px) {
  .clinical-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  .patient-svg-card {
    max-width: 320px;
    width: 100%;
    margin-left: auto;
    margin-right: auto;
  }
}

.source-title-link {
  color: var(--text);
  font-weight: 700;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  overflow-wrap: anywhere;
}
.source-title-link:hover {
  color: var(--accent);
  text-decoration: underline;
}
.source-domain {
  font-size: 0.73rem;
  font-family: var(--font-mono);
  color: var(--accent);
  opacity: 0.92;
}
.source-title-row {
  margin-top: 3px;
  line-height: 1.4;
}
.badge-accent-solid {
  background: var(--accent-bg);
  color: var(--accent);
  border: 1px solid var(--accent-ui);
}

/* Live Parameters Panel */
.params-drawer {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 16px;
  margin-bottom: 14px;
  box-shadow: var(--shadow);
}
.params-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}
.params-title {
  font-weight: 800;
  font-size: 0.90rem;
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}
.params-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr));
  gap: 10px 12px;
}
.field-group {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.field-lbl {
  font-size: 0.71rem;
  font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.cs-select {
  width: 100%;
  padding: 0.44rem 0.6rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 0.82rem;
  font-weight: 500;
}
.cs-select option { background: var(--surface); color: var(--text); }
.cs-select:focus { outline: 2px solid var(--accent); outline-offset: 1px; border-color: var(--accent); }
.params-warn {
  margin-top: 10px;
  padding: 8px 12px;
  border-radius: 9px;
  background: var(--warn-bg);
  border: 1px solid var(--warn-border);
  color: var(--warn);
  font-size: 0.82rem;
  font-weight: 700;
}
.params-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border-soft);
  flex-wrap: wrap;
}
.toggles-row {
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  font-size: 0.82rem;
  font-weight: 600;
}
.toggles-row label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
}
.ai-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 2.15rem;
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  font-size: 0.77rem;
  font-weight: 600;
  padding: 0 0.72rem;
  border-radius: 8px;
  white-space: nowrap;
}
.ai-chip.ok { background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); }
.ai-chip.warn { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-border); }
.ai-chip.neutral { background: var(--surface-alt); color: var(--text-muted); border: 1px solid var(--border); }

/* Main Container */
.main-wrap {
  max-width: 1180px;
  margin: 0 auto;
  padding: 16px 20px 64px 20px;
}

/* Patient Banner (dark charcoal + teal accent) */
.patient-banner {
  background: linear-gradient(135deg, #202124 0%, #1c3135 100%);
  border: 1px solid #35363a;
  border-left: 4px solid #33AEBF;
  border-radius: 14px;
  padding: 14px 18px;
  color: #f1f2f4;
  margin-bottom: 12px;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
  flex-wrap: wrap;
}
body.dark .patient-banner {
  background: linear-gradient(135deg, #202020 0%, #1a2d30 100%);
  border-color: #45464b;
  border-left-color: #33AEBF;
}
.pb-dept {
  font-size: 0.70rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #8ee0eb;
}
.pb-name {
  font-size: 1.14rem;
  font-weight: 800;
  margin-top: 2px;
  color: #ffffff;
}
.pb-meta {
  font-size: 0.83rem;
  color: #e4e6ea;
  margin-top: 4px;
}
.pb-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  justify-content: flex-end;
  align-items: center;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 0.2rem 0.56rem;
  border-radius: 6px;
  font-size: 0.73rem;
  font-weight: 700;
  white-space: nowrap;
}
.badge-teal { background: rgba(51, 174, 191, 0.22); color: #b5eef5; border: 1px solid rgba(142, 224, 235, 0.45); }
.badge-green { background: rgba(104, 217, 138, 0.22); color: #b9f5cb; border: 1px solid rgba(104, 217, 138, 0.45); }
.badge-orange { background: rgba(255, 214, 153, 0.22); color: #ffe6bd; border: 1px solid rgba(255, 214, 153, 0.45); }
.badge-red { background: rgba(217, 104, 104, 0.26); color: #ffd0d0; border: 1px solid rgba(255, 160, 160, 0.45); }
.badge-light { background: var(--surface-alt); color: var(--text-muted); border: 1px solid var(--border); }
.badge-ok-solid { background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); }
.badge-warn-solid { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-border); }
.badge-crit-solid { background: var(--crit-bg); color: var(--crit); border: 1px solid var(--crit-border); }
.badge-low-solid { background: var(--low-bg); color: var(--low); border: 1px solid var(--low-border); }
.badge-violet-solid { background: var(--violet-bg); color: var(--violet); border: 1px solid rgba(167, 44, 156, 0.40); }

/* Vitals Grid */
.vitals-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(9.8rem, 1fr));
  gap: 8px;
  margin-bottom: 14px;
}
.vital-tile {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 3px solid var(--ok);
  border-radius: 10px;
  padding: 9px 10px;
  box-shadow: var(--shadow);
  min-width: 0;
}
.vital-tile.warn { border-top-color: var(--warn); }
.vital-tile.crit { border-top-color: var(--crit); }
.vt-head { display: flex; justify-content: space-between; align-items: center; gap: 4px; }
.vt-lbl { font-size: 0.73rem; font-weight: 700; color: var(--text-muted); }
.vt-tag { font-size: 0.64rem; font-weight: 800; padding: 1px 5px; border-radius: 4px; background: var(--ok-bg); color: var(--ok); white-space: nowrap; }
.vital-tile.warn .vt-tag { background: var(--warn-bg); color: var(--warn); }
.vital-tile.crit .vt-tag { background: var(--crit-bg); color: var(--crit); }
.vt-val { font-family: var(--font-mono); font-size: 1.08rem; font-weight: 800; color: var(--ok); margin: 3px 0 2px 0; font-variant-numeric: tabular-nums; }
.vital-tile.warn .vt-val { color: var(--warn); }
.vital-tile.crit .vt-val { color: var(--crit); }
.vt-unit { font-size: 0.70rem; font-weight: 600; color: var(--text-muted); }
.vt-sub {
  font-size: 0.70rem;
  color: var(--text-muted);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  line-height: 1.32;
}

/* Cards */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 15px 18px;
  margin-bottom: 12px;
  box-shadow: var(--shadow);
}
.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding-bottom: 8px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border-soft);
  flex-wrap: wrap;
}
.card-title {
  font-size: 0.93rem;
  font-weight: 800;
  color: var(--text);
  display: flex;
  align-items: center;
  gap: 7px;
}
.eo-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 10px;
}
.eo-chip {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px;
  max-width: 100%;
  font-size: 0.77rem;
  line-height: 1.42;
  padding: 0.28rem 0.66rem;
  border-radius: 7px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  color: var(--text);
  white-space: normal;
  overflow-wrap: break-word;
}
.eo-chip strong { color: var(--text-muted); font-weight: 700; white-space: nowrap; }

/* Vignette text */
.vignette-text {
  font-size: 0.93rem;
  line-height: 1.68;
  color: var(--text);
  white-space: pre-wrap;
  max-width: 82ch;
  overflow-wrap: break-word;
}
.hl-notice {
  font-size: 0.76rem;
  color: var(--accent);
  font-weight: 600;
  margin-bottom: 8px;
}
mark.key-clue {
  background: var(--clue-bg);
  color: inherit;
  border-bottom: 2px solid var(--clue-border);
  padding: 0 2px;
  border-radius: 3px;
  font-weight: 600;
}
mark.user-hl {
  background: var(--user-hl-bg);
  color: inherit;
  border-bottom: 1.5px solid var(--user-hl-border);
  padding: 0 2px;
  border-radius: 3px;
}
mark.key-clue.user-hl {
  background: var(--clue-bg);
  color: inherit;
  border-bottom: 2px solid var(--clue-border);
  box-shadow: inset 0 -4px 0 var(--user-hl-bg), 0 0 0 1px var(--user-hl-border);
  padding: 0 2px;
  border-radius: 3px;
  font-weight: 600;
}
.clue-count-badge {
  font-size: 0.72rem;
  font-weight: 700;
  opacity: 0.82;
}

/* Lab & Imaging Reports */
.report-box {
  border: 1px solid var(--border);
  border-left: 3.5px solid var(--border);
  background: var(--surface-alt);
  border-radius: 11px;
  padding: 12px 14px;
  margin-bottom: 10px;
}
.report-box.report-cat-lab { border-left-color: #1B6F7B; }
.report-box.report-cat-ega { border-left-color: #0284C7; }
.report-box.report-cat-ecg { border-left-color: #B91C1C; }
.report-box.report-cat-imaging { border-left-color: #4F46E5; }
.report-box.report-cat-microscopy { border-left-color: #9333EA; }
.report-box.report-cat-functional { border-left-color: #0F766E; }
.report-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  flex-wrap: wrap;
  border-bottom: 1px solid var(--border-soft);
  padding-bottom: 6px;
  margin-bottom: 9px;
}
.report-uo {
  font-size: 0.68rem;
  font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.report-name { font-size: 0.90rem; font-weight: 800; }
.report-cat-pill {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.67rem;
  font-weight: 800;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-muted);
  white-space: nowrap;
}
.report-cat-pill-lab { border-color: rgba(27, 111, 123, 0.42); color: #1B6F7B; background: rgba(27, 111, 123, 0.09); }
.report-cat-pill-ega { border-color: rgba(2, 132, 199, 0.42); color: #0369A1; background: rgba(2, 132, 199, 0.10); }
.report-cat-pill-ecg { border-color: rgba(185, 28, 28, 0.40); color: #B91C1C; background: rgba(185, 28, 28, 0.09); }
.report-cat-pill-imaging { border-color: rgba(79, 70, 229, 0.40); color: #4338CA; background: rgba(79, 70, 229, 0.09); }
.report-cat-pill-microscopy { border-color: rgba(147, 51, 234, 0.40); color: #7E22CE; background: rgba(147, 51, 234, 0.09); }
.report-cat-pill-functional { border-color: rgba(15, 118, 110, 0.40); color: #0F766E; background: rgba(15, 118, 110, 0.09); }
html.dark .report-cat-pill-lab, body.dark .report-cat-pill-lab { color: #5FD3E2; background: rgba(51, 174, 191, 0.15); }
html.dark .report-cat-pill-ega, body.dark .report-cat-pill-ega { color: #7DD3FC; background: rgba(56, 189, 248, 0.15); }
html.dark .report-cat-pill-ecg, body.dark .report-cat-pill-ecg { color: #FCA5A5; background: rgba(239, 68, 68, 0.16); }
html.dark .report-cat-pill-imaging, body.dark .report-cat-pill-imaging { color: #A5B4FC; background: rgba(99, 102, 241, 0.18); }
html.dark .report-cat-pill-microscopy, body.dark .report-cat-pill-microscopy { color: #D8B4FE; background: rgba(168, 85, 247, 0.16); }
html.dark .report-cat-pill-functional, body.dark .report-cat-pill-functional { color: #5EEAD4; background: rgba(20, 184, 166, 0.16); }
.ega-extra-lbl {
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin: 10px 0 5px 0;
}
.metric-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
  gap: 7px;
  margin: 6px 0 9px 0;
}
.metric-chip {
  background: var(--surface);
  border: 1px solid var(--border-soft);
  border-radius: 8px;
  padding: 7px 9px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.metric-chip.is-crit { background: var(--crit-bg); border-color: var(--crit-border); }
.metric-chip.is-high { background: var(--warn-bg); border-color: var(--warn-border); }
.metric-chip.is-low { background: var(--low-bg); border-color: var(--low-border); }
.metric-chip-lbl {
  font-size: 0.67rem;
  font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
  overflow-wrap: break-word;
}
.metric-chip-val {
  font-family: var(--font-mono);
  font-size: 0.86rem;
  font-weight: 800;
  color: var(--text);
  overflow-wrap: break-word;
}
.metric-chip-val.is-text {
  font-family: var(--font-sans);
  font-size: 0.82rem;
  font-weight: 700;
}
.metric-chip-unit { font-weight: 600; font-size: 0.74rem; color: var(--text-muted); margin-left: 3px; }
.metric-chip-ref { font-size: 0.67rem; color: var(--text-muted); font-family: var(--font-mono); }
.imaging-signs-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin: 7px 0 8px 0;
}
.imaging-signs-lbl {
  font-size: 0.70rem;
  font-weight: 800;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-right: 2px;
}
.imaging-sign-pill {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text);
}
.table-scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.lab-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
  margin-bottom: 8px;
  font-variant-numeric: tabular-nums;
}
.lab-table th {
  text-align: left;
  font-size: 0.70rem;
  text-transform: uppercase;
  color: var(--text-muted);
  background: rgba(140, 145, 155, 0.12);
  padding: 6px 8px;
  border-bottom: 1.5px solid var(--border);
  white-space: nowrap;
}
.lab-table th.num, .lab-table td.lab-val { text-align: right; white-space: nowrap; }
.lab-table td.lab-val.lab-val-text {
  font-family: var(--font-sans);
  font-weight: 600;
  text-align: left;
  white-space: normal;
  overflow-wrap: break-word;
}
.lab-table td { padding: 6px 8px; border-bottom: 1px solid var(--border-soft); vertical-align: top; }
.lab-table tr:last-child td { border-bottom: none; }
.lab-table td.nowrap { white-space: nowrap; }
.lab-table td.lab-ref-wrap { white-space: normal; overflow-wrap: break-word; }
.lab-row-crit { background: var(--crit-bg); }
.lab-row-high { background: var(--warn-bg); }
.lab-row-low { background: var(--low-bg); }
.lab-val { font-family: var(--font-mono); font-weight: 700; }
.report-desc {
  background: var(--surface);
  border: 1px solid var(--border-soft);
  border-radius: 8px;
  padding: 9px 11px;
  font-size: 0.85rem;
  white-space: pre-wrap;
  line-height: 1.55;
  overflow-wrap: break-word;
}
.ega-wrap { margin: 8px 0; }
.ega-wrap img { width: 100%; max-width: 760px; height: auto; display: block; margin: 0 auto; border-radius: 8px; cursor: zoom-in; }
.img-zoom-btn {
  display: inline-block;
  padding: 0;
  margin: 0;
  border: none;
  background: transparent;
  cursor: zoom-in;
  max-width: 100%;
  border-radius: 8px;
  line-height: 0;
}
.ega-wrap .img-zoom-btn { display: block; width: 100%; max-width: 760px; margin: 0 auto; }
.img-zoom-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.media-gallery-note {
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--accent);
  margin: 4px 0 6px 0;
}
.media-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 10px;
  margin: 8px 0;
}
.media-gallery.single { grid-template-columns: minmax(0, 1fr); }
.media-fig { margin: 8px 0; text-align: center; }
.media-gallery .media-fig {
  margin: 0;
  background: var(--surface);
  border: 1px solid var(--border-soft);
  border-radius: 10px;
  padding: 9px;
  display: flex;
  flex-direction: column;
  align-items: center;
}
.media-view-pill {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 5px;
  background: var(--accent-bg);
  color: var(--accent);
  border: 1px solid var(--accent-ui);
  font-size: 0.72rem;
  font-weight: 800;
  margin-bottom: 7px;
}
.media-fig img {
  max-width: 100%;
  max-height: 360px;
  border-radius: 8px;
  border: 1px solid var(--border);
  cursor: zoom-in;
  object-fit: contain;
  background: var(--surface);
}
.media-cap { font-size: 0.74rem; color: var(--text-muted); margin-top: 5px; line-height: 1.4; }

/* Attending Tip */
.tip-box {
  background: var(--accent-bg);
  border: 1px solid var(--accent-ui);
  border-left: 4px solid var(--accent-ui);
  border-radius: 9px;
  padding: 10px 13px;
  margin-bottom: 12px;
  font-size: 0.86rem;
}

/* Multiple-Choice Options A-E */
.question-stem { font-size: 0.99rem; font-weight: 800; margin-bottom: 12px; line-height: 1.48; }
.opt-list { display: flex; flex-direction: column; gap: 8px; }
.opt-row { display: flex; align-items: stretch; gap: 8px; }
.opt-item {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: flex-start;
  gap: 11px;
  padding: 11px 13px;
  border-radius: 11px;
  border: 1.5px solid var(--border);
  background: var(--surface-alt);
  cursor: pointer;
  transition: background 0.14s ease, border-color 0.14s ease;
  user-select: none;
}
.opt-item:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.opt-item.locked { cursor: default; user-select: text; }
.opt-item:hover:not(.locked) { border-color: var(--accent-ui); background: var(--surface-hover); }
.opt-item.selected { border-color: var(--accent-ui); background: var(--accent-bg); box-shadow: 0 0 0 2px var(--accent-bg); }
.opt-item.struck .opt-text { text-decoration: line-through; color: var(--text-muted); }
.opt-item.reveal-correct { border-color: var(--ok-border); background: var(--ok-bg); }
.opt-item.reveal-wrong { border-color: var(--crit-border); background: var(--crit-bg); }
.opt-letter {
  width: 1.85rem;
  height: 1.85rem;
  border-radius: 7px;
  background: var(--surface);
  border: 1.5px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 0.83rem;
  flex-shrink: 0;
}
.opt-item.selected .opt-letter { background: var(--accent-ui); color: #0B1120; border-color: var(--accent-ui); }
.opt-item.reveal-correct .opt-letter { background: var(--ok); color: var(--on-solid); border-color: var(--ok); }
.opt-item.reveal-wrong .opt-letter { background: var(--crit); color: var(--on-solid); border-color: var(--crit); }
.opt-body { flex: 1; min-width: 0; }
.opt-text { font-size: 0.90rem; font-weight: 600; }
.opt-text .badge { margin-left: 6px; vertical-align: middle; }
.opt-expl {
  margin-top: 7px;
  padding-top: 7px;
  border-top: 1px solid var(--border-soft);
  font-size: 0.84rem;
  color: var(--text);
  line-height: 1.56;
  user-select: text;
}
.strike-btn {
  min-width: 1.85rem;
  min-height: 1.85rem;
  align-self: center;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-muted);
  border-radius: 6px;
  font-size: 0.76rem;
  font-weight: 700;
  cursor: pointer;
  flex-shrink: 0;
}
.strike-btn:hover { border-color: var(--crit); color: var(--crit); }
.strike-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.opt-row.struck > .strike-btn,
.opt-item.struck .strike-btn { background: var(--crit-bg); border-color: var(--crit-border); color: var(--crit); }

/* Result Banner */
.result-banner {
  border-radius: 11px;
  padding: 12px 15px;
  margin-bottom: 12px;
  font-size: 0.90rem;
  font-weight: 700;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.result-banner.ok { background: var(--ok-bg); border: 1.5px solid var(--ok-border); color: var(--ok); }
.result-banner.wrong { background: var(--crit-bg); border: 1.5px solid var(--crit-border); color: var(--crit); }
.result-banner.info { background: var(--accent-bg); border: 1.5px solid var(--accent-ui); color: var(--accent); }

/* Pearl & Source Cards */
.pearl-box {
  background: linear-gradient(135deg, rgba(0, 196, 154, 0.12), rgba(51, 174, 191, 0.12));
  border: 1px solid rgba(51, 174, 191, 0.42);
  border-left: 4px solid var(--accent-ui);
  border-radius: 10px;
  padding: 12px 15px;
  margin-top: 8px;
}
.source-item {
  border: 1px solid var(--border);
  background: var(--surface-alt);
  border-radius: 10px;
  padding: 10px 13px;
  margin-top: 8px;
}
.source-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 5px;
}
.source-link { color: var(--accent); font-size: 0.78rem; font-weight: 700; text-decoration: none; cursor: pointer; }
.source-link:hover { text-decoration: underline; }
details summary { cursor: pointer; font-size: 0.78rem; font-weight: 700; color: var(--text-muted); margin-top: 5px; }
.excerpt-pre, .excerpt-md {
  font-size: 0.80rem;
  background: var(--surface);
  border: 1px solid var(--border-soft);
  padding: 9px 12px;
  border-radius: 8px;
  margin-top: 6px;
  max-height: 260px;
  overflow-y: auto;
  line-height: 1.54;
  overflow-wrap: break-word;
}
.excerpt-pre { white-space: pre-wrap; }

/* Rich Markdown & Offline Clinical LaTeX Typography */
.md-body { line-height: 1.56; overflow-wrap: break-word; }
.md-body > :first-child { margin-top: 0; }
.md-body > :last-child { margin-bottom: 0; }
.md-h { margin: 11px 0 5px 0; font-weight: 800; color: var(--text); line-height: 1.32; }
.md-h1 { font-size: 1.02rem; }
.md-h2 { font-size: 0.95rem; }
.md-h3, .md-h4 { font-size: 0.89rem; color: var(--accent); }
.md-p { margin: 0 0 7px 0; }
.md-list { margin: 4px 0 8px 0; padding-left: 1.35rem; list-style-type: disc; }
ol.md-list { list-style-type: decimal; }
.md-list li { margin: 3px 0; }
.md-list .md-list { margin: 3px 0 4px 0; padding-left: 1.25rem; }
ul.md-list ul.md-list { list-style-type: circle; }
ul.md-list ul.md-list ul.md-list { list-style-type: square; }
ol.md-list ol.md-list { list-style-type: lower-alpha; }
.md-hr { border: none; border-top: 1px solid var(--border); margin: 10px 0; }
.md-quote {
  margin: 6px 0;
  padding: 6px 10px;
  border-left: 3px solid var(--accent-ui);
  background: var(--accent-bg);
  border-radius: 0 7px 7px 0;
}
.md-code {
  font-family: var(--font-mono);
  font-size: 0.82em;
  background: var(--code-bg);
  border: 1px solid var(--code-border);
  padding: 1px 5px;
  border-radius: 4px;
}
.md-pre {
  font-family: var(--font-mono);
  font-size: 0.78rem;
  background: var(--code-bg);
  border: 1px solid var(--code-border);
  padding: 8px 10px;
  border-radius: 7px;
  overflow-x: auto;
  margin: 6px 0;
  white-space: pre;
}
.md-table { width: 100%; border-collapse: collapse; font-size: 0.80rem; margin: 6px 0; }
.md-table th, .md-table td { border: 1px solid var(--border); padding: 5px 8px; text-align: left; }
.md-table th { background: var(--surface); font-weight: 700; }

.math {
  font-family: "STIX Two Math", "Cambria Math", Georgia, "Times New Roman", serif;
  font-size: 1.02em;
  white-space: nowrap;
}
.math-block {
  display: block;
  text-align: center;
  margin: 8px 0;
  padding: 6px 10px;
  overflow-x: auto;
  font-family: "STIX Two Math", "Cambria Math", Georgia, "Times New Roman", serif;
  font-size: 1.08em;
}
.math sub, .math sup, .math-block sub, .math-block sup { font-size: 0.74em; line-height: 0; }
.m-rm { font-family: var(--font-sans); font-style: normal; font-size: 0.94em; }
.m-frac {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  vertical-align: middle;
  margin: 0 2px;
  font-size: 0.88em;
  line-height: 1.08;
}
.m-num { padding: 0 3px 1px 3px; border-bottom: 1px solid currentColor; }
.m-den { padding: 1px 3px 0 3px; }
.m-sqrt { display: inline-flex; align-items: baseline; }
.m-rad { border-top: 1px solid currentColor; padding: 0 2px; }

.anki-card-box {
  border: 1px solid var(--border);
  background: var(--surface-alt);
  border-radius: 10px;
  padding: 10px 13px;
  margin-top: 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

/* AI Tutor Chat */
.chat-log { display: flex; flex-direction: column; gap: 8px; margin: 10px 0; }
.chat-msg { padding: 10px 13px; border-radius: 10px; font-size: 0.86rem; line-height: 1.56; overflow-wrap: break-word; }
.chat-msg.user { background: var(--accent-bg); border: 1px solid var(--accent-ui); align-self: flex-end; max-width: 85%; white-space: pre-wrap; }
.chat-msg.ai { background: var(--surface-alt); border: 1px solid var(--border); align-self: flex-start; max-width: 96%; white-space: normal; }
.chat-input-row { display: flex; gap: 8px; margin-top: 8px; }
.chat-input {
  flex: 1;
  padding: 0.5rem 0.72rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 0.86rem;
}
.chat-input:focus { outline: 2px solid var(--accent); outline-offset: 1px; border-color: var(--accent); }

/* Center / Welcome / Loading States */
.center-state {
  text-align: center;
  padding: 40px 24px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  margin-top: 10px;
  box-shadow: var(--shadow);
}
.spinner {
  width: 38px;
  height: 38px;
  border: 3.5px solid var(--border);
  border-top-color: var(--accent-ui);
  border-radius: 50%;
  margin: 0 auto 14px auto;
  animation: spin 0.85s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* Summary Dashboard */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr)); gap: 10px; margin-bottom: 16px; }
.kpi-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px; box-shadow: var(--shadow); }
.kpi-lbl { font-size: 0.78rem; font-weight: 700; color: var(--text-muted); }
.kpi-val { font-size: 1.65rem; font-weight: 800; font-family: var(--font-mono); margin-top: 4px; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 0.76rem; color: var(--text-muted); margin-top: 2px; }
.bar-track { height: 9px; background: var(--border-soft); border-radius: 99px; overflow: hidden; margin-top: 5px; }
.bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent-ui), var(--cta-end)); border-radius: 99px; }

/* Lightbox Modal */
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.78);
  z-index: 90;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 20px;
  overflow-y: auto;
}
.modal-backdrop.open { display: flex; }
.lightbox-card {
  position: relative;
  text-align: center;
  max-width: 94vw;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 2.6rem 16px 14px 16px;
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.55);
}
.lightbox-close {
  position: absolute;
  top: 8px;
  right: 8px;
  width: 2rem;
  height: 2rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  font-size: 1.06rem;
  font-weight: 800;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.lightbox-close:hover { border-color: var(--accent-ui); color: var(--accent); }
.lightbox-close:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.lightbox-img {
  max-width: 88vw;
  max-height: 78vh;
  width: auto;
  height: auto;
  object-fit: contain;
  border-radius: 8px;
  background: var(--surface-alt);
  display: block;
  margin: 0 auto;
}
.lightbox-img.is-svg {
  width: auto;
  height: min(78vh, calc((94vw - 44px) * 436 / 280));
  max-width: calc(94vw - 44px);
  max-height: 78vh;
  background: transparent;
}
.lightbox-img.is-svg-wide {
  width: min(calc(94vw - 44px), 960px, calc(78vh * 760 / 244));
  height: auto;
  max-height: 78vh;
  background: transparent;
}
.lightbox-cap { color: var(--text-muted); font-size: 0.82rem; margin: 10px auto 0 auto; max-width: min(86vw, 820px); line-height: 1.45; }

.footer-nav {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-top: 16px;
  flex-wrap: wrap;
}
.media-src-link {
  color: var(--accent);
  text-decoration: none;
  font-weight: 600;
  margin-left: 4px;
}
.media-src-link:hover { text-decoration: underline; }
.support-card {
  margin-top: 16px;
  padding: 15px 18px;
  border-radius: 12px;
  border: 1px solid #E5C76B;
  background: #FFFBF0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}
body.dark .support-card {
  border-color: rgba(255, 221, 0, 0.28);
  background: rgba(255, 221, 0, 0.06);
}
.support-copy { flex: 1; min-width: 220px; }
.support-title { font-weight: 750; font-size: 0.92rem; color: var(--text); margin-bottom: 3px; display: flex; align-items: center; gap: 7px; }
.support-body { font-size: 0.81rem; color: var(--text-muted); line-height: 1.48; }
.support-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  height: 2.25rem;
  padding: 0 15px;
  border-radius: 9px;
  border: 1px solid #D9A404;
  background: #FFF3C4;
  color: #6B4500;
  font-weight: 750;
  font-size: 0.82rem;
  cursor: pointer;
  white-space: nowrap;
  text-decoration: none;
  transition: background 0.14s ease, border-color 0.14s ease;
}
.support-btn:hover { background: #FFE899; border-color: #B58500; }
body.dark .support-btn {
  background: rgba(255, 221, 0, 0.14);
  border-color: rgba(255, 221, 0, 0.44);
  color: #FFE566;
}
body.dark .support-btn:hover {
  background: rgba(255, 221, 0, 0.22);
  border-color: #FFE566;
}
.legal-footer {
  margin-top: 18px;
  padding-top: 12px;
  border-top: 1px solid var(--border-soft);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 0.74rem;
  color: var(--text-muted);
  line-height: 1.45;
}
.legal-links { display: inline-flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.legal-link {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--text-muted);
  text-decoration: none;
  font-weight: 600;
  cursor: pointer;
}
.legal-link:hover { color: var(--accent); text-decoration: underline; }
.legal-link.coffee { color: #7A5000; }
.legal-link.coffee:hover { color: #573800; }
body.dark .legal-link.coffee { color: #FFE566; }
body.dark .legal-link.coffee:hover { color: #FFF1A8; }
</style>
"""


QBANK_BODY_HTML = """
<div id="app"></div>

<div id="imgLightbox" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="lightboxCap" onclick="ClinSymApp.closeLightbox()">
  <div class="lightbox-card" onclick="event.stopPropagation()">
    <button type="button" class="lightbox-close" aria-label="Chiudi immagine" onclick="ClinSymApp.closeLightbox()">×</button>
    <img id="lightboxImg" class="lightbox-img" src="" alt="" />
    <div id="lightboxCap" class="lightbox-cap"></div>
  </div>
</div>
"""


QBANK_SCRIPT_JS = r"""
<script>
(function() {
  var SAFE_DATA_URI_RE = /^data:image\/(?:png|jpeg|webp|svg\+xml);base64,[A-Za-z0-9+/=]+$/;
  var VALID_LETTER_RE = /^[A-E]$/;

  var ICONS = {
    sliders: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    chart: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    play: '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
    plus: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>',
    book: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    settings: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
    eye: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
    sparkles: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2z"/></svg>',
    highlight: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>',
    x: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
    check: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    tip: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>',
    ext: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
    refresh: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
    alert: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    left: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/></svg>',
    right: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>',
    flag: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>',
    loader: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>',
    send: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>',
    zoom: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>',
    coffee: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8h1a4 4 0 0 1 0 8h-1"/><path d="M2 8h16v9a4 4 0 0 1-4 4H6a4 4 0 0 1-4-4V8z"/><line x1="6" y1="1" x2="6" y2="4"/><line x1="10" y1="1" x2="10" y2="4"/><line x1="14" y1="1" x2="14" y2="4"/></svg>'
  };
  var CLINSYM_GITHUB_URL = "https://github.com/filcristallo/clinsymforanki";
  var CLINSYM_COFFEE_URL = "https://buymeacoffee.com/filippocristallo";
  var VITAL_THRESHOLDS = __VITAL_THRESHOLDS_JSON__;
  var PEDIATRIC_VITAL_THRESHOLDS = __PEDIATRIC_VITAL_THRESHOLDS_JSON__;

  function getVitalThresholdsForAge(ageYears) {
    if (!Number.isFinite(ageYears) || ageYears >= 12 || !Array.isArray(PEDIATRIC_VITAL_THRESHOLDS)) {
      return VITAL_THRESHOLDS;
    }
    for (var i = 0; i < PEDIATRIC_VITAL_THRESHOLDS.length; i++) {
      var band = PEDIATRIC_VITAL_THRESHOLDS[i];
      if (band && ageYears < band.max_age && band.thresholds) {
        var merged = {};
        var k;
        for (k in VITAL_THRESHOLDS) {
          if (Object.prototype.hasOwnProperty.call(VITAL_THRESHOLDS, k)) merged[k] = VITAL_THRESHOLDS[k];
        }
        for (k in band.thresholds) {
          if (Object.prototype.hasOwnProperty.call(band.thresholds, k)) merged[k] = band.thresholds[k];
        }
        return merged;
      }
    }
    return VITAL_THRESHOLDS;
  }

  function cleanChipLabel(val) {
    return String(val || "")
      .replace(/\s*\([^)]*(?:parol[ae]|words?|caratteri|chars?|strictly|solo|only)[^)]*\)/gi, "")
      .replace(/\s+/g, " ")
      .replace(/\.{3,}$|…+$/g, "")
      .trim();
  }

  function ico(name) {
    return ICONS[name] || "";
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /* ---- Zero-dependency XSS-safe Offline Clinical LaTeX Renderer ---- */
  var LATEX_SYMS = {
    alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε",
    zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
    lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ",
    varsigma: "ς", tau: "τ", upsilon: "υ", phi: "φ", varphi: "φ", chi: "χ",
    psi: "ψ", omega: "ω", Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ",
    Xi: "Ξ", Pi: "Π", Sigma: "Σ", Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
    ge: "≥", geq: "≥", le: "≤", leq: "≤", ne: "≠", neq: "≠", approx: "≈",
    sim: "∼", equiv: "≡", propto: "∝", pm: "±", mp: "∓", times: "×", cdot: "·",
    div: "÷", infty: "∞", partial: "∂", nabla: "∇", to: "→", rightarrow: "→",
    leftarrow: "←", leftrightarrow: "↔", Rightarrow: "⇒", Leftarrow: "⇐", iff: "⇔",
    uparrow: "↑", downarrow: "↓", degree: "°", circ: "°", prime: "′",
    micro: "µ", perthousand: "‰", percent: "%", sum: "∑", prod: "∏", int: "∫",
    forall: "∀", exists: "∃", in: "∈", notin: "∉", subset: "⊂", subseteq: "⊆",
    cup: "∪", cap: "∩", ll: "≪", gg: "≫", bullet: "•", ldots: "…", cdots: "⋯"
  };

  function _readTexGroup(src, idx) {
    while (idx < src.length && src[idx] === " ") idx++;
    if (idx >= src.length) return { content: "", next: idx };
    if (src[idx] === "{") {
      var depth = 1, i = idx + 1, start = i;
      while (i < src.length && depth > 0) {
        if (src[i] === "\\" && i + 1 < src.length) { i += 2; continue; }
        if (src[i] === "{") depth++;
        else if (src[i] === "}") depth--;
        if (depth === 0) return { content: src.slice(start, i), next: i + 1 };
        i++;
      }
      return { content: src.slice(start), next: src.length };
    }
    if (src[idx] === "\\") {
      var m = src.slice(idx).match(/^\\[A-Za-z]+|^\\[^A-Za-z]/);
      if (m) return { content: m[0], next: idx + m[0].length };
    }
    return { content: src[idx], next: idx + 1 };
  }

  function _parseLatexInner(tex, depth) {
    if (depth > 8) return { html: esc(tex), plain: tex };
    var outH = "", outP = "", i = 0, n = tex.length;
    while (i < n) {
      var ch = tex[i];
      if (ch === "\\") {
        if (i + 1 >= n) { outH += "\\"; outP += "\\"; break; }
        var nxt = tex[i + 1];
        if (!/[A-Za-z]/.test(nxt)) {
          if (nxt === "," || nxt === ";" || nxt === ":" || nxt === " ") { outH += " "; outP += " "; }
          else if (nxt === "!") { /* negative thin space */ }
          else if (nxt === "%" || nxt === "_" || nxt === "&" || nxt === "#" || nxt === "$" || nxt === "{" || nxt === "}") {
            outH += esc(nxt); outP += nxt;
          } else { outH += esc(nxt); outP += nxt; }
          i += 2;
          continue;
        }
        var cmdM = tex.slice(i + 1).match(/^[A-Za-z]+/);
        var cmd = cmdM ? cmdM[0] : "";
        i += 1 + cmd.length;
        if (cmd === "left" || cmd === "right" || cmd === "displaystyle" || cmd === "textstyle") {
          continue;
        }
        if (cmd === "quad" || cmd === "qquad") {
          outH += "&#8195;"; outP += " ";
          continue;
        }
        if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
          var g1 = _readTexGroup(tex, i);
          var g2 = _readTexGroup(tex, g1.next);
          i = g2.next;
          var r1 = _parseLatexInner(g1.content, depth + 1);
          var r2 = _parseLatexInner(g2.content, depth + 1);
          outH += '<span class="m-frac"><span class="m-num">' + r1.html + '</span><span class="m-den">' + r2.html + '</span></span>';
          // Match DOM textContent strictly (no synthetic '/') so highlight offsets stay zero-drift
          outP += r1.plain + r2.plain;
          continue;
        }
        if (cmd === "sqrt") {
          var optIdx = "";
          while (i < n && tex[i] === " ") i++;
          if (tex[i] === "[") {
            var endBr = tex.indexOf("]", i + 1);
            if (endBr !== -1) { optIdx = tex.slice(i + 1, endBr); i = endBr + 1; }
          }
          var gs = _readTexGroup(tex, i);
          i = gs.next;
          var rs = _parseLatexInner(gs.content, depth + 1);
          var supOpt = optIdx ? ('<sup>' + esc(optIdx) + '</sup>') : '';
          outH += '<span class="m-sqrt">' + supOpt + '√<span class="m-rad">' + rs.html + '</span></span>';
          // Match DOM textContent strictly (no synthetic parens) so highlight offsets stay zero-drift
          outP += (optIdx ? optIdx : "") + "√" + rs.plain;
          continue;
        }
        if (cmd === "ce") {
          var gce = _readTexGroup(tex, i);
          i = gce.next;
          // mhchem normalization: Ca2+ -> Ca^{2+}, Fe3+ -> Fe^{3+}, H2O -> H_{2}O, HCO3- -> HCO_{3}^{-}, SO4^{2-} -> SO_{4}^{2-}
          var ceNorm = String(gce.content || "")
            .replace(/\^(\d*[+-])/g, "^{$1}")
            .replace(/(^|[\s,;(\[])([A-Z][a-z]?)([2-9][+-])(?=$|[\s,;)\]])/g, "$1$2^{$3}")
            .replace(/([A-Za-z)\]])(\d+)/g, "$1_{$2}")
            .replace(/([A-Za-z0-9)\]}])(\d*[+-])(?=$|[\s,;)\]])/g, "$1^{$2}");
          var rce = _parseLatexInner(ceNorm, depth + 1);
          outH += '<span class="m-rm">' + rce.html + '</span>';
          outP += rce.plain;
          continue;
        }
        if (cmd === "text" || cmd === "mathrm" || cmd === "textrm" || cmd === "operatorname" || cmd === "rm") {
          var gt = _readTexGroup(tex, i);
          i = gt.next;
          var rt = _parseLatexInner(gt.content, depth + 1);
          outH += '<span class="m-rm">' + rt.html + '</span>';
          outP += rt.plain;
          continue;
        }
        if (cmd === "mathbf" || cmd === "textbf" || cmd === "boldsymbol" || cmd === "bm") {
          var gb = _readTexGroup(tex, i);
          i = gb.next;
          var rb = _parseLatexInner(gb.content, depth + 1);
          outH += '<strong>' + rb.html + '</strong>';
          outP += rb.plain;
          continue;
        }
        if (cmd === "mathit" || cmd === "textit") {
          var gi = _readTexGroup(tex, i);
          i = gi.next;
          var ri = _parseLatexInner(gi.content, depth + 1);
          outH += '<em>' + ri.html + '</em>';
          outP += ri.plain;
          continue;
        }
        if (LATEX_SYMS[cmd]) {
          outH += esc(LATEX_SYMS[cmd]);
          outP += LATEX_SYMS[cmd];
          continue;
        }
        outH += esc(cmd);
        outP += cmd;
        continue;
      }
      if (ch === "_" || ch === "^") {
        var isSup = (ch === "^");
        var gSub = _readTexGroup(tex, i + 1);
        i = gSub.next;
        var rSub = _parseLatexInner(gSub.content, depth + 1);
        if (isSup && rSub.plain.trim() === "°") {
          outH += "°"; outP += "°";
        } else {
          outH += isSup ? ('<sup>' + rSub.html + '</sup>') : ('<sub>' + rSub.html + '</sub>');
          outP += rSub.plain;
        }
        continue;
      }
      if (ch === "{" || ch === "}") { i++; continue; }
      if (ch === "-" && (i === 0 || /[\s=<>(\[+]/.test(tex[i - 1]))) {
        outH += "−"; outP += "−"; i++; continue;
      }
      outH += esc(ch);
      outP += ch;
      i++;
    }
    return { html: outH, plain: outP };
  }

  function renderLatexExpr(tex, isDisplay) {
    var inner = _parseLatexInner(String(tex || "").trim(), 0);
    var cls = isDisplay ? "math-block" : "math";
    return {
      html: '<span class="' + cls + '">' + inner.html + '</span>',
      plain: inner.plain
    };
  }

  function tokenizeMathSegments(rawText) {
    var src = String(rawText || "");
    var atoms = [];
    var buf = "";
    var i = 0, n = src.length;
    function flushText() {
      if (buf) { atoms.push({ type: "text", text: buf }); buf = ""; }
    }
    while (i < n) {
      // Display $$...$$
      if (src[i] === "$" && src[i + 1] === "$") {
        var endDD = src.indexOf("$$", i + 2);
        if (endDD !== -1 && endDD > i + 2) {
          flushText();
          var rmD = renderLatexExpr(src.slice(i + 2, endDD), true);
          atoms.push({ type: "math", html: rmD.html, plain: rmD.plain, isDisplay: true });
          i = endDD + 2;
          continue;
        }
      }
      // Display \[...\]
      if (src[i] === "\\" && src[i + 1] === "[") {
        var endBr = src.indexOf("\\]", i + 2);
        if (endBr !== -1 && endBr > i + 2) {
          flushText();
          var rmB = renderLatexExpr(src.slice(i + 2, endBr), true);
          atoms.push({ type: "math", html: rmB.html, plain: rmB.plain, isDisplay: true });
          i = endBr + 2;
          continue;
        }
      }
      // Inline \(...\)
      if (src[i] === "\\" && src[i + 1] === "(") {
        var endPar = src.indexOf("\\)", i + 2);
        if (endPar !== -1 && endPar > i + 2) {
          flushText();
          var rmP = renderLatexExpr(src.slice(i + 2, endPar), false);
          atoms.push({ type: "math", html: rmP.html, plain: rmP.plain, isDisplay: false });
          i = endPar + 2;
          continue;
        }
      }
      // Inline $...$ (currency-safe: no space right after opening $, no space before closing $, no digit right after closing $)
      if (src[i] === "$" && src[i + 1] !== "$" && (i === 0 || src[i - 1] !== "\\")) {
        var nextCh = src[i + 1];
        if (nextCh && !/\s/.test(nextCh)) {
          var j = i + 1, foundEnd = -1;
          while (j < n && src[j] !== "\n") {
            if (src[j] === "\\" && j + 1 < n) { j += 2; continue; }
            if (src[j] === "$") {
              if (j > i + 1 && !/\s/.test(src[j - 1]) && !/\d/.test(src[j + 1] || "")) {
                foundEnd = j;
                break;
              }
              break;
            }
            j++;
          }
          if (foundEnd !== -1) {
            var candidate = src.slice(i + 1, foundEnd);
            // Guard against two currency amounts like "$50 to $100" by checking math cue if pure digits/spaces
            if (!/^\d+(?:[.,]\d+)?(?:\s+[a-zA-Z]+){2,}/.test(candidate)) {
              flushText();
              var rmI = renderLatexExpr(candidate, false);
              atoms.push({ type: "math", html: rmI.html, plain: rmI.plain, isDisplay: false });
              i = foundEnd + 1;
              continue;
            }
          }
        }
      }
      buf += src[i];
      i++;
    }
    flushText();
    return atoms;
  }

  /* ---- Full XSS-Safe Inline & Block Markdown + LaTeX Renderer ---- */
  function renderInlineMarkdown(raw, opts) {
    var src = String(raw || "").replace(/\u0000/g, "");
    if (!src) return "";
    var slots = [];
    function stash(htmlStr) {
      var tok = "\u0000M" + slots.length + "\u0000";
      slots.push(htmlStr);
      return tok;
    }

    // 1. Protect inline code `...`
    src = src.replace(/`([^`\n]{1,240})`/g, function(_m, code) {
      return stash('<code class="md-code">' + esc(code) + '</code>');
    });

    // 2. Protect inline & display LaTeX BEFORE markdown underscores/asterisks
    var atoms = tokenizeMathSegments(src);
    var reassembled = "";
    for (var ai = 0; ai < atoms.length; ai++) {
      if (atoms[ai].type === "math") reassembled += stash(atoms[ai].html);
      else reassembled += atoms[ai].text;
    }

    function applyEmphasis(escapedStr) {
      var s = escapedStr;
      s = s.replace(/\*\*\*([^\s*](?:[^*]|\*(?!\*\*))*?[^\s*]|[^\s*])\*\*\*/g, "<strong><em>$1</em></strong>");
      s = s.replace(/\*\*([^\s*](?:[^*]|\*(?!\*\*))*?[^\s]|[^\s*])\*\*(?!\*)/g, "<strong>$1</strong>");
      s = s.replace(/(^|[\s(\["'“«–—:;>]|&(?:quot|#39);)\*([^\s*](?:[^*\n]*[^\s*])?)\*(?=[\s)\]"'”».,;:!?<]|&(?:quot|#39);|$)/g, "$1<em>$2</em>");
      return s;
    }

    // 3. Protect safe Markdown links [label](https://...) — strictly require https://, enforce allowLinks/allowedUrls, and exclude \u0000 in URL!
    var allowLinks = !(opts && opts.allowLinks === false);
    var allowedUrls = (opts && Array.isArray(opts.allowedUrls)) ? opts.allowedUrls : null;
    reassembled = reassembled.replace(/\[([^\]]{2,180})\]\((https?:\/\/[^\s()\"<>'\u0000]+(?:\([^\s()\"<>'\u0000]+\)[^\s()\"<>'\u0000]*)*)\)/g, function(_m, lbl, rawUrl) {
      var url = rawUrl.replace(/[.,;:]+$/, "");
      var trail = rawUrl.slice(url.length);
      var cleanLabel = applyEmphasis(esc(lbl));
      if (!allowLinks || !/^https:\/\//i.test(url)) return stash(cleanLabel) + trail;
      if (allowedUrls !== null && allowedUrls.indexOf(url) === -1) return stash(cleanLabel) + trail;
      var hostM = url.match(/^https:\/\/([^\/:?#]+)/i);
      var linkHost = hostM ? hostM[1].replace(/^www\./i, "") : "";
      var hostSuffix = (linkHost && lbl.toLowerCase().indexOf(linkHost.toLowerCase()) === -1)
        ? (' <span class="source-domain">(' + esc(linkHost) + ')</span>')
        : '';
      return stash(
        '<a class="source-title-link" href="javascript:void(0)" data-url="' + esc(url)
        + '" title="' + esc(url)
        + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + cleanLabel + hostSuffix + ' ' + ico("ext") + '</a>'
      ) + trail;
    });

    // 4. Escape ALL remaining text (guarantees strict XSS immunity!)
    var safe = esc(reassembled);

    // 5. Bold-italic, bold (including nested single *italic*), and italic formatting
    safe = applyEmphasis(safe);

    // 6. Restore stashed tokens iteratively (handles nested code/LaTeX inside link labels cleanly)
    for (var pass = 0; pass < 4 && safe.indexOf("\u0000M") !== -1; pass++) {
      safe = safe.replace(/\u0000M(\d+)\u0000/g, function(_m, idxStr) {
        return slots[Number(idxStr)] || "";
      });
    }
    return safe;
  }

  function renderMarkdown(raw, opts) {
    var src = String(raw || "").replace(/\u0000/g, "").replace(/\r\n?/g, "\n").trim();
    if (!src) return "";
    var blocks = [];
    function stashBlock(htmlStr) {
      var tok = "\n\u0000B" + blocks.length + "\u0000\n";
      blocks.push(htmlStr);
      return tok;
    }

    // Extract fenced code blocks first
    src = src.replace(/```[a-zA-Z0-9_-]*\n([\s\S]*?)```/g, function(_m, code) {
      return stashBlock('<pre class="md-pre"><code>' + esc(code.replace(/\n$/, "")) + '</code></pre>');
    });
    // Extract multi-line display math blocks ($$...$$ and \[...\])
    src = src.replace(/\$\$([\s\S]+?)\$\$/g, function(_m, tex) {
      return stashBlock(renderLatexExpr(tex, true).html);
    });
    src = src.replace(/\\\[([\s\S]+?)\\\]/g, function(_m, tex) {
      return stashBlock(renderLatexExpr(tex, true).html);
    });

    var lines = src.split("\n");
    var htmlOut = [];
    var idx = 0;

    function isSpecialLine(ln) {
      var t = ln.trim();
      if (!t) return true;
      if (/^\u0000B\d+\u0000$/.test(t)) return true;
      if (/^#{1,4}\s+/.test(t)) return true;
      if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(t)) return true;
      if (/^(?:[-*•])\s+/.test(t)) return true;
      if (/^\d+[.)]\s+/.test(t)) return true;
      if (/^>\s?/.test(t)) return true;
      return false;
    }

    while (idx < lines.length) {
      var ln = lines[idx];
      var trm = ln.trim();
      if (!trm) { idx++; continue; }

      var blkM = trm.match(/^\u0000B(\d+)\u0000$/);
      if (blkM) {
        htmlOut.push(blocks[Number(blkM[1])] || "");
        idx++;
        continue;
      }

      var hM = trm.match(/^(#{1,4})\s+(.+)$/);
      if (hM) {
        var lvl = hM[1].length;
        htmlOut.push('<div class="md-h md-h' + lvl + '">' + renderInlineMarkdown(hM[2], opts) + '</div>');
        idx++;
        continue;
      }

      if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trm)) {
        htmlOut.push('<hr class="md-hr" />');
        idx++;
        continue;
      }

      // Pipe table detection
      if (trm.indexOf("|") !== -1 && idx + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[idx + 1])) {
        var parseRow = function(r) {
          return r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(function(c) { return c.trim(); });
        };
        var hdrCells = parseRow(trm);
        idx += 2;
        var bodyRows = [];
        while (idx < lines.length && lines[idx].trim().indexOf("|") !== -1) {
          bodyRows.push(parseRow(lines[idx]));
          idx++;
        }
        var tHtml = '<div class="table-scroll"><table class="md-table"><thead><tr>'
          + hdrCells.map(function(c) { return '<th>' + renderInlineMarkdown(c, opts) + '</th>'; }).join("")
          + '</tr></thead><tbody>'
          + bodyRows.map(function(r) {
              return '<tr>' + r.map(function(c) { return '<td>' + renderInlineMarkdown(c, opts) + '</td>'; }).join("") + '</tr>';
            }).join("")
          + '</tbody></table></div>';
        htmlOut.push(tHtml);
        continue;
      }

      if (/^>\s?/.test(trm)) {
        var qLines = [];
        while (idx < lines.length && /^>\s?/.test(lines[idx].trim())) {
          qLines.push(lines[idx].trim().replace(/^>\s?/, ""));
          idx++;
        }
        htmlOut.push('<blockquote class="md-quote">' + qLines.map(function(ql) { return renderInlineMarkdown(ql, opts); }).join("<br>") + '</blockquote>');
        continue;
      }

      var listMatch0 = ln.match(/^([^\S\n]*)(?:([-*•])|(\d+)[.)])\s+(.*)$/);
      if (listMatch0) {
        var listBuf = [];
        var stack = [];
        function parseListLine(rawLn) {
          var mm = rawLn.match(/^([^\S\n]*)(?:([-*•])|(\d+)[.)])\s+(.*)$/);
          if (!mm) return null;
          return {
            indent: mm[1].replace(/\t/g, "    ").length,
            tag: mm[2] ? "ul" : "ol",
            text: mm[4]
          };
        }
        function closeTopList() {
          var top = stack.pop();
          if (!top) return;
          if (top.hasOpenLi) listBuf.push('</li>');
          listBuf.push('</' + top.tag + '>');
        }
        while (idx < lines.length) {
          var curLn = lines[idx];
          if (!curLn.trim()) {
            // Keep nested list intact across a single blank line if the next line is a deeper sub-item
            if (idx + 1 < lines.length) {
              var peekItem = parseListLine(lines[idx + 1]);
              if (peekItem && stack.length && peekItem.indent > stack[0].indent) {
                idx++;
                continue;
              }
            }
            break;
          }
          var item = parseListLine(curLn);
          if (!item) break;
          if (!stack.length) {
            listBuf.push('<' + item.tag + ' class="md-list">');
            stack.push({ tag: item.tag, indent: item.indent, hasOpenLi: false });
          } else {
            var top = stack[stack.length - 1];
            if (item.indent > top.indent) {
              // Nest child list inside parent's open <li> (valid HTML5 hierarchy)
              if (!top.hasOpenLi) {
                listBuf.push('<li>');
                top.hasOpenLi = true;
              }
              listBuf.push('<' + item.tag + ' class="md-list">');
              stack.push({ tag: item.tag, indent: item.indent, hasOpenLi: false });
            } else {
              while (stack.length > 1 && item.indent < stack[stack.length - 1].indent) {
                closeTopList();
              }
              top = stack[stack.length - 1];
              if (top.tag !== item.tag) {
                closeTopList();
                listBuf.push('<' + item.tag + ' class="md-list">');
                stack.push({ tag: item.tag, indent: item.indent, hasOpenLi: false });
              }
            }
          }
          var curTop = stack[stack.length - 1];
          if (curTop.hasOpenLi) listBuf.push('</li>');
          listBuf.push('<li>' + renderInlineMarkdown(item.text, opts));
          curTop.hasOpenLi = true;
          idx++;
        }
        while (stack.length) closeTopList();
        htmlOut.push(listBuf.join(""));
        continue;
      }

      // Paragraph accumulation (also stops before a pipe table even without a blank line)
      var pLines = [];
      while (idx < lines.length && !isSpecialLine(lines[idx])) {
        if (lines[idx].indexOf("|") !== -1 && idx + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[idx + 1])) {
          break;
        }
        pLines.push(lines[idx].trim());
        idx++;
      }
      if (pLines.length) {
        htmlOut.push('<p class="md-p">' + pLines.map(function(pl) { return renderInlineMarkdown(pl, opts); }).join("<br>") + '</p>');
      } else {
        htmlOut.push('<p class="md-p">' + renderInlineMarkdown(trm, opts) + '</p>');
        idx++;
      }
    }
    return '<div class="md-body">' + htmlOut.join("") + '</div>';
  }

  function collectTurnAllowedUrls(turn) {
    if (!turn || typeof turn !== "object") return [];
    var raw = Array.isArray(turn.verified_urls) ? turn.verified_urls : [];
    var out = [];
    for (var i = 0; i < raw.length; i++) {
      var u = String(raw[i] || "").trim();
      if (/^https:\/\//i.test(u) && out.indexOf(u) === -1) out.push(u);
    }
    return out;
  }

  function formatChatText(raw, allowedUrls) {
    var list = Array.isArray(allowedUrls)
      ? allowedUrls.map(function(u) { return String(u || "").trim(); }).filter(function(u) { return /^https:\/\//i.test(u); })
      : [];
    return list.length
      ? renderMarkdown(raw, { allowedUrls: list })
      : renderMarkdown(raw, { allowLinks: false });
  }

  function safeDataUri(u) {
    var s = String(u || "").trim();
    return SAFE_DATA_URI_RE.test(s) ? s : "";
  }

  function sendCmd(cmd, payload) {
    var msg = payload === undefined ? cmd : (cmd + "::" + JSON.stringify(payload));
    if (typeof pycmd === "function") {
      pycmd(msg);
    }
  }

  function parseFiniteNum(val, fallback) {
    if (val === null || val === undefined || val === "") return fallback;
    var n = Number(val);
    if (Number.isFinite(n)) return n;
    var m = String(val).replace(",", ".").match(/-?\d+(?:\.\d+)?/);
    if (m) {
      var parsed = Number(m[0]);
      if (Number.isFinite(parsed)) return parsed;
    }
    return fallback;
  }

  function parseAgeYears(val, fallback) {
    if (val === null || val === undefined || val === "" || typeof val === "boolean") return fallback;
    if (typeof val === "number") return Number.isFinite(val) ? Math.max(0.01, Math.min(105, val)) : fallback;
    var s = String(val).trim();
    if (!s) return fallback;
    var m = s.match(/\d+(?:[.,]\d+)?/);
    if (!m) return fallback;
    var num = Number(m[0].replace(",", "."));
    if (!Number.isFinite(num)) return fallback;
    var sl = s.toLowerCase();
    if (/\b(?:mes[ei]|months?|mois|monat\w*|mo)\b/.test(sl)) num = num / 12;
    else if (/\b(?:settiman\w*|weeks?|semanas?|semaines?|wochen?)\b/.test(sl)) num = num / 52;
    else if (/\b(?:giorn\w*|days?|d[ií]as?|jours?|tagen?)\b/.test(sl)) num = num / 365;
    return Math.max(0.01, Math.min(105, num));
  }

  function splitInlineStyleAtoms(baseAtoms) {
    var outAtoms = [];
    var rx = /\*\*\*([^*\n]+?)\*\*\*|\*\*([^*\n]+?)\*\*|\*([^\s*\n](?:[^*\n]*?[^\s*\n])?)\*/g;
    for (var i = 0; i < baseAtoms.length; i++) {
      var a = baseAtoms[i];
      if (a.type !== "text") {
        outAtoms.push(a);
        continue;
      }
      var s = a.text;
      rx.lastIndex = 0;
      var last = 0;
      var m;
      while ((m = rx.exec(s)) !== null) {
        if (m.index > last) {
          outAtoms.push({ type: "text", text: s.slice(last, m.index), style: "" });
        }
        if (m[1] !== undefined) {
          outAtoms.push({ type: "text", text: m[1], style: "strong_em" });
        } else if (m[2] !== undefined) {
          outAtoms.push({ type: "text", text: m[2], style: "strong" });
        } else if (m[3] !== undefined) {
          if (m.index > 0 && /[A-Za-z0-9]/.test(s.charAt(m.index - 1))) {
            outAtoms.push({ type: "text", text: m[0], style: "" });
          } else {
            outAtoms.push({ type: "text", text: m[3], style: "em" });
          }
        }
        last = rx.lastIndex;
      }
      if (last < s.length) {
        outAtoms.push({ type: "text", text: s.slice(last), style: "" });
      }
    }
    return outAtoms;
  }

  function wrapStyledChunk(rawChunk, style) {
    var c = esc(rawChunk);
    if (style === "strong_em") return "<strong><em>" + c + "</em></strong>";
    if (style === "strong") return "<strong>" + c + "</strong>";
    if (style === "em") return "<em>" + c + "</em>";
    return c;
  }

  function isClueWordChar(ch) {
    return !!ch && /[A-Za-zÀ-ÖØ-öø-ÿ0-9]/.test(ch);
  }

  function buildNormalizedCharMap(raw) {
    var normChars = [];
    var origStarts = [];
    var origEnds = [];
    var s = String(raw || "");
    var i = 0;
    while (i < s.length) {
      var ch = s[i];
      if (/\s/.test(ch)) {
        var wsStart = i;
        while (i < s.length && /\s/.test(s[i])) i++;
        if (normChars.length > 0 && i < s.length) {
          normChars.push(" ");
          origStarts.push(wsStart);
          origEnds.push(i);
        }
        continue;
      }
      var mapped = ch;
      if (ch === "\u2018" || ch === "\u2019" || ch === "\u02BC") mapped = "'";
      else if (ch === "\u2013" || ch === "\u2014" || ch === "\u2212") mapped = "-";
      else mapped = ch.toLowerCase();
      normChars.push(mapped);
      origStarts.push(i);
      origEnds.push(i + 1);
      i++;
    }
    return { normStr: normChars.join(""), origStarts: origStarts, origEnds: origEnds };
  }

  function normalizeCluePlain(rawTerm) {
    var plain = splitInlineStyleAtoms(tokenizeMathSegments(String(rawTerm || "").trim()))
      .map(function(a) { return a.type === "text" ? a.text : a.plain; }).join("");
    return buildNormalizedCharMap(plain).normStr.trim();
  }

  function findBoundedClueMatches(normText, normTerm, origStarts, origEnds) {
    var matches = [];
    if (!normText || !normTerm) return matches;
    var needLeft = isClueWordChar(normTerm[0]);
    var needRight = isClueWordChar(normTerm[normTerm.length - 1]);
    var fromIdx = 0;
    var guard = 0;
    while (guard < 40) {
      var pos = normText.indexOf(normTerm, fromIdx);
      if (pos === -1) break;
      var endPos = pos + normTerm.length;
      var okLeft = !needLeft || pos === 0 || !isClueWordChar(normText[pos - 1]);
      var okRight = !needRight || endPos >= normText.length || !isClueWordChar(normText[endPos]);
      if (okLeft && okRight) {
        if (origStarts && origEnds) {
          matches.push({ start: origStarts[pos], end: origEnds[endPos - 1] });
        } else {
          matches.push({ start: pos, end: endPos });
        }
        fromIdx = endPos;
      } else {
        fromIdx = pos + 1;
      }
      guard++;
    }
    return matches;
  }

  function prepareVisibleReports(reports) {
    if (!Array.isArray(reports)) return [];
    var prepared = [];
    for (var i = 0; i < reports.length; i++) {
      var rep = reports[i];
      if (!rep || typeof rep !== "object") continue;
      var rows = Array.isArray(rep.valori_tabella)
        ? rep.valori_tabella.filter(function(r) {
            return r && typeof r === "object" && r.parametro && r.valore !== undefined && r.valore !== null && String(r.valore).trim() !== "";
          })
        : [];
      var egaUri = safeDataUri(rep._ega_svg_uri);
      var gallery = extractReportGallery(rep);
      var descTrim = String(rep.referto_descrittivo || "").trim();
      var signs = extractImagingSigns(rep);
      if (!rows.length && !egaUri && !gallery.length && !descTrim && !signs.length) {
        continue;
      }
      prepared.push({ rep: rep, rows: rows, egaUri: egaUri, gallery: gallery, descTrim: descTrim, signs: signs });
    }
    return prepared;
  }

  function countMatchedKeyClues(q) {
    if (!q || typeof q !== "object" || !Array.isArray(q.key_clues) || !q.key_clues.length) return 0;
    var paz = (q.paziente && typeof q.paziente === "object") ? q.paziente : {};
    var vign = (q.vignetta_clinica && typeof q.vignetta_clinica === "object") ? q.vignetta_clinica : {};
    var chunks = [
      paz.motivo_ingresso || "",
      paz.aspetto_generale || "",
      vign.presentazione_e_anamnesi || "",
      vign.esame_obiettivo || ""
    ];
    var prepared = prepareVisibleReports(q.esami_effettuati);
    for (var pi = 0; pi < prepared.length; pi++) {
      var entry = prepared[pi];
      if (entry.descTrim) chunks.push(entry.descTrim);
      if (resolveReportCat(entry.rep) === "imaging" && entry.signs.length) {
        for (var si = 0; si < entry.signs.length; si++) chunks.push(entry.signs[si]);
      }
    }
    var corpusPlain = chunks.map(function(c) {
      return splitInlineStyleAtoms(tokenizeMathSegments(String(c || "").replace(/\r\n?/g, "\n")))
        .map(function(a) { return a.type === "text" ? a.text : a.plain; }).join("");
    }).join("\n");
    var corpusNorm = buildNormalizedCharMap(corpusPlain).normStr;
    var count = 0;
    var seen = {};
    for (var ci = 0; ci < q.key_clues.length; ci++) {
      var nt = normalizeCluePlain(q.key_clues[ci]);
      if (nt.length < 4 || seen[nt]) continue;
      seen[nt] = true;
      if (findBoundedClueMatches(corpusNorm, nt, null, null).length > 0) count++;
    }
    return count;
  }

  /* Atom-based LaTeX-aware highlighter: zero coordinate drift with DOM preRange.toString().length */
  function applyCluesAndHighlights(rawText, clues, showClues, userHighlights, fieldName) {
    var text = String(rawText || "").replace(/\r\n?/g, "\n");
    if (!text) return "";
    var atoms = splitInlineStyleAtoms(tokenizeMathSegments(text));
    var renderedPlain = atoms.map(function(a) { return a.type === "text" ? a.text : a.plain; }).join("");
    var normMap = buildNormalizedCharMap(renderedPlain);
    var spans = [];

    function collectMatches(terms, clsName, minLen) {
      if (!Array.isArray(terms)) return;
      terms.forEach(function(term) {
        var normTerm = normalizeCluePlain(term);
        if (normTerm.length < minLen) return;
        var hits = findBoundedClueMatches(normMap.normStr, normTerm, normMap.origStarts, normMap.origEnds);
        for (var hi = 0; hi < hits.length; hi++) {
          spans.push({ start: hits[hi].start, end: hits[hi].end, cls: clsName });
        }
      });
    }

    if (showClues) collectMatches(clues, "key-clue", 4);
    if (Array.isArray(userHighlights)) {
      userHighlights.forEach(function(item) {
        if (item && typeof item === "object") {
          if (fieldName && String(item.field || "") !== String(fieldName)) return;
          var st = Number(item.start);
          var en = Number(item.end);
          if (Number.isFinite(st) && Number.isFinite(en)) {
            st = Math.max(0, Math.min(renderedPlain.length, Math.floor(st)));
            en = Math.max(0, Math.min(renderedPlain.length, Math.floor(en)));
            if (en > st) spans.push({ start: st, end: en, cls: "user-hl" });
          }
        } else if (typeof item === "string") {
          collectMatches([item], "user-hl", 3);
        }
      });
    }

    if (!spans.length) {
      return atoms.map(function(a) { return a.type === "text" ? wrapStyledChunk(a.text, a.style) : a.html; }).join("");
    }

    function spanStateAt(a, b) {
      var hasClue = false, hasUser = false;
      for (var k = 0; k < spans.length; k++) {
        if (spans[k].start < b && spans[k].end > a) {
          if (spans[k].cls === "key-clue") hasClue = true;
          if (spans[k].cls === "user-hl") hasUser = true;
        }
      }
      if (hasClue && hasUser) return "key-clue user-hl";
      return hasUser ? "user-hl" : (hasClue ? "key-clue" : "");
    }

    var out = "";
    var cursor = 0;
    for (var ai = 0; ai < atoms.length; ai++) {
      var atom = atoms[ai];
      var aLen = atom.type === "text" ? atom.text.length : atom.plain.length;
      var aStart = cursor, aEnd = cursor + aLen;
      cursor = aEnd;
      if (atom.type === "math") {
        var mCls = spanStateAt(aStart, aEnd);
        out += mCls ? ('<mark class="' + mCls + '">' + atom.html + '</mark>') : atom.html;
        continue;
      }
      var cuts = [aStart, aEnd];
      for (var si = 0; si < spans.length; si++) {
        if (spans[si].start > aStart && spans[si].start < aEnd) cuts.push(spans[si].start);
        if (spans[si].end > aStart && spans[si].end < aEnd) cuts.push(spans[si].end);
      }
      cuts.sort(function(x, y) { return x - y; });
      for (var ci = 0; ci < cuts.length - 1; ci++) {
        var s0 = cuts[ci], s1 = cuts[ci + 1];
        if (s0 >= s1) continue;
        var cls = spanStateAt(s0, s1);
        var chunk = wrapStyledChunk(atom.text.slice(s0 - aStart, s1 - aStart), atom.style);
        out += cls ? ('<mark class="' + cls + '">' + chunk + '</mark>') : chunk;
      }
    }
    return out;
  }

  function vitalSeverity(kind, val, extraVal, thresholdsObj) {
    if (!Number.isFinite(val)) return ["warn", T("vit_nd", "N/D")];
    var vt = thresholdsObj || VITAL_THRESHOLDS;
    if (kind === "pas") {
      var tp = vt.pa_sistolica;
      var td = vt.pa_diastolica;
      var hasPad = Number.isFinite(extraVal);
      if (val >= tp.crit_high || val < tp.crit_low || (hasPad && (extraVal >= td.crit_high || extraVal < td.crit_low))) {
        return ["crit", T("vit_crit", "CRITICO")];
      }
      if (val >= tp.warn_high || val < tp.warn_low || (hasPad && (extraVal >= td.warn_high || extraVal < td.warn_low))) {
        return ["warn", T("vit_alt", "ALTERATO")];
      }
      return ["ok", T("vit_norm", "NORMALE")];
    }
    if (kind === "fc") {
      var tf = vt.fc;
      return (val > tf.crit_high || val < tf.crit_low) ? ["crit", T("vit_crit", "CRITICO")] : ((val > tf.warn_high || val < tf.warn_low) ? ["warn", T("vit_alt", "ALTERATO")] : ["ok", T("vit_norm", "NORMALE")]);
    }
    if (kind === "fr") {
      var trr = vt.fr;
      return (val > trr.crit_high || val < trr.crit_low) ? ["crit", T("vit_crit", "CRITICO")] : ((val > trr.warn_high || val < trr.warn_low) ? ["warn", T("vit_alt", "ALTERATO")] : ["ok", T("vit_norm", "NORMALE")]);
    }
    if (kind === "spo2") {
      var ts = vt.spo2;
      return (val <= ts.crit_low) ? ["crit", T("vit_hypox", "IPOSSIEMIA")] : ((val <= ts.warn_low) ? ["warn", T("vit_low_o2", "RIDOTTA")] : ["ok", T("vit_norm", "NORMALE")]);
    }
    if (kind === "tc") {
      var tt = vt.tc;
      if (val >= tt.crit_high || val < tt.crit_low) {
        return ["crit", val < tt.crit_low ? T("vit_hypo", "IPOTERMIA") : T("vit_feb", "FEBBRILE")];
      }
      if (val >= tt.warn_high || val < tt.warn_low) {
        return ["warn", val < tt.warn_low ? T("vit_hypo", "IPOTERMIA") : T("vit_feb", "FEBBRILE")];
      }
      return ["ok", T("vit_afeb", "APIRETICO")];
    }
    if (kind === "gcs") {
      var tg = vt.gcs;
      return (val <= tg.crit_low) ? ["crit", T("vit_alt", "ALTERATO")] : ((val < tg.warn_low) ? ["warn", T("vit_drowsy", "SOPORE")] : ["ok", T("vit_intact", "INTEGRO")]);
    }
    return ["ok", "OK"];
  }

  function localizeDifficulty(val) {
    var low = String(val || "Intermedio").trim().toLowerCase();
    if (low.indexOf("principiant") !== -1 || low.indexOf("beginner") !== -1) return T("diff_beg_short", "Principiante");
    if (low.indexOf("espert") !== -1 || low.indexOf("expert") !== -1) return T("diff_exp_short", "Esperto");
    return T("diff_int_short", "Intermedio");
  }

  var state = null;
  var viewSummary = false;
  var paramsOpen = null;
  var highlightHint = "";
  var lastRenderedSlotIdx = -1;
  var revealKeyArm = { idx: -1, until: 0 };

  function T(key, fallback) {
    var dict = (state && state.ui_strings) || {};
    return dict[key] !== undefined ? String(dict[key]) : String(fallback || "");
  }

  function isSingular(n) {
    var v = Math.abs(Number(n) || 0);
    var lang = (state && state.ui_language) ? String(state.ui_language) : "en";
    return lang === "fr" ? (v === 0 || v === 1) : (v === 1);
  }

  function fmtDec(val, digits) {
    var n = Number(val);
    var d = typeof digits === "number" ? digits : 1;
    if (!isFinite(n)) n = 0;
    var lang = (state && state.ui_language) ? String(state.ui_language) : "en";
    try {
      if (typeof Intl !== "undefined" && Intl.NumberFormat) {
        return new Intl.NumberFormat(lang, {
          minimumFractionDigits: d,
          maximumFractionDigits: d
        }).format(n);
      }
    } catch (_e) {}
    return n.toFixed(d);
  }

  function isParamsVisible() {
    if (paramsOpen !== null) return paramsOpen;
    return !state || !(Array.isArray(state.slots) && state.slots.length);
  }

  function isChatPendingForSlot(idx) {
    return Boolean(state && Array.isArray(state.chat_pending_slots) && state.chat_pending_slots.indexOf(idx) !== -1);
  }

  function isAiOnline() {
    return Boolean(state && state.ai_status && state.ai_status.online);
  }

  function renderParamsPanel() {
    var p = (state && state.quiz_params) || {};
    var ps = (state && state.pool_stats) || {};
    var ai = (state && state.ai_status) || {};
    var nRag = Number((state && state.active_rag_docs) || 0);
    var isGenerating = Boolean(state && state.is_generating);
    var hasSlots = Boolean(state && Array.isArray(state.slots) && state.slots.length > 0);
    var matching = Number(ps.matching || 0);
    var remaining = Number(ps.remaining || 0);
    var suspCnt = Number(ps.suspended_count || 0);
    var uiLangLabel = String((state && state.ui_language_label) || "Italiano");
    var supLangs = Array.isArray(state && state.supported_languages) ? state.supported_languages : [
      { code: "it", label: "Italiano" },
      { code: "en", label: "English" },
      { code: "es", label: "Español" },
      { code: "fr", label: "Français" },
      { code: "de", label: "Deutsch" }
    ];

    var opt = function(val, lbl, cur) {
      return '<option value="' + esc(val) + '"' + (String(cur) === String(val) ? ' selected' : '') + '>' + esc(lbl) + '</option>';
    };

    var aiChip = ai.checking
      ? '<span class="ai-chip neutral"><span class="status-dot neutral"></span>' + esc(T("ai_checking", "Verifica connessione Gemini...")) + '</span>'
      : (ai.online
          ? '<span class="ai-chip ok"><span class="status-dot ok"></span>' + esc(T("ai_active", "Modello:")) + ' ' + esc(ai.model_display || "Gemini") + '</span>'
          : '<span class="ai-chip warn"><span class="status-dot warn"></span>' + esc(T("ai_unreachable", "Chiave API Gemini mancante")) + '</span>');

    var hybridLbl = nRag
      ? (T("src_hybrid_base", "Flashcard + Ricerca clinica web") + " + " + nRag + " RAG")
      : T("src_hybrid_base", "Flashcard + Ricerca clinica web");

    var zeroWarn = matching === 0
      ? '<div class="params-warn" role="alert">' + esc(T("zero_filter_warn", "Nessuna flashcard corrisponde al filtro attivo.")) + '</div>'
      : '';

    var canGenNext = !isGenerating && matching > 0 && ai.online;
    var genTitle = !ai.online
      ? T("ai_offline_tip", "API Gemini non raggiungibile")
      : (matching === 0 ? T("no_cards_tip", "Nessuna flashcard nel filtro selezionato") : T("gen_next_tip", "Genera il quesito successivo"));

    var qLangOpts = opt("auto", T("qlang_auto", "Come interfaccia") + " (" + uiLangLabel + ")", p.question_language || "auto")
      + supLangs.map(function(l) { return opt(l.code, l.label, p.question_language || "auto"); }).join("");

    var exclSuspLbl = T("chk_exclude_susp", "Escludi carte sospese")
      + (suspCnt > 0 ? (" (" + suspCnt + " " + (isSingular(suspCnt) ? T("suspended_word_one", "sospesa") : T("suspended_word", "sospese")) + ")") : "");

    return '<div class="params-drawer">'
      + '<div class="params-head">'
      + '<div class="params-title">' + ico("sliders") + ' ' + esc(T("params_title", "Parametri della sessione"))
      + ' <span style="font-weight:600;font-size:0.78rem;color:var(--text-muted);">('
      + matching + ' ' + esc(isSingular(matching) ? T("card_in_filter_one", "carta nel filtro") : T("cards_in_filter", "carte nel filtro")) + ' • ' + remaining + ' ' + esc(isSingular(remaining) ? T("remaining_lbl_one", "non ancora vista") : T("remaining_lbl", "non ancora viste")) + ')</span></div>'
      + '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
      + aiChip
      + '<button type="button" class="pill-btn" title="' + esc(T("btn_local_docs_tip")) + '" onclick="ClinSymApp.openSources()">' + ico("book") + ' ' + esc(T("btn_local_docs", "Documenti")) + ' (' + nRag + ')</button>'
      + '<button type="button" class="pill-btn" onclick="ClinSymApp.openSettings()">' + ico("settings") + ' ' + esc(T("btn_settings", "Impostazioni")) + '</button>'
      + '</div></div>'
      + '<div class="params-grid">'
      + '<div class="field-group"><label class="field-lbl" for="csFilter">' + esc(T("lbl_filter", "Filtro Flashcard")) + '</label>'
      + '<select id="csFilter" class="cs-select" onchange="ClinSymApp.updateParam(\'card_filter\', this.value)">'
      + opt("all", T("flt_all", "Tutte le selezionate") + " (" + Number(ps.total || 0) + ")", p.card_filter)
      + opt("lapsed", T("flt_lapsed", "Solo carte con errori di ripasso") + " (" + Number(ps.lapsed || 0) + ")", p.card_filter)
      + opt("new_learning", T("flt_new", "Nuove e in studio") + " (" + Number(ps.new_learning || 0) + ")", p.card_filter)
      + opt("mature", T("flt_mature", "In ripasso / mature") + " (" + Number(ps.mature || 0) + ")", p.card_filter)
      + '</select></div>'
      + '<div class="field-group"><label class="field-lbl" for="csDiff">' + esc(T("lbl_diff", "Complessità")) + '</label>'
      + '<select id="csDiff" class="cs-select" onchange="ClinSymApp.updateParam(\'difficulty\', this.value)">'
      + opt("Principiante", T("diff_beg", "Principiante (quadro classico)"), p.difficulty)
      + opt("Intermedio", T("diff_int", "Intermedio (standard clinico)"), p.difficulty)
      + opt("Esperto", T("diff_exp", "Esperto (atipico / alta selettività)"), p.difficulty)
      + '</select></div>'
      + '<div class="field-group"><label class="field-lbl" for="csType">' + esc(T("lbl_qtype", "Tipologia Quesito")) + '</label>'
      + '<select id="csType" class="cs-select" onchange="ClinSymApp.updateParam(\'question_type\', this.value)">'
      + opt("mixed", T("qt_mixed", "Misto (Automatico per carta)"), p.question_type)
      + opt("diagnosis", T("qt_diag", "Diagnosi più probabile"), p.question_type)
      + opt("workup", T("qt_workup", "Iter diagnostico / Prossimo passo"), p.question_type)
      + opt("therapy", T("qt_therapy", "Terapia di prima scelta / Gestione"), p.question_type)
      + opt("mechanism", T("qt_mech", "Fisiopatologia / Farmacologia"), p.question_type)
      + '</select></div>'
      + '<div class="field-group"><label class="field-lbl" for="csStrat">' + esc(T("lbl_strat", "Campionamento Carte")) + '</label>'
      + '<select id="csStrat" class="cs-select" onchange="ClinSymApp.updateParam(\'strategy\', this.value)">'
      + opt("spread", T("st_spread", "Distribuito tra mazzi / argomenti"), p.strategy)
      + opt("lapses_first", T("st_lapses", "Prima le carte con più errori"), p.strategy)
      + opt("random", T("st_random", "Casuale"), p.strategy)
      + opt("order", T("st_order", "Ordine di selezione in Sfoglia"), p.strategy)
      + '</select></div>'
      + '<div class="field-group"><label class="field-lbl" for="csSrc">' + esc(T("lbl_sources", "Fonti Cliniche")) + '</label>'
      + '<select id="csSrc" class="cs-select" onchange="ClinSymApp.updateParam(\'source_mode\', this.value)">'
      + opt("hybrid", hybridLbl, p.source_mode)
      + opt("cards_only", T("src_cards_only", "Solo flashcard selezionate (rapido)"), p.source_mode)
      + opt("cards_rag", T("src_cards_rag", "Flashcard + Documenti locali") + " (" + nRag + ")", p.source_mode)
      + '</select></div>'
      + '<div class="field-group"><label class="field-lbl" for="csQLang">' + esc(T("lbl_qlang", "Lingua Quesiti")) + '</label>'
      + '<select id="csQLang" class="cs-select" onchange="ClinSymApp.updateParam(\'question_language\', this.value)">'
      + qLangOpts
      + '</select></div>'
      + '</div>'
      + zeroWarn
      + '<div class="params-footer">'
      + '<div class="toggles-row">'
      + '<label><input id="csExclSusp" type="checkbox" ' + (p.exclude_suspended !== false ? 'checked' : '') + ' onchange="ClinSymApp.updateParam(\'exclude_suspended\', this.checked)" /> ' + esc(exclSuspLbl) + '</label>'
      + '<label><input id="csOpenMedia" type="checkbox" ' + (p.open_access_media_enabled ? 'checked' : '') + ' onchange="ClinSymApp.updateParam(\'open_access_media_enabled\', this.checked)" /> ' + esc(T("chk_open_media", "Immagini mediche Open Access")) + '</label>'
      + '</div>'
      + (hasSlots
          ? '<button type="button" class="pill-btn primary" title="' + esc(genTitle) + '" onclick="ClinSymApp.generateNext()" ' + (canGenNext ? '' : 'disabled') + '>' + ico("play") + ' ' + esc(T("btn_next_q", "Prossimo quesito")) + '</button>'
          : '')
      + '</div></div>';
  }

  function renderVitals(vit, ageYears) {
    vit = (vit && typeof vit === "object") ? vit : {};
    var vt = getVitalThresholdsForAge(ageYears);
    var isPed = Number.isFinite(ageYears) && ageYears < 12;
    var defPas = isPed ? Math.round((vt.pa_sistolica.warn_low + vt.pa_sistolica.warn_high) * 0.5) : 125;
    var defPad = isPed ? Math.round((vt.pa_diastolica.warn_low + vt.pa_diastolica.warn_high) * 0.5) : 78;
    var defFc = isPed ? Math.round((vt.fc.warn_low + vt.fc.warn_high) * 0.5) : 84;
    var defFr = isPed ? Math.round((vt.fr.warn_low + vt.fr.warn_high) * 0.5) : 16;
    var pas = Math.round(parseFiniteNum(vit.pa_sistolica, defPas));
    var pad = Math.round(parseFiniteNum(vit.pa_diastolica, defPad));
    var pamVal = Math.round((pas + 2 * pad) / 3);
    var fc = Math.round(parseFiniteNum(vit.fc, defFc));
    var spo2 = Math.round(parseFiniteNum(vit.spo2, 97));
    var fr = Math.round(parseFiniteNum(vit.fr, defFr));
    var tc = parseFiniteNum(vit.tc, 36.7);
    var gcs = Math.round(parseFiniteNum(vit.gcs, 15));
    var lblBp = T("vit_bp", "PA");
    var lblMap = T("vit_map", "PAM");
    var lblHr = T("vit_hr", "FC");
    var lblRr = T("vit_rr", "FR");
    var lblTemp = T("vit_temp", "TC");
    var tiles = [
      [lblBp, pas + "/" + pad, "mmHg", lblMap + " " + pamVal + " mmHg", vitalSeverity("pas", pas, pad, vt)],
      [lblHr, String(fc), "bpm", String(vit.ritmo_polso || T("vit_reg", "Regolare")), vitalSeverity("fc", fc, undefined, vt)],
      ["SpO₂", spo2 + "%", "", String(vit.ossigenoterapia_ingresso || T("vit_ra", "in aria ambiente")), vitalSeverity("spo2", spo2, undefined, vt)],
      [lblRr, String(fr), T("vit_rr_unit", "atti/min"), lblRr, vitalSeverity("fr", fr, undefined, vt)],
      [lblTemp, fmtDec(tc, 1), "°C", lblTemp, vitalSeverity("tc", tc, undefined, vt)],
      ["GCS", gcs + "/15", "", "GCS", vitalSeverity("gcs", gcs, undefined, vt)]
    ];
    return '<div class="vitals-grid">' + tiles.map(function(t) {
      var cls = t[4][0] === "ok" ? "" : (" " + t[4][0]);
      return '<div class="vital-tile' + cls + '">'
        + '<div class="vt-head"><span class="vt-lbl">' + esc(t[0]) + '</span><span class="vt-tag">' + esc(t[4][1]) + '</span></div>'
        + '<div class="vt-val">' + esc(t[1]) + ' <span class="vt-unit">' + esc(t[2]) + '</span></div>'
        + '<div class="vt-sub" title="' + esc(t[3]) + '">' + esc(t[3]) + '</div>'
        + '</div>';
    }).join("") + '</div>';
  }

  function cleanReportPlaceholder(val) {
    var s = String(val === undefined || val === null ? "" : val).trim();
    if (!s) return "";
    var low = s.toLowerCase();
    if (
      low === "none" || low === "n/a" || low === "na" || low === "n/d" || low === "nd" ||
      low === "null" || low === "nessuna" || low === "nessuno" || low === "aucune" ||
      low === "keine" || low === "ninguna" || low === "-" || low === "—" || low === "–" || low === "nil"
    ) {
      return "";
    }
    return s;
  }

  function normalizeReportFlag(rawFlag) {
    var s = String(rawFlag || "N").toUpperCase().replace(/\s+/g, " ").trim();
    if (!s) return "N";
    if (s === "CRIT" || s === "CRITICO" || s === "CRITICAL" || s === "CRÍTICO" || s === "CRITIQUE" || s === "KRITISCH" || s.indexOf("‼") !== -1) {
      return "CRIT";
    }
    if (s === "POS" || s === "POSITIVO" || s === "POSITIVE" || s === "POSITIF" || s === "POSITIV" || s === "+" || s.indexOf("+ POS") === 0) {
      return "POS";
    }
    if (s === "NEG" || s === "NEGATIVO" || s === "NEGATIVE" || s === "NÉGATIF" || s === "NEGATIF" || s === "NEGATIV") {
      return "NEG";
    }
    if (s === "H" || s === "ALTO" || s === "HIGH" || s === "ÉLEVÉ" || s === "ELEVE" || s === "HOCH" || s.indexOf("↑") === 0) {
      return "H";
    }
    if (s === "L" || s === "BASSO" || s === "LOW" || s === "BAJO" || s === "BAS" || s === "NIEDRIG" || s.indexOf("↓") === 0) {
      return "L";
    }
    if (s.indexOf("CRIT") === 0 || s.indexOf("CRÍT") === 0 || s.indexOf("KRIT") === 0) return "CRIT";
    if (s.indexOf("POS") === 0) return "POS";
    if (s.indexOf("NEG") === 0 || s.indexOf("NÉG") === 0) return "NEG";
    if (s.indexOf("HIGH") === 0 || s.indexOf("ALTO") === 0 || s.indexOf("ÉLEV") === 0 || s.indexOf("ELEV") === 0 || s.indexOf("HOCH") === 0) return "H";
    if (s.indexOf("LOW") === 0 || s.indexOf("BASSO") === 0 || s.indexOf("BAJO") === 0 || s.indexOf("BAS") === 0 || s.indexOf("NIEDRIG") === 0) return "L";
    return "N";
  }

  function resolveReportCat(rep) {
    var cat = String(rep.categoria || "").toLowerCase().trim();
    var tit = String(rep.titolo_esame || "").toLowerCase().trim();
    var tg = String(rep.tipo_grafico || "").toLowerCase().trim();
    var mm = String(rep.media_modality || "").toLowerCase().trim();
    if (cat.indexOf("emogas") !== -1 || cat.indexOf("ega") !== -1 || cat.indexOf("abg") !== -1 || cat.indexOf("blood gas") !== -1 || cat.indexOf("gasometr") !== -1 || cat.indexOf("gaz du sang") !== -1 || cat.indexOf("blutgas") !== -1) return "ega";
    if (cat === "ecg" || cat === "ekg" || cat.indexOf("elettrocardio") !== -1 || cat.indexOf("electrocardio") !== -1 || cat.indexOf("elektrokardio") !== -1) return "ecg";
    if (cat.indexOf("microscop") !== -1 || cat.indexOf("istolog") !== -1 || cat.indexOf("histolog") !== -1 || cat.indexOf("patolog") !== -1 || cat.indexOf("patholog") !== -1 || cat.indexOf("citolog") !== -1) return "microscopy";
    if (cat.indexOf("funzional") !== -1 || cat.indexOf("functional") !== -1 || cat.indexOf("fonctionn") !== -1 || cat.indexOf("funktion") !== -1 || cat.indexOf("spirom") !== -1) return "functional";
    if (cat.indexOf("imaging") !== -1 || cat.indexOf("radiolog") !== -1 || cat.indexOf("bildgeb") !== -1 || cat.indexOf("imagerie") !== -1) return "imaging";
    if (cat.indexOf("lab") !== -1 || cat.indexOf("ematochim") !== -1 || cat.indexOf("biochim") !== -1) return "lab";
    if (/\b(?:ega|abg|vbg|cbg|bga)\b|emogas|blood\s+gas|gasometr|gaz\s+du\s+sang|blutgas/.test(tit) || tg === "ega") return "ega";
    if (/\b(?:ecg|ekg)\b|elettrocardio|[eé]lectrocardio|elektrokardio/.test(tit) || tg === "ecg") return "ecg";
    if (/\b(?:striscio|smear|biops\w*|istolog\w*|histolog\w*|citolog\w*|cytolog\w*|sedimento)\b/.test(tit) || mm === "microscopy") return "microscopy";
    if (/\b(?:spirometr\w*|emg|eeg|dlco|polisonnograf\w*|ergometr\w*|manometr\w*)\b/.test(tit)) return "functional";
    if (/\b(?:rx|cxr|x-ray|radiograf\w*|radiograph\w*|r[öo]ntgen\w*|tc|tac|ct|tdm|rm|rmn|mri|irm|mrt|risonanza|ecograf\w*|ecocardio\w*|echocardio\w*|ultrasound|sonograf\w*|doppler|pocus|tte|tee)\b/.test(tit) || tg === "imaging_card" || mm === "xray" || mm === "ct" || mm === "mri" || mm === "ultrasound") return "imaging";
    return "lab";
  }

  function getCoreEgaKey(row) {
    var name = String((row && row.parametro) || "").toLowerCase();
    if (!name) return "";
    if (/\bph\b/.test(name) && !/\b(?:urin|harn|gastric|fecal|stool|pleur|ascit|liquor|csf|synovial|vaginal)/.test(name)) return "ph";
    if (/(?:^|[^a-z0-9_])(?:paco2|pco2|paco₂|pco₂)(?![a-z0-9_₂₃])/.test(name)) return "paco2";
    if (/(?:^|[^a-z0-9_])(?:pao2|po2|pao₂|po₂)(?![a-z0-9_₂₃])(?!\s*\/\s*fio)/.test(name) && !/\b(?:rapporto|ratio|p\/f|pf)\b/.test(name)) return "pao2";
    if (/(?:^|[^a-z0-9_])(?:hco3|hco₃|bicarbonat)/.test(name)) return "hco3";
    if (/\b(?:be|sbe|base\s*excess|eccesso\s+(?:di\s+)?basi|exceso\s+de\s+bases|exc[èe]s\s+de\s+base|basen[üu]berschuss)\b/.test(name)) return "be";
    if (/\b(?:lattat\w*|lactat\w*|laktat\w*|lac)\b/.test(name) && !/\b(?:ldh|deidrogenas|dehydrogenas|lupus|anticoag|antifosfolipid|antiphospholipid)/.test(name)) return "lac";
    return "";
  }

  function isCoreEgaRow(row, plottedKeys) {
    var k = getCoreEgaKey(row);
    if (!k) return false;
    if (Array.isArray(plottedKeys) && plottedKeys.length) {
      return plottedKeys.indexOf(k) !== -1;
    }
    return true;
  }

  function extractReportGallery(rep) {
    if (Array.isArray(rep._media_gallery) && rep._media_gallery.length) {
      return rep._media_gallery.filter(function(item) {
        return item && typeof item === "object" && safeDataUri(item.uri);
      });
    }
    var singleUri = safeDataUri(rep._media_data_uri);
    if (singleUri) {
      var sm = (rep.open_access_media && typeof rep.open_access_media === "object") ? rep.open_access_media : {};
      return [{
        uri: singleUri,
        caption_neutral: sm.caption_neutral || rep.titolo_esame || T("img_fallback", "Immagine clinica"),
        view_label: sm.view_label || "",
        source_name: sm.source_name || "Open Access",
        source_page_url: sm.source_page_url || "",
        license_name: sm.license_name || "CC",
        author: sm.author || ""
      }];
    }
    return [];
  }

  function extractImagingSigns(rep) {
    var dg = (rep && rep.dati_grafico && typeof rep.dati_grafico === "object") ? rep.dati_grafico : {};
    var raw = Array.isArray(dg.imaging_segni_chiave) ? dg.imaging_segni_chiave : [];
    var out = [];
    var seen = {};
    for (var i = 0; i < raw.length; i++) {
      var s = cleanReportPlaceholder(raw[i]);
      if (!s) continue;
      var k = s.toLowerCase();
      if (seen[k]) continue;
      seen[k] = true;
      out.push(s);
    }
    return out;
  }

  function renderReports(reports, revealed, clues, showClues) {
    var prepared = prepareVisibleReports(reports);
    if (!prepared.length) return "";

    var catMetaMap = {
      lab: { pill: T("cat_lab", "Laboratorio"), descLbl: T("report_lbl_lab", "Note di laboratorio:") },
      ega: { pill: T("cat_ega", "Emogasanalisi"), descLbl: T("report_lbl_ega", "Interpretazione:") },
      ecg: { pill: T("cat_ecg", "ECG"), descLbl: T("report_lbl_ecg", "Interpretazione tracciato:") },
      imaging: { pill: T("cat_imaging", "Imaging"), descLbl: T("report_lbl_imaging", "Referto radiologico:") },
      microscopy: { pill: T("cat_microscopy", "Microscopia"), descLbl: T("report_lbl_microscopy", "Referto anatomo-patologico:") },
      functional: { pill: T("cat_functional", "Funzionale"), descLbl: T("report_lbl_functional", "Referto funzionale:") }
    };

    var inner = prepared.map(function(entry, idx) {
      var rep = entry.rep;
      var rows = entry.rows;
      var egaUri = entry.egaUri;
      var gallery = entry.gallery;
      var descTrim = entry.descTrim;
      var signs = entry.signs;
      var catKey = resolveReportCat(rep);
      var catMeta = catMetaMap[catKey] || catMetaMap.lab;

      // Avoid duplicating core ABG parameters already plotted in the quantitative EGA SVG chart
      var displayRows = egaUri ? rows.filter(function(r) { return !isCoreEgaRow(r, rep._ega_plotted_keys); }) : rows;

      var dataHtml = "";
      if (displayRows.length) {
        if (catKey === "ecg" || catKey === "imaging" || catKey === "functional") {
          dataHtml = '<div class="metric-strip">' + displayRows.map(function(r) {
            var nf = normalizeReportFlag(r.flag);
            var chipCls = nf === "CRIT" ? " is-crit" : ((nf === "H" || nf === "POS") ? " is-high" : (nf === "L" ? " is-low" : ""));
            var valStr = String(r.valore || "").trim();
            var unitStr = cleanReportPlaceholder(r.unita);
            var refStr = cleanReportPlaceholder(r.range_rif);
            var isTextVal = !/^[<>≤≥+\-−]?\s*\d/.test(valStr) || valStr.length > 14;
            return '<div class="metric-chip' + chipCls + '">'
              + '<div class="metric-chip-lbl">' + renderInlineMarkdown(r.parametro, { allowLinks: false }) + '</div>'
              + '<div class="metric-chip-val' + (isTextVal ? ' is-text' : '') + '">'
              + renderInlineMarkdown(valStr, { allowLinks: false })
              + (unitStr ? '<span class="metric-chip-unit">' + renderInlineMarkdown(unitStr, { allowLinks: false }) + '</span>' : '')
              + '</div>'
              + (refStr ? '<div class="metric-chip-ref">' + renderInlineMarkdown(refStr, { allowLinks: false }) + '</div>' : '')
              + '</div>';
          }).join("") + '</div>';
        } else {
          var hasUnit = displayRows.some(function(r) { return !!cleanReportPlaceholder(r.unita); });
          var hasRef = displayRows.some(function(r) { return !!cleanReportPlaceholder(r.range_rif); });
          var extraLbl = egaUri
            ? ('<div class="ega-extra-lbl">' + esc(T("ega_extra_params_lbl", "Parametri aggiuntivi (Point-of-Care)")) + '</div>')
            : "";
          dataHtml = extraLbl + '<div class="table-scroll"><table class="lab-table"><thead><tr>'
            + '<th>' + esc(T("th_param", "Parametro")) + '</th>'
            + '<th class="num">' + esc(T("th_value", "Valore")) + '</th>'
            + (hasUnit ? '<th>' + esc(T("th_unit", "Unità")) + '</th>' : '')
            + (hasRef ? '<th>' + esc(T("th_ref", "Riferimento")) + '</th>' : '')
            + '<th>' + esc(T("th_flag", "Esito")) + '</th>'
            + '</tr></thead><tbody>'
            + displayRows.map(function(r) {
              var nf = normalizeReportFlag(r.flag);
              var rCls = "", bHtml = '<span class="badge badge-light">' + esc(T("flag_norm", "Normale")) + '</span>';
              if (nf === "CRIT") {
                rCls = "lab-row-crit"; bHtml = '<span class="badge badge-crit-solid">' + esc(T("flag_crit", "‼ CRITICO")) + '</span>';
              } else if (nf === "POS") {
                rCls = "lab-row-high"; bHtml = '<span class="badge badge-warn-solid">' + esc(T("flag_pos", "+ POSITIVO")) + '</span>';
              } else if (nf === "NEG") {
                bHtml = '<span class="badge badge-light">' + esc(T("flag_neg", "Negativo")) + '</span>';
              } else if (nf === "H") {
                rCls = "lab-row-high"; bHtml = '<span class="badge badge-warn-solid">' + esc(T("flag_high", "↑ ALTO")) + '</span>';
              } else if (nf === "L") {
                rCls = "lab-row-low"; bHtml = '<span class="badge badge-low-solid">' + esc(T("flag_low", "↓ BASSO")) + '</span>';
              }
              var valStr = String(r.valore || "").trim();
              var isTextVal = !/^[<>≤≥+\-−]?\s*\d/.test(valStr) || valStr.length > 14;
              var unitStr = cleanReportPlaceholder(r.unita);
              var refStr = cleanReportPlaceholder(r.range_rif);
              var refWrapCls = refStr.length > 18 ? "lab-ref-wrap" : "nowrap";
              return '<tr class="' + rCls + '">'
                + '<td>' + renderInlineMarkdown(r.parametro, { allowLinks: false }) + '</td>'
                + '<td class="lab-val' + (isTextVal ? ' lab-val-text' : '') + '">' + renderInlineMarkdown(valStr, { allowLinks: false }) + '</td>'
                + (hasUnit ? '<td class="nowrap">' + (unitStr ? renderInlineMarkdown(unitStr, { allowLinks: false }) : '') + '</td>' : '')
                + (hasRef ? '<td class="' + refWrapCls + '" style="font-family:var(--font-mono);color:var(--text-muted);">' + (refStr ? renderInlineMarkdown(refStr, { allowLinks: false }) : '—') + '</td>' : '')
                + '<td class="nowrap">' + bHtml + '</td></tr>';
            }).join("") + '</tbody></table></div>';
        }
      }

      var egaAlt = rep.titolo_esame || "EGA";
      var egaBtnLabel = egaAlt + " — " + T("click_zoom", "clicca per ingrandire");
      var egaHtml = egaUri
        ? ('<div class="ega-wrap"><button type="button" class="img-zoom-btn" aria-label="' + esc(egaBtnLabel) + '" onclick="var im=this.querySelector(\'img\'); if(im) ClinSymApp.openLightbox(im.src, im.alt, \'wide\')"><img src="' + esc(egaUri) + '" alt="' + esc(egaAlt) + '" /></button></div>')
        : "";
      var imgHtml = "";
      if (gallery.length) {
        var multiNote = gallery.length > 1
          ? '<div class="media-gallery-note">' + gallery.length + ' ' + esc(T("multi_view_note", "proiezioni dello stesso esame")) + '</div>'
          : '';
        imgHtml = multiNote + '<div class="media-gallery' + (gallery.length === 1 ? ' single' : '') + '">'
          + gallery.map(function(mItem) {
            var u = safeDataUri(mItem.uri);
            var viewBadge = mItem.view_label ? ('<div class="media-view-pill">' + esc(mItem.view_label) + '</div>') : '';
            var capTitle = mItem.caption_neutral || rep.titolo_esame || T("img_fallback", "Immagine clinica");
            var hasViewAlready = mItem.view_label && capTitle.toLowerCase().indexOf(mItem.view_label.toLowerCase()) !== -1;
            var capFull = (mItem.view_label && !hasViewAlready ? (mItem.view_label + " — ") : "")
              + capTitle + " — " + (mItem.source_name || "Open Access")
              + " (" + (mItem.license_name || "CC") + (revealed && mItem.author ? (", " + mItem.author) : "") + ")";
            var srcUrl = (revealed && /^https:\/\//i.test(String(mItem.source_page_url || ""))) ? String(mItem.source_page_url) : "";
            var srcLinkHtml = srcUrl
              ? (' · <a class="media-src-link" href="javascript:void(0)" data-url="' + esc(srcUrl) + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + esc(T("media_source_link", "Fonte originale")) + '</a>')
              : '';
            return '<div class="media-fig">'
              + viewBadge
              + '<button type="button" class="img-zoom-btn" aria-label="' + esc(capFull + ' — ' + T("click_zoom", "clicca per ingrandire")) + '" onclick="var im=this.querySelector(\'img\'); if(im) ClinSymApp.openLightbox(im.src, im.alt)"><img src="' + esc(u) + '" alt="' + esc(capFull) + '" /></button>'
              + '<div class="media-cap">' + esc(capFull) + ' (' + esc(T("click_zoom", "clicca per ingrandire")) + ')' + srcLinkHtml + '</div>'
              + '</div>';
          }).join("")
          + '</div>';
      }

      var signsHtml = "";
      if (signs.length && catKey === "imaging") {
        signsHtml = '<div class="imaging-signs-bar"><span class="imaging-signs-lbl">' + esc(T("imaging_findings_lbl", "Segni chiave")) + ':</span>'
          + signs.map(function(sg, sidx) {
            var sgInner = (showClues && Array.isArray(clues) && clues.length)
              ? applyCluesAndHighlights(sg, clues, true, [], "")
              : renderInlineMarkdown(sg, { allowLinks: false });
            return '<span class="imaging-sign-pill" data-clue-field="imaging-sign-' + idx + '-' + sidx + '">' + sgInner + '</span>';
          }).join("")
          + '</div>';
      }

      var descHtml = "";
      if (descTrim) {
        var descInner = (showClues && Array.isArray(clues) && clues.length)
          ? applyCluesAndHighlights(descTrim, clues, true, [], "")
          : renderInlineMarkdown(descTrim, { allowLinks: false });
        descHtml = '<div class="report-desc"><strong>' + esc(catMeta.descLbl) + '</strong> <span data-clue-field="report-desc-' + idx + '">' + descInner + '</span></div>';
      }

      return '<div class="report-box report-cat-' + catKey + '" data-cat="' + catKey + '">'
        + '<div class="report-head"><div><div class="report-uo">' + esc(rep.unita_operativa || T("diag_uo_fallback", "Diagnostica")) + ' • #' + String(idx + 1).padStart(2, "0") + '</div>'
        + '<div class="report-name">' + esc(rep.titolo_esame || T("exam_fallback", "Esame")) + '</div></div>'
        + '<span class="report-cat-pill report-cat-pill-' + catKey + '">' + esc(catMeta.pill) + '</span></div>'
        + imgHtml + egaHtml + dataHtml + signsHtml + descHtml
        + '</div>';
    }).join("");
    return '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("card_reports", "Accertamenti eseguiti")) + ' (' + prepared.length + ')</div></div>' + inner + '</div>';
  }

  function renderLegalFooter() {
    return '<footer class="legal-footer">'
      + '<span>' + esc(T("legal_disclaimer", "Solo uso didattico — Contenuti generati da AI (Google Gemini), non costituiscono parere medico o diagnosi clinica.")) + '</span>'
      + '<span class="legal-links">'
      + '<a class="legal-link coffee" href="javascript:void(0)" data-url="' + CLINSYM_COFFEE_URL + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + ico("coffee") + ' ' + esc(T("support_cta", "Offrimi un caffè")) + '</a>'
      + '<a class="legal-link" href="javascript:void(0)" data-url="' + CLINSYM_GITHUB_URL + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + esc(T("github_lbl", "GitHub")) + ' ' + ico("ext") + '</a>'
      + '</span></footer>';
  }

  function renderSupportCard() {
    return '<div class="support-card">'
      + '<div class="support-copy">'
      + '<div class="support-title">' + ico("coffee") + ' ' + esc(T("support_title", "ClinSym ti sta aiutando nello studio?")) + '</div>'
      + '<div class="support-body">' + esc(T("support_body", "ClinSym for Anki è gratuito e open source, sviluppato nel tempo libero. Se ti è utile per preparare gli esami, un piccolo caffè aiuta a mantenerlo aggiornato.")) + '</div>'
      + '</div>'
      + '<button type="button" class="support-btn" data-url="' + CLINSYM_COFFEE_URL + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + ico("coffee") + ' ' + esc(T("support_cta", "Offrimi un caffè")) + '</button>'
      + '</div>';
  }

  function renderSummaryView() {
    var sum = state.summary || {};
    var missed = Array.isArray(sum.missed_questions) ? sum.missed_questions : [];
    var specs = Array.isArray(sum.by_specialty) ? sum.by_specialty : [];
    var slots = Array.isArray(state.slots) ? state.slots : [];
    var ps = state.pool_stats || {};
    var matching = Number(ps.matching || 0);
    var totQ = Number(sum.total_questions || 0);
    var ansQ = Number(sum.answered_count || 0);
    var corrQ = Number(sum.correct_count || 0);
    var wrongQ = Number(sum.wrong_count || 0);
    var revQ = Number(sum.revealed_count || 0);
    var unansQ = Number(sum.unanswered_count || 0);

    var accStr = ansQ > 0 ? (fmtDec(Number(sum.accuracy_pct || 0), 1) + "%") : "—";
    var specHtml = specs.length ? ('<div class="card"><div class="card-header"><div class="card-title">' + esc(T("sum_by_spec", "Rendimento per area clinica")) + '</div></div>'
      + specs.map(function(sp) {
        return '<div style="margin-bottom:10px;"><div style="display:flex;justify-content:space-between;font-size:0.84rem;font-weight:700;">'
          + '<span>' + esc(sp.specialty) + '</span><span>' + sp.correct + '/' + sp.total + ' (' + sp.pct + '%)</span></div>'
          + '<div class="bar-track"><div class="bar-fill" style="width:' + Number(sp.pct || 0) + '%;"></div></div></div>';
      }).join("") + '</div>') : "";

    var missedHtml = "";
    if (missed.length) {
      missedHtml = '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("sum_missed", "Quesiti da rivedere")) + ' (' + missed.length + ')</div>'
        + ((Array.isArray(sum.missed_nids) && sum.missed_nids.length)
            ? '<button type="button" class="pill-btn" onclick="ClinSymApp.openMissedInBrowser()">' + ico("ext") + ' ' + esc(T("sum_show_browse", "Apri carte in Sfoglia")) + ' (' + sum.missed_nids.length + ')</button>'
            : '')
        + '</div>'
        + missed.map(function(m) {
          return '<div class="anki-card-box" style="cursor:pointer;" onclick="ClinSymApp.goToQuestion(' + Number(m.index || 0) + ')">'
            + '<div><div style="font-weight:700;">#' + (Number(m.index || 0) + 1) + ' • ' + esc(m.title) + '</div>'
            + '<div style="font-size:0.78rem;color:var(--text-muted);">' + esc(m.specialty) + ' • <b style="color:var(--crit);">' + esc(m.selected) + '</b> → <b style="color:var(--ok);">' + esc(m.correct) + ') ' + renderInlineMarkdown(m.correct_text, { allowLinks: false }) + '</b></div></div>'
            + '<button type="button" class="pill-btn">' + esc(T("btn_review", "Rivedi")) + ' ' + ico("right") + '</button></div>';
        }).join("") + '</div>';
    } else if (ansQ > 0) {
      missedHtml = '<div class="card" style="text-align:center;padding:24px;"><div style="font-weight:700;font-size:0.96rem;color:var(--ok);">' + esc(T("sum_no_errors", "Nessun errore nei quesiti completati.")) + '</div></div>';
    }

    var unansHtml = "";
    if (unansQ > 0) {
      var unansSlots = slots.filter(function(s) { return s && !s.submitted; });
      if (unansSlots.length) {
        unansHtml = '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("sum_unans_title", "Quesiti non ancora completati")) + ' (' + unansSlots.length + ')</div></div>'
          + '<div style="display:flex;gap:8px;flex-wrap:wrap;">'
          + unansSlots.map(function(s) {
            return '<button type="button" class="pill-btn" onclick="ClinSymApp.goToQuestion(' + Number(s.index) + ')">#' + (Number(s.index) + 1) + ' ' + ico("right") + '</button>';
          }).join("") + '</div></div>';
      }
    }

    var continueBtn = matching > 0
      ? '<button type="button" class="pill-btn primary" onclick="ClinSymApp.generateNext()" ' + (isAiOnline() && !state.is_generating ? '' : 'disabled') + '>' + ico("play") + ' ' + esc(T("sum_continue", "Nuovo quesito")) + '</button>'
      : '<button type="button" class="pill-btn warn-btn" onclick="ClinSymApp.toggleParams(true)">' + ico("alert") + ' ' + esc(T("btn_zero_cards", "0 carte — Modifica filtro")) + '</button>';

    var qCountWord = isSingular(totQ) ? T("q_singular", "quesito") : T("q_plural", "quesiti");
    return '<main class="main-wrap">'
      + '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:10px;">'
      + '<div><h2 style="margin:0;font-size:1.25rem;">' + esc(T("sum_title", "Riepilogo della sessione")) + '</h2><div style="color:var(--text-muted);font-size:0.82rem;">' + totQ + ' ' + esc(qCountWord) + '</div></div>'
      + '<div style="display:flex;gap:8px;flex-wrap:wrap;">'
      + continueBtn
      + (slots.length ? '<button type="button" class="pill-btn" onclick="ClinSymApp.toggleSummary(false)">' + ico("left") + ' ' + esc(T("sum_back", "Torna ai quesiti")) + '</button>' : '')
      + '</div></div>'
      + '<div class="kpi-grid">'
      + '<div class="kpi-card"><div class="kpi-lbl">' + esc(T("kpi_acc", "Accuratezza")) + '</div><div class="kpi-val" style="color:var(--ok);">' + accStr + '</div><div class="kpi-sub">' + corrQ + '/' + ansQ + '</div></div>'
      + '<div class="kpi-card"><div class="kpi-lbl">' + esc(T("kpi_corr", "Risposte Corrette")) + '</div><div class="kpi-val" style="color:var(--ok);">' + corrQ + '</div><div class="kpi-sub">/ ' + ansQ + '</div></div>'
      + '<div class="kpi-card"><div class="kpi-lbl">' + esc(T("kpi_wrong", "Risposte Errate")) + '</div><div class="kpi-val" style="color:var(--crit);">' + wrongQ + '</div><div class="kpi-sub">/ ' + ansQ + '</div></div>'
      + (revQ > 0 ? '<div class="kpi-card"><div class="kpi-lbl">' + esc(T("kpi_rev", "Soluzioni Consultate")) + '</div><div class="kpi-val" style="color:var(--accent);">' + revQ + '</div><div class="kpi-sub">' + esc(T("kpi_rev_sub", "visualizzate senza risposta")) + '</div></div>' : '')
      + (unansQ > 0 ? '<div class="kpi-card"><div class="kpi-lbl">' + esc(T("kpi_unans", "Non Completati")) + '</div><div class="kpi-val" style="color:var(--warn);">' + unansQ + '</div><div class="kpi-sub">' + esc(T("kpi_unans_sub", "riprendibili in qualsiasi momento")) + '</div></div>' : '')
      + '</div>'
      + specHtml + missedHtml + unansHtml + renderSupportCard() + renderLegalFooter() + '</main>';
  }

  function renderDebriefSection(slot, q) {
    var sel = slot.selected_letter || "";
    var corr = q.correct_letter || "A";
    var isOk = !!slot.is_correct;
    var revealedDirect = Boolean(slot.revealed_without_answer || !sel);
    var perla = q.perla_clinica || q.perla_ssm || "";
    var chatPending = isChatPendingForSlot(slot.index);

    var srcs = Array.isArray(q.sources) ? q.sources.filter(function(s) { return s && typeof s === "object"; }) : [];
    var verifiedUrls = srcs
      .filter(function(s) { return s.source_type !== "local_rag" && /^https:\/\//i.test(String(s.url || "").trim()); })
      .map(function(s) { return String(s.url).trim(); });
    var debriefLinkOpts = { allowedUrls: verifiedUrls };
    var noLinksOpts = { allowLinks: false };

    var resBanner = revealedDirect
      ? ('<div class="result-banner info" role="status" aria-live="polite"><div style="display:flex;align-items:center;gap:8px;">' + ico("eye") + '<span>' + esc(T("res_direct", "Soluzione consultata — Risposta corretta:")) + ' '
         + esc(corr) + ') ' + renderInlineMarkdown(q.correct_text, noLinksOpts) + '</span></div></div>')
      : ('<div class="result-banner ' + (isOk ? 'ok' : 'wrong') + '" role="status" aria-live="polite">'
         + '<div style="display:flex;align-items:center;gap:8px;">' + (isOk ? ico("check") : ico("x")) + '<span>' + (isOk
             ? (esc(T("res_ok", "Risposta corretta")) + ' (' + esc(sel) + ') — ' + renderInlineMarkdown(q.correct_text, noLinksOpts))
             : (esc(T("res_wrong", "Risposta errata")) + ' (' + esc(sel) + ') ' + esc(T("res_corr_is", "— Risposta corretta:")) + ' ' + esc(corr) + ') ' + renderInlineMarkdown(q.correct_text, noLinksOpts)))
         + '</span></div></div>');

    var pearlHtml = (perla || q.sintesi_diagnostico_terapeutica || q.collegamento_flashcard)
      ? '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("card_pearl", "Discussione clinica")) + '</div></div>'
        + (perla ? '<div class="pearl-box"><strong>' + esc(T("pearl_lbl", "Punto chiave:")) + '</strong> ' + renderInlineMarkdown(perla, debriefLinkOpts) + '</div>' : '')
        + (q.sintesi_diagnostico_terapeutica ? '<div style="margin-top:10px;font-size:0.86rem;"><strong>' + esc(T("synth_lbl", "Inquadramento diagnostico-terapeutico")) + '</strong><div style="margin-top:4px;">' + renderMarkdown(q.sintesi_diagnostico_terapeutica, debriefLinkOpts) + '</div></div>' : '')
        + (q.collegamento_flashcard ? '<div style="margin-top:10px;padding:9px 12px;border-radius:8px;background:var(--accent-bg);font-size:0.84rem;"><strong>' + esc(T("card_link_lbl", "Riferimento alla flashcard:")) + '</strong> ' + renderInlineMarkdown(q.collegamento_flashcard, debriefLinkOpts) + '</div>' : '')
        + '</div>'
      : '';

    var scList = Array.isArray(q.source_cards) ? q.source_cards.filter(function(c) { return c && typeof c === "object"; }) : [];
    var ankiHtml = scList.length
      ? '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("card_origin", "Flashcard di origine")) + ' (' + scList.length + ')</div></div>'
        + scList.map(function(c) {
          var nidNum = Number(c.nid || 0);
          return '<div class="anki-card-box">'
            + '<div style="flex:1;min-width:220px;"><div style="font-size:0.74rem;font-weight:700;color:var(--accent);">' + esc(c.deck_name || "") + '</div>'
            + '<div style="font-size:0.83rem;margin-top:2px;">' + esc(c.front_preview || "") + '</div></div>'
            + (nidNum > 0 ? ('<button type="button" class="pill-btn" onclick="ClinSymApp.openCardInBrowser(' + nidNum + ')">' + ico("ext") + ' ' + esc(T("btn_open_browse", "Apri in Sfoglia")) + '</button>') : '')
            + '</div>';
        }).join("") + '</div>'
      : '';

    var webBrief = String(q.sintesi_evidenze_web || "").trim();
    var webGroundingUnavail = String(q.web_grounding_status || "").toLowerCase() === "unavailable";
    var ragGroundingUnavail = String(q.rag_grounding_status || "").toLowerCase() === "unavailable";
    var srcHtml = "";
    if (srcs.length || q.spiegazione_fonti_integrata || webBrief || webGroundingUnavail || ragGroundingUnavail) {
      var normHost = function(v) { return String(v || "").toLowerCase().replace(/^www\./, "").replace(/\/+$/, "").trim(); };
      srcHtml = '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("card_sources", "Fonti cliniche di riferimento")) + '</div></div>'
        + (webGroundingUnavail ? '<div class="source-item" style="font-size:0.80rem;color:var(--warn);">' + ico("alert") + ' ' + esc(T("web_grounding_unavailable", "Verifica Web non disponibile per questo quesito (generato da flashcard/fonti locali).")) + '</div>' : '')
        + (ragGroundingUnavail ? '<div class="source-item" style="font-size:0.80rem;color:var(--warn);">' + ico("alert") + ' ' + esc(T("rag_grounding_unavailable", "Nessun estratto pertinente trovato nei documenti locali (RAG) per questo quesito (generato dalla sola flashcard).")) + '</div>' : '')
        + (q.spiegazione_fonti_integrata ? '<div style="font-size:0.84rem;margin-bottom:8px;color:var(--text);">' + renderMarkdown(q.spiegazione_fonti_integrata, debriefLinkOpts) + '</div>' : '')
        + (webBrief ? '<details data-detail-key="web_brief" style="margin-bottom:10px;"><summary>' + esc(T("show_web_brief", "Mostra sintesi delle evidenze")) + '</summary><div class="excerpt-md">' + renderMarkdown(webBrief, debriefLinkOpts) + '</div></details>' : '')
        + srcs.map(function(s, sIdx) {
          var badge = s.source_type === "local_rag"
            ? '<span class="badge badge-ok-solid">' + esc(s.source_file || "RAG") + ' (' + esc(T("page_short", "Pag.")) + ' ' + esc(s.page_start || 1) + ')</span>'
            : '<span class="badge badge-accent-solid">Google Web Search</span>';
          var hasUrl = Boolean(s.url && /^https:\/\//i.test(String(s.url)));
          var rawTitle = String(s.title || s.domain || s.url || "").trim();
          var rawDomain = String(s.domain || "").trim();
          var showDomain = Boolean(rawDomain && normHost(rawTitle) !== normHost(rawDomain) && normHost(rawTitle).indexOf(normHost(rawDomain)) === -1);
          var domainTag = showDomain ? ('<span class="source-domain">' + esc(rawDomain) + '</span>') : '';
          var titleNode = hasUrl
            ? ('<a class="source-title-link" href="javascript:void(0)" data-url="' + esc(s.url) + '" title="' + esc(s.url) + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + esc(rawTitle) + '</a>')
            : ('<strong>' + esc(rawTitle) + '</strong>');
          var linkBtn = hasUrl
            ? ('<button type="button" class="pill-btn" data-url="' + esc(s.url) + '" title="' + esc(s.url) + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + ico("ext") + ' ' + esc(T("btn_open_src", "Apri fonte")) + '</button>')
            : '';
          var rowExcerpt = String(s.excerpt || "").trim();
          var rowLinkOpts = s.source_type === "local_rag" ? noLinksOpts : debriefLinkOpts;
          return '<div class="source-item"><div class="source-top"><div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0;flex:1;">' + badge + domainTag + '</div>' + linkBtn + '</div>'
            + '<div class="source-title-row">' + titleNode + '</div>'
            + (s.explanation ? '<div style="font-size:0.80rem;color:var(--text-muted);margin-top:3px;">' + renderInlineMarkdown(s.explanation, rowLinkOpts) + '</div>' : '')
            + (rowExcerpt ? '<details data-detail-key="src_' + sIdx + '"><summary>' + esc(T("show_excerpt", "Mostra estratto")) + '</summary><div class="excerpt-md">' + renderMarkdown(rowExcerpt, rowLinkOpts) + '</div></details>' : '')
            + '</div>';
        }).join("") + '</div>';
    }

    var chatTurns = Array.isArray(slot.tutor_chat) ? slot.tutor_chat.filter(function(t) { return t && typeof t === "object"; }) : [];
    var quickChips = [
      T("tutor_chip_1", "Perché le altre opzioni sono escluse?"),
      T("tutor_chip_2", "Gold standard diagnostico e terapeutico"),
      T("tutor_chip_3", "Meccanismo fisiopatologico chiave")
    ];
    var chatHtml = '<div class="card"><div class="card-header"><div class="card-title">' + esc(T("card_tutor", "Approfondimento con Tutor clinico")) + '</div></div>'
      + '<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">'
      + quickChips.map(function(qp) {
        return '<button type="button" class="pill-btn tutor-action-btn tutor-chip" data-prompt="' + esc(qp) + '" ' + (chatPending ? 'disabled' : '') + ' onclick="ClinSymApp.askTutor(this.getAttribute(\'data-prompt\'))">' + esc(qp) + '</button>';
      }).join("") + '</div>'
      + '<div id="tutorChatLog" class="chat-log" role="log" aria-live="polite" aria-relevant="additions text">'
      + chatTurns.map(function(t) {
        return '<div class="chat-msg user">' + esc(t.q) + '</div><div class="chat-msg ai">' + formatChatText(t.a, collectTurnAllowedUrls(t)) + '</div>';
      }).join("")
      + (chatPending ? '<div class="chat-msg ai"><em>' + esc(T("tutor_thinking", "Elaborazione risposta in corso...")) + '</em></div>' : '')
      + '</div>'
      + '<div class="chat-input-row">'
      + '<input id="tutorChatInput" class="chat-input" aria-label="' + esc(T("tutor_placeholder", "Poni una domanda su diagnosi differenziale, soglie o linee guida...")) + '" placeholder="' + esc(T("tutor_placeholder", "Poni una domanda su diagnosi differenziale, soglie o linee guida...")) + '" onkeydown="if(event.key===\'Enter\' && !event.isComposing) ClinSymApp.askTutorFromInput()" />'
      + '<button id="btnTutorAsk" type="button" class="pill-btn primary tutor-action-btn" onclick="ClinSymApp.askTutorFromInput()" ' + (chatPending ? 'disabled' : '') + '>' + ico("send") + ' ' + esc(T("btn_ask", "Invia")) + '</button>'
      + '</div></div>';

    return resBanner + pearlHtml + ankiHtml + srcHtml + chatHtml;
  }

  function renderApp() {
    var root = document.getElementById("app");
    if (!root || !state) return;

    var slots = Array.isArray(state.slots) ? state.slots : [];
    var curIdx = Number(state.current_index || 0);
    var sameSlot = (curIdx === lastRenderedSlotIdx && !viewSummary);
    var prevScrollY = window.scrollY || 0;

    var prevChatVal = "";
    var prevChatFocused = false;
    var prevChatSelStart = 0;
    var prevChatSelEnd = 0;
    var prevChatEl = document.getElementById("tutorChatInput");
    if (sameSlot && prevChatEl) {
      prevChatVal = prevChatEl.value || "";
      prevChatFocused = (document.activeElement === prevChatEl);
      try {
        prevChatSelStart = prevChatEl.selectionStart || 0;
        prevChatSelEnd = prevChatEl.selectionEnd || 0;
      } catch (e) {}
    }

    var prevFocusId = "";
    var activeBefore = document.activeElement;
    if (activeBefore && activeBefore !== document.body && activeBefore !== document.documentElement) {
      var actFocusAttr = (typeof activeBefore.getAttribute === "function") ? activeBefore.getAttribute("data-focus-id") : "";
      prevFocusId = String(actFocusAttr || activeBefore.id || "");
    }

    function restoreFocusAfterRender() {
      if (sameSlot && prevChatFocused) {
        var newChat = document.getElementById("tutorChatInput");
        if (newChat) {
          if (prevChatVal) newChat.value = prevChatVal;
          if (typeof newChat.focus === "function") newChat.focus();
          try { newChat.setSelectionRange(prevChatSelStart, prevChatSelEnd); } catch (e) {}
          return;
        }
      }
      if (prevFocusId) {
        var safeFid = prevFocusId.replace(/["\\]/g, "");
        var targetEl = (root && typeof root.querySelector === "function")
          ? root.querySelector('[data-focus-id="' + safeFid + '"]')
          : null;
        if (!targetEl && document.getElementById) {
          targetEl = document.getElementById(prevFocusId);
        }
        if (targetEl && !targetEl.disabled && typeof targetEl.focus === "function") {
          try { targetEl.focus({ preventScroll: true }); } catch (e) { try { targetEl.focus(); } catch (_e) {} }
        }
      }
    }

    var uiLangCode = String(state.ui_language || "en").toLowerCase().slice(0, 2);
    if (["it", "en", "es", "fr", "de"].indexOf(uiLangCode) === -1) uiLangCode = "en";
    if (document.documentElement && typeof document.documentElement.setAttribute === "function") {
      document.documentElement.setAttribute("lang", uiLangCode);
    }

    var openDetailsKeys = {};
    if (sameSlot) {
      var detEls = root.querySelectorAll("details[data-detail-key]");
      for (var d = 0; d < detEls.length; d++) {
        if (detEls[d].open) openDetailsKeys[detEls[d].getAttribute("data-detail-key")] = true;
      }
    }

    if (state.is_dark) {
      document.documentElement.classList.add("dark");
      document.body.classList.add("dark");
    } else {
      document.documentElement.classList.remove("dark");
      document.body.classList.remove("dark");
    }

    var scaleKey = String(state.ui_scale || "normal").toLowerCase();
    ["scale-compact", "scale-normal", "scale-large", "scale-xlarge"].forEach(function(sc) {
      document.documentElement.classList.remove(sc);
    });
    if (["compact", "normal", "large", "xlarge"].indexOf(scaleKey) === -1) scaleKey = "normal";
    document.documentElement.classList.add("scale-" + scaleKey);

    var lbCloseBtn = document.querySelector("#imgLightbox .lightbox-close");
    if (lbCloseBtn) lbCloseBtn.setAttribute("aria-label", T("close_image", "Chiudi immagine"));

    var slot = slots[curIdx] || null;
    var ps = state.pool_stats || {};
    var p = state.quiz_params || {};
    var isGen = Boolean(state.is_generating);
    var sum = state.summary || {};
    var matching = Number(ps.matching || 0);
    var aiOnline = isAiOnline();
    var aiChecking = Boolean(state.ai_status && state.ai_status.checking);
    var canGenNext = !isGen && matching > 0 && aiOnline;
    var nextDisabledTitle = !aiOnline
      ? T("ai_offline_tip", "Gemini API non raggiungibile")
      : (matching === 0 ? T("no_cards_tip", "Nessuna flashcard nel filtro") : T("gen_next_tip", "Genera un nuovo quesito"));

    var paramsVis = isParamsVisible();
    // Clean brand header: strictly "ClinSym" with nothing below the logo
    var topbar = '<header class="topbar"><div class="topbar-inner">'
      + '<div class="topbar-row">'
      + '<div class="brand-group">'
      + '<div class="brand-icon"><svg viewBox="0 0 40 40" width="22" height="22" aria-hidden="true"><polyline points="7,21 13,21 16,12 20,29 24,16 27,21 33,21" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg></div>'
      + '<div class="brand-text-wrap"><div class="brand-title">ClinSym</div></div></div>'
      + '<div class="toolbar-actions">'
      + '<button type="button" class="pill-btn ' + (paramsVis && !viewSummary ? 'active' : '') + '" data-focus-id="btn-params" aria-expanded="' + (paramsVis && !viewSummary ? 'true' : 'false') + '" onclick="ClinSymApp.toggleParams()" title="' + esc(T("btn_params_tip")) + '">' + ico("sliders") + ' ' + esc(T("btn_params", "Parametri")) + '</button>'
      + (slots.length > 0 ? '<button type="button" class="pill-btn ' + (viewSummary ? 'active' : '') + '" data-focus-id="btn-summary" aria-pressed="' + (viewSummary ? 'true' : 'false') + '" onclick="ClinSymApp.toggleSummary()">' + ico("chart") + ' ' + esc(T("btn_summary", "Riepilogo")) + '</button>' : '')
      + (slots.length > 0 && !viewSummary
          ? (matching === 0
              ? '<button type="button" class="pill-btn warn-btn" data-focus-id="btn-next-q" onclick="ClinSymApp.toggleParams(true)">' + ico("alert") + ' ' + esc(T("btn_zero_cards", "0 carte — Modifica filtro")) + '</button>'
              : '<button type="button" class="pill-btn primary" data-focus-id="btn-next-q" title="' + esc(nextDisabledTitle) + '" onclick="ClinSymApp.generateNext()" ' + (canGenNext ? '' : 'disabled') + '>' + ico("play") + ' ' + esc(T("btn_next_q", "Prossimo quesito")) + '</button>')
          : '')
      + '</div></div>';

    if (slots.length > 0) {
      topbar += '<nav class="q-rail" aria-label="' + esc(T("aria_q_rail", "Navigazione quesiti")) + '">'
        + slots.map(function(s, i) {
          if (!s || typeof s !== "object") return "";
          var cls = "q-pill";
          var symHtml = "";
          var statusLbl = T("aria_status_pending", "Non completato");
          if (s.status === "generating" || s.status === "pending") {
            cls += " generating";
            symHtml = '<span aria-hidden="true">' + ico("loader") + '</span>';
            statusLbl = T("aria_status_generating", "In generazione");
          } else if (s.status === "error") {
            symHtml = '<span aria-hidden="true">!</span>';
            statusLbl = T("aria_status_error", "Errore di generazione");
          } else if (s.submitted) {
            if (s.revealed_without_answer) {
              cls += " revealed";
              symHtml = '<span aria-hidden="true">' + ico("eye") + '</span>';
              statusLbl = T("aria_status_revealed", "Soluzione consultata");
            } else if (s.is_correct === true) {
              cls += " correct";
              symHtml = '<span aria-hidden="true">✓</span>';
              statusLbl = T("aria_status_correct", "Risposta corretta");
            } else if (s.is_correct === false) {
              cls += " wrong";
              symHtml = '<span aria-hidden="true">✗</span>';
              statusLbl = T("aria_status_wrong", "Risposta errata");
            }
          }
          var isCurPill = (i === curIdx && !viewSummary);
          if (isCurPill) cls += " current";
          var pillLabel = T("q_upper", "CASO") + " #" + (i + 1) + " — " + statusLbl;
          return '<button type="button" class="' + cls + '" data-focus-id="q-pill-' + i + '" aria-label="' + esc(pillLabel) + '"' + (isCurPill ? ' aria-current="step"' : '') + ' onclick="ClinSymApp.goToQuestion(' + i + ')">' + (i + 1) + (symHtml ? (' ' + symHtml) : '') + '</button>';
        }).join("")
        + '<button type="button" class="q-pill add-next" data-focus-id="q-pill-new" onclick="ClinSymApp.generateNext()" ' + (canGenNext ? '' : 'disabled') + ' title="' + esc(nextDisabledTitle) + '">' + ico("plus") + ' ' + esc(T("btn_new_pill", "Nuovo")) + '</button>'
        + '</nav>';
    }
    topbar += '</div></header>';

    if (viewSummary) {
      root.innerHTML = topbar + renderSummaryView();
      lastRenderedSlotIdx = -1;
      restoreFocusAfterRender();
      return;
    }

    var paramsBlock = paramsVis ? renderParamsPanel() : "";

    if (!slot) {
      var canStart = Boolean(matching > 0 && aiOnline && !isGen);
      var warnNote = "";
      if (!matching) {
        warnNote = '<div role="alert" style="color:var(--warn);font-weight:700;font-size:0.86rem;margin-bottom:12px;">' + esc(T("zero_filter_warn")) + '</div>';
      } else if (aiChecking) {
        warnNote = '<div role="status" aria-live="polite" style="color:var(--text-muted);font-weight:600;font-size:0.86rem;margin-bottom:12px;">' + esc(T("ai_checking", "Verifica connessione Gemini...")) + '</div>';
      } else if (!aiOnline) {
        warnNote = '<div role="alert" style="color:var(--warn);font-weight:700;font-size:0.86rem;margin-bottom:12px;">' + esc(T("ai_offline_msg")) + '</div>'
          + '<div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-bottom:14px;">'
          + '<button type="button" class="pill-btn primary" onclick="ClinSymApp.openSettings()">' + ico("settings") + ' ' + esc(T("btn_settings", "Impostazioni")) + '</button>'
          + '<button type="button" class="pill-btn" onclick="ClinSymApp.reprobeAi()">' + ico("refresh") + ' ' + esc(T("btn_reprobe", "Verifica connessione")) + '</button>'
          + '</div>';
      }
      var totalRaw = Number(ps.total_raw !== undefined ? ps.total_raw : (ps.total || 0));
      root.innerHTML = topbar + '<main class="main-wrap">'
        + paramsBlock
        + '<div class="center-state">'
        + '<h2 style="margin:0 0 8px 0;font-size:1.22rem;">' + esc(T("welcome_title", "Sessione clinica pronta")) + '</h2>'
        + '<div style="color:var(--text-muted);max-width:560px;margin:0 auto 18px auto;font-size:0.88rem;">'
        + esc(T("welcome_body_1", "Generazione progressiva")) + ' <strong>' + esc(T("welcome_body_strong", "un caso alla volta")) + '</strong> '
        + esc(isSingular(totalRaw) ? T("welcome_body_2_one", "da") : T("welcome_body_2", "dalle")) + ' <strong>' + totalRaw + ' ' + esc(isSingular(totalRaw) ? T("welcome_body_3_one", "flashcard selezionata") : T("welcome_body_3", "flashcard selezionate")) + '</strong>. '
        + esc(T("welcome_body_4", "")) + '</div>'
        + warnNote
        + '<button type="button" class="pill-btn primary lg" onclick="ClinSymApp.generateNext()" ' + (canStart ? '' : 'disabled') + '>' + ico("play") + ' ' + esc(T("btn_gen_first", "Genera primo quesito")) + '</button>'
        + '</div>' + renderLegalFooter() + '</main>';
      lastRenderedSlotIdx = -1;
      restoreFocusAfterRender();
      return;
    }

    if (slot.status === "pending" || slot.status === "generating") {
      root.innerHTML = topbar + '<main class="main-wrap">'
        + paramsBlock
        + '<div class="center-state" role="status" aria-live="polite" aria-busy="true">'
        + '<div class="spinner" aria-hidden="true"></div>'
        + '<h3 style="margin:0 0 6px 0;font-size:1.05rem;">' + esc(T("generating_q", "Preparazione caso clinico")) + ' #' + (curIdx + 1) + '</h3>'
        + '<div id="genStatusMsg" data-slot-index="' + curIdx + '" style="color:var(--text-muted);font-size:0.86rem;margin-bottom:16px;">' + esc(slot.status_message || "...") + '</div>'
        + '<button type="button" class="pill-btn" onclick="ClinSymApp.cancelGeneration()">' + ico("x") + ' ' + esc(T("btn_cancel_gen", "Annulla")) + '</button>'
        + '</div></main>';
      lastRenderedSlotIdx = curIdx;
      restoreFocusAfterRender();
      return;
    }

    if (slot.status === "error" || !slot.question) {
      root.innerHTML = topbar + '<main class="main-wrap">'
        + paramsBlock
        + '<div class="center-state" role="alert" aria-live="assertive">'
        + '<h3 style="margin:0 0 8px 0;font-size:1.05rem;">' + esc(T("error_q", "Generazione non completata")) + ' #' + (curIdx + 1) + '</h3>'
        + '<div style="color:var(--crit);font-size:0.84rem;max-width:600px;margin:0 auto 16px auto;">' + esc(slot.error_message || "") + '</div>'
        + '<div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;">'
        + '<button type="button" class="pill-btn primary" ' + (isGen ? 'disabled' : '') + ' onclick="ClinSymApp.retryQuestion(' + curIdx + ')">' + ico("refresh") + ' ' + esc(T("btn_retry", "Riprova")) + '</button>'
        + '<button type="button" class="pill-btn" onclick="ClinSymApp.openSettings()">' + ico("settings") + ' ' + esc(T("btn_settings", "Impostazioni")) + '</button>'
        + '<button type="button" class="pill-btn" ' + (isGen ? 'disabled' : '') + ' onclick="ClinSymApp.discardErrorSlot(' + curIdx + ')">' + ico("x") + ' ' + esc(T("btn_discard", "Rimuovi")) + '</button>'
        + '</div></div></main>';
      lastRenderedSlotIdx = curIdx;
      restoreFocusAfterRender();
      return;
    }

    var q = slot.question;
    var paz = (q.paziente && typeof q.paziente === "object") ? q.paziente : {};
    var vit = (q.parametri_vitali && typeof q.parametri_vitali === "object") ? q.parametri_vitali : {};
    var vign = (q.vignetta_clinica && typeof q.vignetta_clinica === "object") ? q.vignetta_clinica : {};
    var revealed = Boolean(slot.submitted);
    var stabCls = q._stability_tone === "red" ? "badge-red" : ((q._stability_tone === "amber" || q._stability_tone === "orange") ? "badge-orange" : "badge-green");
    var qNoLinks = { allowLinks: false };
    var qVerifiedUrls = (Array.isArray(q.sources) ? q.sources : [])
      .filter(function(s) { return s && typeof s === "object" && s.source_type !== "local_rag" && /^https:\/\//i.test(String(s.url || "").trim()); })
      .map(function(s) { return String(s.url).trim(); });
    var qExplLinks = { allowedUrls: qVerifiedUrls };

    var etaNum = parseAgeYears(paz.eta, 55);
    var etaText;
    if (etaNum < 1) {
      var monthsExact = etaNum * 12;
      if (monthsExact < 1) {
        var daysCount = Math.max(1, Math.round(etaNum * 365));
        if (daysCount < 14) {
          etaText = daysCount + " " + (daysCount === 1 ? T("age_day", "giorno") : T("age_days", "giorni"));
        } else {
          var weeksCount = Math.max(2, Math.round(daysCount / 7));
          etaText = weeksCount + " " + (weeksCount === 1 ? T("age_week", "settimana") : T("age_weeks", "settimane"));
        }
      } else {
        var monthsCount = Math.max(1, Math.round(monthsExact));
        etaText = monthsCount + " " + (monthsCount === 1 ? T("age_month", "mese") : T("age_months", "mesi"));
      }
    } else {
      etaText = Math.round(etaNum) + " " + T("age_years", "anni");
    }
    var bmiPart = (paz.peso_kg && paz.altezza_cm) ? (" • " + paz.peso_kg + " kg, " + paz.altezza_cm + " cm") : "";
    var matchedClueCount = countMatchedKeyClues(q);
    var cluesActive = Boolean(slot.show_key_clues && matchedClueCount > 0);
    var chiefHtml = cluesActive
      ? applyCluesAndHighlights(paz.motivo_ingresso || "", q.key_clues, true, [], "")
      : renderInlineMarkdown(paz.motivo_ingresso || "", qNoLinks);
    var bannerHtml = '<div class="patient-banner">'
      + '<div style="flex:1;min-width:240px;">'
      + '<div class="pb-dept">' + esc(paz.reparto || T("dept_fallback", "Area Clinica")) + '</div>'
      + '<div class="pb-name">' + esc(paz.iniziali || T("patient_fallback", "Paziente")) + ' — ' + esc(etaText) + ' (' + esc(paz.sesso || "M") + ')' + esc(bmiPart) + '</div>'
      + '<div class="pb-meta"><strong>' + esc(T("chief_complaint", "Motivo dell'accesso:")) + '</strong> <span data-clue-field="motivo">' + chiefHtml + '</span></div>'
      + '</div>'
      + '<div class="pb-badges">'
      + '<span class="badge badge-teal">' + esc(q.specialita || T("spec_fallback", "Medicina Clinica")) + '</span>'
      + '<span class="badge badge-teal">' + esc(localizeDifficulty(q.difficolta || "Intermedio")) + '</span>'
      + '<span class="badge ' + stabCls + '">' + esc(q._stability_label || T("vit_norm", "STABILE")) + '</span>'
      + '</div></div>';

    var presHtml = applyCluesAndHighlights(vign.presentazione_e_anamnesi || "", q.key_clues, cluesActive, slot.user_highlights, "pres");
    var eoHtml = applyCluesAndHighlights(vign.esame_obiettivo || "", q.key_clues, cluesActive, slot.user_highlights, "eo");
    var aspettoHtml = paz.aspetto_generale
      ? (cluesActive
          ? applyCluesAndHighlights(paz.aspetto_generale, q.key_clues, true, [], "")
          : renderInlineMarkdown(paz.aspetto_generale, qNoLinks))
      : "";
    var hasUserHl = Array.isArray(slot.user_highlights) && slot.user_highlights.length > 0;

    var eoMediaHtml = "";
    if (Array.isArray(q.physical_exam_media) && q.physical_exam_media.length) {
      eoMediaHtml = q.physical_exam_media.filter(function(m) { return m && typeof m === "object" && safeDataUri(m._data_uri); }).map(function(m) {
        var uri = safeDataUri(m._data_uri);
        var cap = (m.caption_neutral || T("pe_finding_fallback", "Reperto obiettivo")) + " — " + (m.source_name || "Open Access") + " (" + (m.license_name || "CC") + (revealed && m.author ? (", " + m.author) : "") + ")";
        var srcUrl = (revealed && /^https:\/\//i.test(String(m.source_page_url || ""))) ? String(m.source_page_url) : "";
        var srcLinkHtml = srcUrl
          ? (' · <a class="media-src-link" href="javascript:void(0)" data-url="' + esc(srcUrl) + '" onclick="ClinSymApp.openUrl(this.getAttribute(\'data-url\'))">' + esc(T("media_source_link", "Fonte originale")) + '</a>')
          : '';
        return '<div class="media-fig"><button type="button" class="img-zoom-btn" aria-label="' + esc(cap + ' — ' + T("click_zoom", "clicca per ingrandire")) + '" onclick="var im=this.querySelector(\'img\'); if(im) ClinSymApp.openLightbox(im.src, im.alt)"><img src="' + esc(uri) + '" alt="' + esc(cap) + '" /></button><div class="media-cap">' + esc(cap) + ' (' + esc(T("click_zoom", "clicca per ingrandire")) + ')' + srcLinkHtml + '</div></div>';
      }).join("");
    }

    var eoChips = "";
    var cPost = cleanChipLabel(paz.postura_decubito);
    var cSkin = cleanChipLabel(paz.colorito_cute);
    var cConsc = cleanChipLabel(paz.stato_coscienza);
    if (cPost || cSkin || cConsc) {
      eoChips = '<div class="eo-chips">'
        + (cPost ? ('<span class="eo-chip"><strong>' + esc(T("lbl_posture", "Decubito")) + ':</strong><span>' + renderInlineMarkdown(cPost, qNoLinks) + '</span></span>') : '')
        + (cSkin ? ('<span class="eo-chip"><strong>' + esc(T("lbl_skin", "Cute e mucose")) + ':</strong><span>' + renderInlineMarkdown(cSkin, qNoLinks) + '</span></span>') : '')
        + (cConsc ? ('<span class="eo-chip"><strong>' + esc(T("lbl_consc", "Coscienza")) + ':</strong><span>' + renderInlineMarkdown(cConsc, qNoLinks) + '</span></span>') : '')
        + '</div>';
    }

    var patSvgUri = safeDataUri(q._patient_svg_uri);
    var patCap = (paz.iniziali || T("patient_fallback", "Paziente")) + " — " + etaText + " (" + (paz.sesso || "M") + ")";
    var patientCardHtml = patSvgUri
      ? '<div class="card patient-svg-card">'
        + '<div class="patient-svg-frame" tabindex="0" role="button" aria-label="' + esc(patCap + ' — ' + T("click_zoom", "clicca per ingrandire")) + '" onclick="var im=this.querySelector(\'img\'); if(im) ClinSymApp.openLightbox(im.src, im.alt, \'portrait\');" onkeydown="if(event.key===\'Enter\'||event.key===\' \'){event.preventDefault(); var im=this.querySelector(\'img\'); if(im) ClinSymApp.openLightbox(im.src, im.alt, \'portrait\');}">'
        + '<img src="' + esc(patSvgUri) + '" alt="' + esc(patCap) + '" decoding="sync" />'
        + '<span class="patient-svg-zoom" aria-hidden="true">' + ico("zoom") + '</span>'
        + '</div></div>'
      : '';

    var clueBtnHtml = matchedClueCount === 0
      ? '<button type="button" class="pill-btn" data-focus-id="btn-key-clues" aria-pressed="false" aria-disabled="true" disabled title="' + esc(T("key_clues_empty", "Nessun indizio chiave disponibile per questo caso")) + '">' + ico("sparkles") + ' ' + esc(T("btn_key_clues", "Indizi chiave")) + '</button>'
      : '<button type="button" class="pill-btn ' + (cluesActive ? 'active' : '') + '" data-focus-id="btn-key-clues" aria-pressed="' + (cluesActive ? 'true' : 'false') + '" onclick="ClinSymApp.toggleKeyClues()">' + ico("sparkles") + ' ' + esc(T("btn_key_clues", "Indizi chiave")) + ' <span class="clue-count-badge">(' + matchedClueCount + ')</span></button>';

    var clinicalRightHtml = '<div><div class="card">'
      + '<div class="card-header"><div class="card-title">' + esc(T("card_vignette", "Anamnesi e presentazione")) + '</div>'
      + '<div style="display:flex;gap:8px;flex-wrap:wrap;">'
      + clueBtnHtml
      + '<button type="button" class="pill-btn" data-focus-id="btn-highlight" onclick="ClinSymApp.highlightSelection()">' + ico("highlight") + ' ' + esc(T("btn_highlight", "Evidenzia")) + '</button>'
      + (hasUserHl ? '<button type="button" class="pill-btn" data-focus-id="btn-clear-hl" onclick="ClinSymApp.clearHighlights()">' + ico("x") + ' ' + esc(T("btn_clear_hl", "Pulisci")) + '</button>' : '')
      + '</div></div>'
      + (highlightHint ? ('<div class="hl-notice" role="status" aria-live="polite">' + esc(highlightHint) + '</div>') : '')
      + (paz.aspetto_generale ? ('<div style="margin-bottom:7px;font-size:0.84rem;color:var(--text-muted);"><strong>' + esc(T("general_inspect", "Ispezione generale:")) + '</strong> <span data-clue-field="aspetto">' + aspettoHtml + '</span></div>') : '')
      + '<div class="vignette-text" data-hl-field="pres" data-clue-field="pres">' + presHtml + '</div>'
      + '</div>'
      + '<div class="card">'
      + '<div class="card-header"><div class="card-title">' + esc(T("card_eo", "Esame obiettivo")) + '</div></div>'
      + eoChips
      + '<div class="vignette-text" data-hl-field="eo" data-clue-field="eo">' + eoHtml + '</div>'
      + eoMediaHtml
      + '</div></div>';

    var vignetteBlock = patSvgUri
      ? ('<div class="clinical-grid">' + patientCardHtml + clinicalRightHtml + '</div>')
      : clinicalRightHtml;

    var struck = Array.isArray(slot.strikethrough) ? slot.strikethrough : [];
    var opzioni = Array.isArray(q.opzioni) ? q.opzioni.filter(function(o) { return o && typeof o === "object"; }) : [];
    var optsHtml = opzioni.map(function(opt) {
      var rawLtr = String(opt.letter || "").toUpperCase().trim();
      var ltr = VALID_LETTER_RE.test(rawLtr) ? rawLtr : "";
      if (!ltr) return "";
      var isSel = slot.selected_letter === ltr;
      var isStruck = struck.indexOf(ltr) !== -1;
      var cls = "opt-item";
      if (revealed) {
        cls += " locked";
        if (opt.corretta) cls += " reveal-correct";
        else if (isSel) cls += " reveal-wrong";
      } else {
        if (isSel) cls += " selected";
        if (isStruck) cls += " struck";
      }
      var statusBadge = "";
      if (revealed) {
        if (opt.corretta) statusBadge = '<span class="badge badge-ok-solid">' + esc(T("badge_correct", "Corretta")) + '</span>';
        else if (isSel) statusBadge = '<span class="badge badge-crit-solid">' + esc(T("badge_yours", "Tua scelta")) + '</span>';
      }
      var ctxAttr = revealed
        ? ''
        : ' tabindex="0" role="radio" aria-checked="' + (isSel ? 'true' : 'false') + '" onkeydown="if(event.target!==this)return;if(event.key===\'Enter\'){event.preventDefault();if(this.classList.contains(\'selected\')){ClinSymApp.submitAnswer();}else{ClinSymApp.selectOption(this.getAttribute(\'data-letter\'));}}else if(event.key===\' \'){event.preventDefault();ClinSymApp.selectOption(this.getAttribute(\'data-letter\'));}" oncontextmenu="event.preventDefault(); ClinSymApp.toggleStrike(this.getAttribute(\'data-letter\'))"';
      var strikeLbl = T("aria_strike_opt", "Escludi opzione") + " " + ltr;
      var strikeBtnHtml = !revealed
        ? ('<button type="button" class="strike-btn" data-letter="' + esc(ltr) + '" data-focus-id="strike-' + esc(ltr) + '" aria-label="' + esc(strikeLbl) + '" title="' + esc(strikeLbl) + '" aria-pressed="' + (isStruck ? 'true' : 'false') + '" onclick="ClinSymApp.toggleStrike(this.getAttribute(\'data-letter\'))"><span aria-hidden="true" style="text-decoration:line-through">S</span></button>')
        : '';
      return '<div class="opt-row' + (!revealed && isStruck ? ' struck' : '') + '">'
        + '<div class="' + cls + '" data-letter="' + esc(ltr) + '" data-focus-id="opt-' + esc(ltr) + '" onclick="ClinSymApp.selectOption(this.getAttribute(\'data-letter\'))"' + ctxAttr + '>'
        + '<div class="opt-letter">' + esc(ltr) + '</div>'
        + '<div class="opt-body"><div class="opt-text">' + renderInlineMarkdown(opt.testo, qNoLinks) + statusBadge + '</div>'
        + (revealed && opt.spiegazione ? ('<div class="opt-expl">' + renderMarkdown(opt.spiegazione, qExplLinks) + '</div>') : '')
        + '</div>'
        + '</div>'
        + strikeBtnHtml
        + '</div>';
    }).join("");

    var tipHtml = (!revealed && q.attending_tip && slot.show_attending_tip)
      ? '<div class="tip-box"><strong>' + esc(T("btn_tip", "Suggerimento")) + ':</strong> ' + renderInlineMarkdown(q.attending_tip, qNoLinks) + '</div>'
      : '';

    var actionRow = "";
    if (!revealed) {
      actionRow = '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:14px;flex-wrap:wrap;">'
        + '<div>'
        + (q.attending_tip && !slot.show_attending_tip
            ? '<button type="button" class="pill-btn" data-focus-id="btn-tip" onclick="ClinSymApp.revealTip()">' + ico("tip") + ' ' + esc(T("btn_tip", "Suggerimento")) + '</button>'
            : '')
        + '</div>'
        + '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        + '<button type="button" class="pill-btn" data-focus-id="btn-reveal" onclick="ClinSymApp.revealSolution()" title="' + esc(T("btn_reveal_tip")) + '">' + ico("eye") + ' ' + esc(T("btn_reveal", "Mostra soluzione")) + '</button>'
        + '<button id="btnSubmitAnswer" type="button" class="pill-btn primary" onclick="ClinSymApp.submitAnswer()" ' + (slot.selected_letter ? '' : 'disabled') + '>' + ico("check") + ' ' + esc(T("btn_submit", "Conferma risposta")) + '</button>'
        + '</div>'
        + '</div>';
    }

    var domandaTxt = q.domanda || q.domanda_ssm || "";
    var shortcutsEnabled = state.single_key_shortcuts !== false;
    var mcqCard = '<div class="card">'
      + '<div class="card-header"><div class="card-title">' + esc(T("card_mcq", "Quesito clinico")) + '</div>'
      + (shortcutsEnabled ? ('<span style="font-size:0.74rem;color:var(--text-muted);">' + esc(T("mcq_shortcuts")) + '</span>') : '') + '</div>'
      + tipHtml
      + '<div class="question-stem">' + renderInlineMarkdown(domandaTxt, qNoLinks) + '</div>'
      + '<div class="opt-list" role="radiogroup" aria-label="' + esc(T("aria_options_group", "Opzioni di risposta")) + '">' + optsHtml + '</div>'
      + '<div id="revealConfirmHint" role="status" aria-live="polite" style="font-size:0.78rem;color:var(--warn);font-weight:700;margin-top:6px;"></div>'
      + actionRow
      + '</div>';

    var nextFooterBtn = "";
    if (curIdx < slots.length - 1) {
      nextFooterBtn = '<button type="button" class="pill-btn primary" onclick="ClinSymApp.goToQuestion(' + (curIdx + 1) + ')">#' + (curIdx + 2) + ' ' + ico("right") + '</button>';
    } else if (matching === 0) {
      nextFooterBtn = '<button type="button" class="pill-btn warn-btn" onclick="ClinSymApp.toggleParams(true)">' + ico("alert") + ' ' + esc(T("btn_zero_cards", "0 carte — Modifica filtro")) + '</button>';
    } else {
      var nextCls = revealed ? "pill-btn primary" : "pill-btn";
      nextFooterBtn = '<button type="button" data-focus-id="btn-next-q-footer" class="' + nextCls + '" title="' + esc(nextDisabledTitle) + '" onclick="ClinSymApp.generateNext()" ' + (canGenNext ? '' : 'disabled') + '>' + ico("play") + ' ' + esc(T("btn_next_q", "Prossimo quesito")) + '</button>';
    }

    var footerNav = '<div class="footer-nav">'
      + '<button type="button" class="pill-btn" onclick="ClinSymApp.prevQuestion()" ' + (curIdx <= 0 ? 'disabled' : '') + '>' + ico("left") + ' ' + esc(T("btn_prev", "Precedente")) + '</button>'
      + '<div style="display:flex;gap:8px;flex-wrap:wrap;">'
      + '<button type="button" class="pill-btn" onclick="ClinSymApp.toggleParams(true)">' + ico("sliders") + ' ' + esc(T("btn_edit_params", "Parametri")) + '</button>'
      + '<button type="button" class="pill-btn" onclick="ClinSymApp.finishAndSummarize()">' + ico("flag") + ' ' + esc(T("btn_finish", "Termina sessione")) + '</button>'
      + nextFooterBtn
      + '</div></div>';

    var rawQLang = String(q.question_language || state.question_language_resolved || p.question_language || "auto").toLowerCase().slice(0, 2);
    var qLangCode = (["it", "en", "es", "fr", "de"].indexOf(rawQLang) !== -1) ? rawQLang : uiLangCode;
    var caseLangAttr = (qLangCode && qLangCode !== uiLangCode) ? (' lang="' + esc(qLangCode) + '"') : '';

    root.innerHTML = topbar + '<main class="main-wrap">'
      + paramsBlock
      + '<article class="case-article"' + caseLangAttr + '>'
      + bannerHtml
      + renderVitals(vit, etaNum)
      + vignetteBlock
      + renderReports(q.esami_effettuati, revealed, q.key_clues, cluesActive)
      + mcqCard
      + (revealed ? renderDebriefSection(slot, q) : '')
      + '</article>'
      + footerNav
      + renderLegalFooter()
      + '</main>';

    lastRenderedSlotIdx = curIdx;

    if (sameSlot) {
      var newDetEls = root.querySelectorAll("details[data-detail-key]");
      for (var nd = 0; nd < newDetEls.length; nd++) {
        if (openDetailsKeys[newDetEls[nd].getAttribute("data-detail-key")]) {
          newDetEls[nd].open = true;
        }
      }
      var newChatEl = document.getElementById("tutorChatInput");
      if (newChatEl && prevChatVal) {
        newChatEl.value = prevChatVal;
      }
      window.scrollTo(0, prevScrollY);
    }
    restoreFocusAfterRender();
    var curPill = root.querySelector(".q-pill.current");
    if (curPill && curPill.scrollIntoView) {
      try { curPill.scrollIntoView({ inline: "nearest", block: "nearest" }); } catch (e) {}
    }
  }

  window.ClinSymApp = {
    updateState: function(newState) {
      state = newState;
      highlightHint = "";
      revealKeyArm = { idx: -1, until: 0 };
      if (state.force_summary) viewSummary = true;
      if (state.collapse_params) paramsOpen = false;
      renderApp();
    },
    patchGenerationStatus: function(idx, msg) {
      if (!state || !Array.isArray(state.slots) || !state.slots[idx]) return;
      state.slots[idx].status = "generating";
      state.slots[idx].status_message = String(msg || "");
      if (viewSummary || Number(state.current_index) !== Number(idx)) return;
      var el = document.getElementById("genStatusMsg");
      if (el && Number(el.getAttribute("data-slot-index")) === Number(idx)) {
        el.textContent = String(msg || "...");
      } else {
        renderApp();
      }
    },
    patchAiStatus: function(aiStatus) {
      if (!state) return;
      state.ai_status = (aiStatus && typeof aiStatus === "object") ? aiStatus : {};
      var slots = Array.isArray(state.slots) ? state.slots : [];
      var slot = slots[Number(state.current_index || 0)] || null;
      if (!viewSummary && slot && slot.status === "ready" && !isParamsVisible()) {
        var matching = Number((state.pool_stats || {}).matching || 0);
        var aiOnline = isAiOnline();
        var canGenNext = !Boolean(state.is_generating) && matching > 0 && aiOnline;
        var nextTitle = !aiOnline
          ? T("ai_offline_tip", "Gemini API non raggiungibile")
          : (matching === 0 ? T("no_cards_tip", "Nessuna flashcard nel filtro") : T("gen_next_tip", "Genera un nuovo quesito"));
        var btnNext = document.querySelector('[data-focus-id="btn-next-q"]');
        if (btnNext && matching > 0) {
          btnNext.disabled = !canGenNext;
          btnNext.title = nextTitle;
        }
        var btnNextFooter = document.querySelector('[data-focus-id="btn-next-q-footer"]');
        if (btnNextFooter && matching > 0) {
          btnNextFooter.disabled = !canGenNext;
          btnNextFooter.title = nextTitle;
        }
        var pillNew = document.querySelector('[data-focus-id="q-pill-new"]');
        if (pillNew) {
          pillNew.disabled = !canGenNext;
          pillNew.title = nextTitle;
        }
        return;
      }
      renderApp();
    },
    patchOptionState: function(idx, selectedLetter, struckArr) {
      if (!state || !Array.isArray(state.slots) || !state.slots[idx]) return;
      var sel = selectedLetter || null;
      var list = Array.isArray(struckArr) ? struckArr : (Array.isArray(state.slots[idx].strikethrough) ? state.slots[idx].strikethrough : []);
      state.slots[idx].selected_letter = sel;
      state.slots[idx].strikethrough = list;
      if (viewSummary || Number(state.current_index) !== Number(idx)) return;
      var items = document.querySelectorAll(".opt-item[data-letter]");
      for (var i = 0; i < items.length; i++) {
        var ltr = items[i].getAttribute("data-letter");
        var isSelNow = (ltr === sel);
        var isStruckNow = (list.indexOf(ltr) !== -1);
        if (isSelNow) items[i].classList.add("selected");
        else items[i].classList.remove("selected");
        if (isStruckNow) items[i].classList.add("struck");
        else items[i].classList.remove("struck");
        if (typeof items[i].setAttribute === "function") {
          items[i].setAttribute("aria-checked", isSelNow ? "true" : "false");
        }
        var rowEl = (typeof items[i].closest === "function") ? items[i].closest(".opt-row") : null;
        if (rowEl && rowEl.classList) {
          if (isStruckNow) rowEl.classList.add("struck");
          else rowEl.classList.remove("struck");
        }
      }
      var strikeBtns = document.querySelectorAll(".strike-btn[data-letter]");
      for (var sIdx = 0; sIdx < strikeBtns.length; sIdx++) {
        var sLtr = strikeBtns[sIdx].getAttribute("data-letter");
        if (typeof strikeBtns[sIdx].setAttribute === "function") {
          strikeBtns[sIdx].setAttribute("aria-pressed", list.indexOf(sLtr) !== -1 ? "true" : "false");
        }
      }
      var btnSub = document.getElementById("btnSubmitAnswer");
      if (btnSub) btnSub.disabled = !sel;
    },
    patchSelection: function(idx, selectedLetter, struckArr) {
      this.patchOptionState(idx, selectedLetter, struckArr !== undefined ? struckArr : (state && state.slots && state.slots[idx] ? state.slots[idx].strikethrough : []));
    },
    patchStrike: function(idx, struckArr, selectedLetter) {
      var curSel = selectedLetter !== undefined ? selectedLetter : (state && state.slots && state.slots[idx] ? state.slots[idx].selected_letter : null);
      this.patchOptionState(idx, curSel, struckArr);
    },
    patchTutorChat: function(idx, turns, pendingSlots) {
      if (!state || !Array.isArray(state.slots) || !state.slots[idx]) return;
      state.slots[idx].tutor_chat = Array.isArray(turns) ? turns : [];
      state.chat_pending_slots = Array.isArray(pendingSlots) ? pendingSlots : [];
      if (viewSummary || Number(state.current_index) !== Number(idx)) return;
      var logEl = document.getElementById("tutorChatLog");
      if (!logEl) { renderApp(); return; }
      var pending = isChatPendingForSlot(idx);
      var cleanTurns = state.slots[idx].tutor_chat.filter(function(t) { return t && typeof t === "object"; });
      logEl.innerHTML = cleanTurns.map(function(t) {
        return '<div class="chat-msg user">' + esc(t.q) + '</div><div class="chat-msg ai">' + formatChatText(t.a, collectTurnAllowedUrls(t)) + '</div>';
      }).join("")
      + (pending ? '<div class="chat-msg ai"><em>' + esc(T("tutor_thinking", "Elaborazione risposta in corso...")) + '</em></div>' : '');
      var btns = document.querySelectorAll(".tutor-action-btn");
      for (var i = 0; i < btns.length; i++) btns[i].disabled = pending;
      if (logEl.lastElementChild && logEl.lastElementChild.scrollIntoView) {
        try { logEl.lastElementChild.scrollIntoView({ block: "nearest", behavior: "smooth" }); } catch (e) {}
      }
    },
    cancelGeneration: function() {
      sendCmd("cancel_generation");
    },
    toggleParams: function(forceVal) {
      if (viewSummary && forceVal === undefined) {
        viewSummary = false;
        paramsOpen = true;
      } else {
        var cur = isParamsVisible();
        paramsOpen = (forceVal === undefined) ? !cur : Boolean(forceVal);
        if (paramsOpen) viewSummary = false;
      }
      renderApp();
      if (paramsOpen) window.scrollTo({ top: 0, behavior: "smooth" });
    },
    updateParam: function(key, val) {
      var patch = {};
      patch[key] = val;
      sendCmd("update_params", patch);
    },
    reprobeAi: function() { sendCmd("reprobe_ai"); },
    generateNext: function() {
      if (!state || state.is_generating || !isAiOnline() || !((state.pool_stats || {}).matching > 0)) return;
      viewSummary = false;
      paramsOpen = false;
      sendCmd("generate_next");
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
    goToQuestion: function(idx) {
      viewSummary = false;
      highlightHint = "";
      revealKeyArm = { idx: -1, until: 0 };
      sendCmd("goto", { index: idx });
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
    prevQuestion: function() {
      if (state && state.current_index > 0) this.goToQuestion(state.current_index - 1);
    },
    selectOption: function(ltr) {
      if (!state || !VALID_LETTER_RE.test(String(ltr || ""))) return;
      var slot = (state.slots || [])[state.current_index];
      if (!slot || slot.submitted) return;
      revealKeyArm = { idx: -1, until: 0 };
      sendCmd("select_option", { index: state.current_index, letter: ltr });
    },
    toggleStrike: function(ltr) {
      if (!state || !VALID_LETTER_RE.test(String(ltr || ""))) return;
      var slot = (state.slots || [])[state.current_index];
      if (!slot || slot.submitted) return;
      sendCmd("toggle_strike", { index: state.current_index, letter: ltr });
    },
    submitAnswer: function() {
      if (!state) return;
      revealKeyArm = { idx: -1, until: 0 };
      sendCmd("submit_answer", { index: state.current_index });
    },
    revealSolution: function() {
      if (!state) return;
      var slot = (state.slots || [])[state.current_index];
      if (!slot || slot.submitted) return;
      revealKeyArm = { idx: -1, until: 0 };
      sendCmd("reveal_solution", { index: state.current_index });
    },
    patchKeyClues: function(idx, showKeyClues) {
      if (!state || !Array.isArray(state.slots) || !state.slots[idx]) return;
      var slot = state.slots[idx];
      var q = slot.question;
      var wantShow = Boolean(showKeyClues);
      slot.show_key_clues = wantShow;
      if (viewSummary || Number(state.current_index) !== Number(idx) || !q) return;
      var matchedCount = countMatchedKeyClues(q);
      var active = Boolean(wantShow && matchedCount > 0);
      var btn = document.querySelector('[data-focus-id="btn-key-clues"]');
      if (btn) {
        if (active) btn.classList.add("active");
        else btn.classList.remove("active");
        if (typeof btn.setAttribute === "function") btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
      var paz = (q.paziente && typeof q.paziente === "object") ? q.paziente : {};
      var vign = (q.vignetta_clinica && typeof q.vignetta_clinica === "object") ? q.vignetta_clinica : {};
      var clues = Array.isArray(q.key_clues) ? q.key_clues : [];
      var qNoLinks = { allowLinks: false };
      var patchOne = function(sel, rawTxt, userHl, fld) {
        var el = document.querySelector(sel);
        if (!el) return false;
        el.innerHTML = applyCluesAndHighlights(rawTxt || "", clues, active, userHl || [], fld || "");
        return true;
      };
      var okPres = patchOne('[data-clue-field="pres"]', vign.presentazione_e_anamnesi || "", slot.user_highlights, "pres");
      var okEo = patchOne('[data-clue-field="eo"]', vign.esame_obiettivo || "", slot.user_highlights, "eo");
      if (!okPres || !okEo) {
        renderApp();
        return;
      }
      if (paz.motivo_ingresso) {
        var motEl = document.querySelector('[data-clue-field="motivo"]');
        if (motEl) motEl.innerHTML = active ? applyCluesAndHighlights(paz.motivo_ingresso, clues, true, [], "") : renderInlineMarkdown(paz.motivo_ingresso, qNoLinks);
      }
      if (paz.aspetto_generale) {
        var aspEl = document.querySelector('[data-clue-field="aspetto"]');
        if (aspEl) aspEl.innerHTML = active ? applyCluesAndHighlights(paz.aspetto_generale, clues, true, [], "") : renderInlineMarkdown(paz.aspetto_generale, qNoLinks);
      }
      var prepared = prepareVisibleReports(q.esami_effettuati);
      for (var pi = 0; pi < prepared.length; pi++) {
        var entry = prepared[pi];
        if (entry.descTrim) {
          var dEl = document.querySelector('[data-clue-field="report-desc-' + pi + '"]');
          if (dEl) dEl.innerHTML = active ? applyCluesAndHighlights(entry.descTrim, clues, true, [], "") : renderInlineMarkdown(entry.descTrim, qNoLinks);
        }
        if (resolveReportCat(entry.rep) === "imaging" && entry.signs.length) {
          for (var si = 0; si < entry.signs.length; si++) {
            var sEl = document.querySelector('[data-clue-field="imaging-sign-' + pi + '-' + si + '"]');
            if (sEl) sEl.innerHTML = active ? applyCluesAndHighlights(entry.signs[si], clues, true, [], "") : renderInlineMarkdown(entry.signs[si], qNoLinks);
          }
        }
      }
    },
    toggleKeyClues: function() {
      if (!state) return;
      var slot = (state.slots || [])[state.current_index];
      if (!slot || !slot.question || countMatchedKeyClues(slot.question) === 0) return;
      sendCmd("toggle_key_clues", { index: state.current_index });
    },
    revealTip: function() {
      if (!state) return;
      sendCmd("reveal_tip", { index: state.current_index });
    },
    highlightSelection: function() {
      if (!state || !window.getSelection) return;
      var selObj = window.getSelection();
      if (!selObj || selObj.rangeCount === 0) {
        highlightHint = T("hl_hint_msg", "Seleziona prima almeno 3 caratteri nel testo della vignetta.");
        renderApp();
        return;
      }
      var range = selObj.getRangeAt(0);
      var sel = String(selObj || "").trim();
      var startNode = range.startContainer;
      var endNode = range.endContainer;
      var startEl = startNode ? (startNode.nodeType === 1 ? startNode : startNode.parentElement) : null;
      var endEl = endNode ? (endNode.nodeType === 1 ? endNode : endNode.parentElement) : null;
      var vignStart = startEl && startEl.closest ? startEl.closest(".vignette-text[data-hl-field]") : null;
      var vignEnd = endEl && endEl.closest ? endEl.closest(".vignette-text[data-hl-field]") : null;
      if (sel.length < 3 || !vignStart || vignStart !== vignEnd) {
        highlightHint = T("hl_hint_msg", "Seleziona prima almeno 3 caratteri nel testo della vignetta.");
        renderApp();
        return;
      }
      var fieldName = vignStart.getAttribute("data-hl-field") || "pres";
      var preRange = document.createRange();
      preRange.selectNodeContents(vignStart);
      preRange.setEnd(range.startContainer, range.startOffset);
      var rawStart = preRange.toString().length;
      var rawSelected = range.toString();
      var leadWs = rawSelected.length - rawSelected.replace(/^\s+/, "").length;
      var trailWs = rawSelected.length - rawSelected.replace(/\s+$/, "").length;
      var startOff = rawStart + leadWs;
      var endOff = rawStart + rawSelected.length - trailWs;
      if (endOff - startOff < 3) {
        highlightHint = T("hl_hint_msg", "Seleziona prima almeno 3 caratteri nel testo della vignetta.");
        renderApp();
        return;
      }
      highlightHint = "";
      sendCmd("add_highlight", {
        index: state.current_index,
        field: fieldName,
        start: startOff,
        end: endOff,
        text: sel.slice(0, 160)
      });
      try { selObj.removeAllRanges(); } catch (e) {}
    },
    clearHighlights: function() {
      if (!state) return;
      highlightHint = "";
      sendCmd("clear_highlights", { index: state.current_index });
    },
    discardErrorSlot: function(idx) { sendCmd("discard_error_slot", { index: idx }); },
    toggleSummary: function(forceVal) {
      viewSummary = (forceVal === undefined) ? !viewSummary : Boolean(forceVal);
      renderApp();
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
    finishAndSummarize: function() { sendCmd("finish_session"); },
    retryQuestion: function(idx) {
      if (state && state.is_generating) return;
      sendCmd("retry_question", { index: idx });
    },
    openSettings: function() { sendCmd("open_settings"); },
    openSources: function() { sendCmd("open_sources"); },
    openUrl: function(url) { sendCmd("open_url", { url: url }); },
    openCardInBrowser: function(nid) { sendCmd("open_card_browser", { nid: nid }); },
    openMissedInBrowser: function() { sendCmd("open_missed_browser"); },
    askTutor: function(text) {
      if (!text || !state || isChatPendingForSlot(state.current_index)) return;
      sendCmd("tutor_chat", { index: state.current_index, message: text });
    },
    askTutorFromInput: function() {
      if (!state || isChatPendingForSlot(state.current_index)) return;
      var inp = document.getElementById("tutorChatInput");
      if (!inp) return;
      var val = inp.value.trim();
      if (!val) return;
      inp.value = "";
      this.askTutor(val);
    },
    openLightbox: function(src, cap, svgMode) {
      var cleanSrc = safeDataUri(src);
      if (!cleanSrc) return;
      var lb = document.getElementById("imgLightbox");
      var img = document.getElementById("lightboxImg");
      var cp = document.getElementById("lightboxCap");
      var appEl = document.getElementById("app");
      if (lb && img) {
        this._lastLightboxTrigger = document.activeElement;
        var trg = this._lastLightboxTrigger;
        this._lastLightboxFocusId = (trg && typeof trg.getAttribute === "function" && trg.getAttribute("data-focus-id")) || (trg && trg.id) || "";
        img.classList.remove("is-svg", "is-svg-wide");
        if (/^data:image\/svg\+xml;/i.test(cleanSrc)) {
          img.classList.add(svgMode === "wide" ? "is-svg-wide" : "is-svg");
        }
        img.src = cleanSrc;
        img.alt = cap || "";
        if (cp) cp.textContent = cap || "";
        if (appEl) {
          appEl.inert = true;
          if (typeof appEl.setAttribute === "function") appEl.setAttribute("aria-hidden", "true");
        }
        document.body.style.overflow = "hidden";
        lb.classList.add("open");
        var closeBtn = lb.querySelector(".lightbox-close");
        if (closeBtn && typeof closeBtn.focus === "function") {
          try { closeBtn.focus(); } catch (e) {}
        }
      }
    },
    closeLightbox: function() {
      var lb = document.getElementById("imgLightbox");
      var img = document.getElementById("lightboxImg");
      var appEl = document.getElementById("app");
      if (lb) lb.classList.remove("open");
      if (appEl) {
        appEl.inert = false;
        if (typeof appEl.removeAttribute === "function") appEl.removeAttribute("aria-hidden");
      }
      if (img) {
        img.classList.remove("is-svg", "is-svg-wide");
        img.removeAttribute("src");
        img.alt = "";
      }
      document.body.style.overflow = "";
      var prev = this._lastLightboxTrigger;
      var prevFid = this._lastLightboxFocusId || "";
      this._lastLightboxTrigger = null;
      this._lastLightboxFocusId = "";
      if (prev && typeof prev.focus === "function" && (!document.contains || document.contains(prev))) {
        try { prev.focus(); } catch (e) {}
      } else if (prevFid && document.querySelector) {
        var fallbackEl = document.querySelector('[data-focus-id="' + prevFid.replace(/["\\]/g, "") + '"]') || (document.getElementById ? document.getElementById(prevFid) : null);
        if (fallbackEl && typeof fallbackEl.focus === "function") {
          try { fallbackEl.focus(); } catch (e) {}
        }
      }
    },
    notifyReady: function() {
      var tries = 0;
      function _ping() {
        if (typeof pycmd === "function") {
          pycmd("web_ready");
        } else if (tries < 25) {
          tries += 1;
          setTimeout(_ping, 120);
        }
      }
      _ping();
    }
  };

  document.addEventListener("keydown", function(ev) {
    if (ev.metaKey || ev.ctrlKey || ev.altKey || ev.isComposing) return;

    var lb = document.getElementById("imgLightbox");
    if (lb && lb.classList.contains("open")) {
      if (ev.key === "Escape") { ev.preventDefault(); ClinSymApp.closeLightbox(); }
      else if (ev.key === "Tab") {
        ev.preventDefault();
        var focusables = lb.querySelectorAll
          ? lb.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')
          : [];
        if (focusables && focusables.length > 0) {
          var firstEl = focusables[0];
          var lastEl = focusables[focusables.length - 1];
          var curActive = document.activeElement;
          if (focusables.length === 1) {
            if (typeof firstEl.focus === "function") firstEl.focus();
          } else if (ev.shiftKey) {
            if (curActive === firstEl) { if (typeof lastEl.focus === "function") lastEl.focus(); }
            else {
              var idxPrev = Array.prototype.indexOf.call(focusables, curActive);
              var targetPrev = idxPrev > 0 ? focusables[idxPrev - 1] : lastEl;
              if (targetPrev && typeof targetPrev.focus === "function") targetPrev.focus();
            }
          } else {
            if (curActive === lastEl) { if (typeof firstEl.focus === "function") firstEl.focus(); }
            else {
              var idxNext = Array.prototype.indexOf.call(focusables, curActive);
              var targetNext = (idxNext >= 0 && idxNext + 1 < focusables.length) ? focusables[idxNext + 1] : firstEl;
              if (targetNext && typeof targetNext.focus === "function") targetNext.focus();
            }
          }
        }
      }
      return;
    }

    var tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select" || (ev.target && ev.target.isContentEditable)) return;

    if (ev.key === "Escape") {
      if (state && Array.isArray(state.slots) && state.slots.length > 0 && isParamsVisible()) {
        ev.preventDefault();
        ClinSymApp.toggleParams(false);
      }
      return;
    }
    if (!state) return;

    var k = ev.key.toLowerCase();
    var singleKeyOn = state.single_key_shortcuts !== false;
    if (k === "p") {
      if (!singleKeyOn) return;
      ClinSymApp.toggleParams();
      return;
    }
    if (viewSummary) return;

    var slots = Array.isArray(state.slots) ? state.slots : [];
    var hasSelTxt = window.getSelection && String(window.getSelection() || "").length > 0;
    if (!hasSelTxt && tag !== "summary") {
      if (ev.key === "ArrowLeft") { ClinSymApp.prevQuestion(); return; }
      if (ev.key === "ArrowRight") {
        if (state.current_index < slots.length - 1) ClinSymApp.goToQuestion(state.current_index + 1);
        return;
      }
    }

    var slot = slots[state.current_index];
    if (!slot || slot.status !== "ready") return;

    if (ev.key === "Enter") {
      if (ev.target && ev.target.closest && ev.target.closest("button, a, summary, [role='button'], [role='radio']")) {
        return;
      }
      if (!slot.submitted && slot.selected_letter) {
        ClinSymApp.submitAnswer();
      }
      return;
    }
    if (!singleKeyOn) return;

    var numMap = { "1": "A", "2": "B", "3": "C", "4": "D", "5": "E" };
    if (numMap[k] && !slot.submitted) { ClinSymApp.selectOption(numMap[k]); return; }
    if ((k === "a" || k === "b" || k === "c" || k === "d" || k === "e") && !slot.submitted) {
      ClinSymApp.selectOption(k.toUpperCase());
      return;
    }
    if (k === "k") { ClinSymApp.toggleKeyClues(); return; }
    if (k === "h" && !slot.submitted) { ClinSymApp.revealTip(); return; }
    if (k === "v" && !slot.submitted) {
      var nowMs = Date.now();
      var hintEl = document.getElementById("revealConfirmHint");
      if (revealKeyArm.idx === state.current_index && nowMs <= revealKeyArm.until) {
        revealKeyArm = { idx: -1, until: 0 };
        if (hintEl) hintEl.textContent = "";
        ClinSymApp.revealSolution();
      } else {
        revealKeyArm = { idx: state.current_index, until: nowMs + 3000 };
        if (hintEl) hintEl.textContent = T("reveal_confirm_hint", "Premi di nuovo V entro 3 s per mostrare la soluzione.");
      }
      return;
    }
  });
})();
</script>
"""

QBANK_SCRIPT_JS = QBANK_SCRIPT_JS.replace(
    "__VITAL_THRESHOLDS_JSON__",
    encode_safe_js_json(VITAL_THRESHOLDS),
).replace(
    "__PEDIATRIC_VITAL_THRESHOLDS_JSON__",
    encode_safe_js_json(
        [{"max_age": max_age, "thresholds": band} for max_age, band in PEDIATRIC_VITAL_THRESHOLDS]
    ),
)


def build_initial_qbank_bootstrap_js(initial_state: dict[str, Any]) -> str:
    payload = encode_safe_js_json(initial_state)
    return (
        "<script>"
        "(function(){"
        f"var _init = {payload};"
        "function _boot(){ if (window.ClinSymApp) { window.ClinSymApp.updateState(_init); window.ClinSymApp.notifyReady(); } }"
        "if (document.readyState === 'loading') { window.addEventListener('DOMContentLoaded', _boot); } else { _boot(); }"
        "})();"
        "</script>"
    )
