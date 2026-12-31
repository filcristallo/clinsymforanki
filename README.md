# ClinSym for Anki

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Anki 2.1.50+](https://img.shields.io/badge/Anki-2.1.50%2B-00A896.svg)](https://apps.ankiweb.net/)
[![Platform: macOS | Windows | Linux](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-555555.svg)](#installation)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20External-2E8B57.svg)](#installation)
[![Buy Me a Coffee](https://img.shields.io/badge/Support-Buy%20Me%20a%20Coffee-FFDD00?logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/filippocristallo)

**ClinSym for Anki** is a free, open-source add-on for **Anki Desktop** (macOS, Windows, Linux — PyQt6 & PyQt5) that turns your selected medical flashcards into an **interactive clinical Qbank** with realistic patient vignettes, vital signs, procedural patient illustrations, lab/ABG panels, Open-Access medical imaging, grounded guideline references, and an in-case AI Tutor.

<p align="center">
  <img src="docs/screenshots/clinical_vignette.png" alt="ClinSym for Anki — Clinical vignette with multiparameter vitals monitor, procedural patient SVG, history and physical exam" width="100%" />
</p>

---

## Key Features

- **On-Demand Vignettes from Your Own Flashcards**: Select any cards in the Anki **Browse** window (including across multiple decks) or right-click a deck or tag in the Browser sidebar. ClinSym generates **clinical multiple-choice questions (`A–E`) one at a time**, allowing you to change filters, difficulty, question type, or language between questions.
- **Google Gemini + Native Google Search Grounding**: Supports **Google Gemini** models (`gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-2.5-flash-lite`, Gemini 3.x) with **Structured Outputs**, **Thinking Mode & Thinking Level**, and native Google Search Grounding to verify clinical guidelines (`SNLG-ISS / AIFA / ESC / ERS`, `NICE`, `CDC / AHA / IDSA`, `WHO`) with real clickable references — no web scraping.
- **Zero-Dependency Local RAG Engine (SQLite FTS5 + Embeddings)**: Index your own medical textbooks, lecture notes, and guidelines (`PDF`, `DOCX`, `MD`, `TXT`) locally using persistent SQLite FTS5 BM25 + Gemini semantic embeddings combined with Reciprocal Rank Fusion (RRF).
- **Rich Clinical Case Presentation**:
  - Multiparameter vital signs monitor (`BP`, `HR`, `SpO₂`, `RR`, `Temp`, `GCS`) with stability status.
  - Procedural vector patient illustration adapted to clinical posture, care setting, demographics, clinical signs, oxygen therapy, and bedside monitoring.
  - Case-relevant lab panels with reference ranges, multilingual **Arterial Blood Gas (ABG / EGA)** visual range charts, and anti-spoiler **Open-Access clinical imaging** (Wikimedia Commons, Wikipedia & NIH/NLM Open-i) with automatic **dual-view pairing** (e.g., PA/AP + lateral chest X-rays) and full Creative Commons attribution.
- **Full Study Control**:
  - Card state filters (`All`, `Lapsed only`, `New & learning`, `Review / mature`) paired with an independent **`Exclude suspended cards`** toggle (enabled by default).
  - **5 full languages** (`English`, `Italiano`, `Español`, `Français`, `Deutsch`) with separate UI language and live-switchable question language.
  - Text highlighting, option strike-out, keyboard shortcuts, direct **`Show solution` (`V`)** without forcing a guess, detailed `A–E` differential explanations, and an in-case **AI Tutor chat** with Markdown and offline LaTeX math/chemistry rendering.
  - Automatic **Light & Dark themes** synced with Anki + **4 UI scale presets** (`90%`, `100%`, `115%`, `130%`).
- **Non-Destructive & Isolated**: ClinSym **never modifies your Anki collection** (no auto-created decks, tags, or card edits) and never monkey-patches Anki's main window, toolbar, or global stylesheet. Only the last 10 sessions are stored locally in `user_files/`.

---

## Installation

### Option 1 — AnkiWeb (Recommended)
1. In Anki Desktop, open **Tools → Add-ons → Get Add-ons...**
2. Enter the ClinSym for Anki code from [AnkiWeb](https://ankiweb.net/shared/info/665532096) and click **OK**.
3. Restart Anki.

### Option 2 — Manual Install (`.ankiaddon`)
1. Download `ClinSym_for_Anki.ankiaddon` from the [GitHub Releases](https://github.com/filcristallo/clinsymforanki/releases) page.
2. Double-click the file (or open **Tools → Add-ons → Install from file...** in Anki).
3. Restart Anki.

### Quick Setup
1. Open **Tools → ClinSym → ClinSym Settings...**.
2. Paste your **Google Gemini API Key** (you can get one from [Google AI Studio](https://aistudio.google.com/apikey)), click **Verify**, choose your preferred Gemini model, and save.
3. Open **Browse**, select any cards (or right-click a deck/tag), and click **ClinSym** (or press `Cmd+Shift+K` on macOS / `Ctrl+Shift+K` on Windows & Linux).

> **Zero external dependencies**: runs out of the box on Anki 2.1.50+ (macOS, Windows, Linux).

---

## Privacy & Data Handling

- ClinSym for Anki runs **no developer servers** and collects **zero analytics or telemetry**.
- Your Google Gemini API key is stored **locally only** in `user_files/settings.json` (private `0600` permissions on POSIX systems, excluded from `meta.json` and preserved across AnkiWeb updates).
- **Local RAG document indexing**: when a Google Gemini API key is configured, uploading or indexing a local RAG document (`PDF`, `DOCX`, `MD`, `TXT`) immediately sends the **full extracted text** of that document (and retroactively upgrades previously offline-indexed documents when re-indexed with a key configured) directly from your computer to the **Google Gemini Embeddings API** (`gemini-embedding-001` on `generativelanguage.googleapis.com`) to compute semantic search vectors.
- **Question generation & AI Tutor**: when generating questions or chatting with the AI Tutor, the text of your selected flashcards, relevant excerpts retrieved from your enabled local RAG documents, and your chat messages are sent directly from your computer to the **Google Gemini API** (`generativelanguage.googleapis.com`) under Google's API terms.
- **Google AI Studio free vs. paid API keys & patient privacy**: under Google's Gemini API terms, requests made with a **free-tier** API key may be used by Google to improve its products, whereas **paid (billing-enabled)** API keys follow Google's paid data-handling terms. **Never upload documents or select flashcards containing real patient-identifying data (PHI/PII).**
- When Open-Access clinical imaging is enabled, anonymous clinical search queries (containing no personal data or raw flashcard text) are sent to **Wikimedia Commons**, **Wikipedia**, and **NIH/NLM Open-i**.

---

## Medical & Educational Disclaimer

ClinSym for Anki is intended **strictly for medical education, self-assessment, and exam preparation**. All clinical vignettes, laboratory panels, differential discussions, and AI Tutor responses are generated by artificial intelligence and **do not constitute medical advice, clinical diagnosis, or treatment recommendations**. Never use this software to make clinical decisions for real patients.

---

## Open-Access Media & Attributions

Clinical photographs, ECGs, and radiology images displayed in cases are retrieved dynamically from **Wikimedia Commons**, **Wikipedia**, and **NIH/NLM Open-i** under free commercial-safe licenses (Public Domain, CC0, CC BY, CC BY-SA) and include source, license, author attribution, and clickable links to the original source pages.

---

## Development & Testing

```bash
# Run the automated unit & regression test suite (optional: Node.js for JS SPA tests)
python3 -W always -m unittest discover -s tests -v

# Build the clean .ankiaddon package
python3 scripts/build_addon.py
```

Bug reports, platform testing (Windows/Linux), and pull requests are welcome at [github.com/filcristallo/clinsymforanki](https://github.com/filcristallo/clinsymforanki).

---

## Support the Project

ClinSym for Anki is 100% free and open source with no paywalls. If it saves you time or helps you prepare for your medical exams, you can support ongoing development by buying me a coffee:

- **Buy Me a Coffee**: [buymeacoffee.com/filippocristallo](https://buymeacoffee.com/filippocristallo)
- **GitHub Repository & Issues**: [github.com/filcristallo/clinsymforanki](https://github.com/filcristallo/clinsymforanki)

---

## License

Released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE) for details.

---

## Screenshots

### Arterial Blood Gas (ABG) Chart & Structured Lab Report
<p align="center">
  <img src="docs/screenshots/abg_workup.png" alt="ClinSym for Anki — Arterial Blood Gas (ABG) visual range chart and structured lab report" width="100%" />
</p>

### Interactive Clinical Question (A–E)
<p align="center">
  <img src="docs/screenshots/clinical_question.png" alt="ClinSym for Anki — Interactive multiple-choice clinical question with strike-out, clinical hint, keyboard shortcuts, and direct show solution" width="100%" />
</p>

### Clinical Discussion & Source Flashcards
<p align="center">
  <img src="docs/screenshots/clinical_discussion.png" alt="ClinSym for Anki — Key takeaway, diagnostic and therapeutic synthesis, and direct links to source Anki flashcards" width="100%" />
</p>

### Grounded Clinical References
<p align="center">
  <img src="docs/screenshots/clinical_references.png" alt="ClinSym for Anki — Real clickable clinical guideline references verified via Google Web Search" width="100%" />
</p>

### In-Case Clinical AI Tutor
<p align="center">
  <img src="docs/screenshots/clinical_tutor.png" alt="ClinSym for Anki — In-case Clinical AI Tutor discussion with structured nested Markdown" width="100%" />
</p>
