# ClinSym for Anki

**ClinSym for Anki** è un add-on gratuito e open source per **Anki Desktop** (macOS, Windows, Linux — PyQt6 e PyQt5) che trasforma le tue flashcard mediche in un **Qbank clinico interattivo** con casi clinici realistici, parametri vitali, illustrazione procedurale del paziente, referti integrati, immagini cliniche Open Access e Tutor AI.

---

## Funzionalità principali

- **Generazione on-demand dalle tue flashcard**: seleziona qualsiasi insieme di carte nella finestra **Sfoglia (Browse)** (anche da più mazzi) oppure clicca con il tasto destro su un mazzo o tag nella barra laterale. ClinSym genera **quesiti clinici a risposta multipla (`A–E`) uno alla volta**, consentendoti di modificare i parametri tra una domanda e l'altra.
- **Motore AI Google Gemini + Google Search Grounding nativo**: supporta i modelli **Google Gemini** (`gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-2.5-flash-lite`, Gemini 3.x) con **Structured Outputs**, **Thinking Mode & Thinking Level** e verifica live delle linee guida cliniche ufficiali (`SNLG-ISS / AIFA / ESC / ERS`, `NICE`, `CDC / AHA / IDSA`, `WHO`) tramite ricerca web nativa con fonti cliccabili verificate.
- **Motore RAG locale (SQLite FTS5 + Embeddings Gemini con RRF)**: indicizza localmente libri, sbobine e dispense in `PDF`, `DOCX`, `MD` e `TXT` senza alcuna dipendenza esterna.
- **Presentazione clinica completa**:
  - Monitor multiparametrico dei parametri vitali (`PA`, `FC`, `SpO₂`, `FR`, `TC`, `GCS`).
  - Illustrazione vettoriale SVG clinica del paziente adattata a postura, reparto, segni obiettivi, fototipo e dispositivi di monitoraggio/ossigenoterapia.
  - Valori di laboratorio pertinenti al caso integrati nei referti, **pannello grafico EGA** multilingua e **immagini mediche reali Open Access** (Wikimedia Commons / NIH Open-i) anti-spoiler con supporto a **doppie proiezioni complementari** (es. RX torace PA/AP + latero-laterale) e attribuzione completa Creative Commons.
- **Controllo totale dei parametri e dello studio**:
  - **Filtro stato carte** (`Tutte`, `Solo errori di ripasso`, `Nuove e in studio`, `In ripasso / mature`) combinabile con il **filtro indipendente `Escludi carte sospese`** (attivo di default).
  - **5 lingue complete** (`Italiano`, `English`, `Español`, `Français`, `Deutsch`) con lingua interfaccia separata dalla lingua dei quesiti.
  - **Consultazione diretta della soluzione** (`Mostra soluzione` / `V`) senza obbligo di risposta, spiegazioni differenziali `A–E`, evidenziazione del testo, strike-out delle opzioni e **Chat con il Tutor AI** con supporto Markdown e formule LaTeX offline.
  - **Temi Light/Dark** sincronizzati con Anki + **4 livelli di scala interfaccia** (`90%`, `100%`, `115%`, `130%`).
  - **Zero modifiche alla tua collezione Anki**: non crea tag, mazzi o carte; conserva automaticamente solo le ultime 10 sessioni in `user_files/`.

---

## Installazione

1. Scarica **`ClinSym_for_Anki.ankiaddon`** (o installa da AnkiWeb).
2. In Anki fai doppio clic sul file oppure vai su **Strumenti → Componenti aggiuntivi → Installa da file...**.
3. Riavvia Anki.
4. Apri **Strumenti → ClinSym → Impostazioni**, inserisci la tua **Google Gemini API Key**, clicca **Verifica** e salva.

> **Zero dipendenze esterne**: pronto all'uso su macOS, Windows e Linux (Anki 2.1.50+).

---

## Privacy e gestione dei dati

- ClinSym for Anki **non utilizza alcun server dello sviluppatore e non raccoglie telemetria**.
- La tua chiave Google Gemini è salvata esclusivamente in locale (`user_files/settings.json`, permessi `0600`).
- Durante la generazione dei quesiti o l'uso del Tutor AI, il testo delle flashcard selezionate, gli estratti pertinenti dei documenti locali RAG e i messaggi della chat vengono inviati direttamente dal tuo computer alle **API Google Gemini** (`generativelanguage.googleapis.com`) secondo i termini del servizio Google.
- Se l'opzione immagini Open Access è attiva, vengono eseguite query cliniche anonime (senza dati personali né contenuti di flashcard) verso **Wikimedia Commons**, **Wikipedia** e **NIH/NLM Open-i**.

---

## Disclaimer medico

ClinSym for Anki è progettato **esclusivamente per uso didattico, auto-valutazione e preparazione esami in ambito medico**. Tutti i casi clinici, i referti, le spiegazioni e le risposte del Tutor AI sono generati tramite intelligenza artificiale e **non costituiscono consulenza medica, diagnosi clinica né indicazione terapeutica**. Non utilizzare questo software per decisioni cliniche su pazienti reali.

---

## Supporta il progetto

ClinSym for Anki è gratuito e open source. Se ti sta aiutando nello studio e nella preparazione degli esami, puoi sostenerne lo sviluppo offrendomi un caffè:

- **Buy Me a Coffee**: https://buymeacoffee.com/filippocristallo
- **Codice sorgente e segnalazioni bug (GitHub)**: https://github.com/filcristallo/clinsymforanki

---

## Licenza

Distribuito sotto licenza **GNU Affero General Public License v3.0 (AGPL-3.0-or-later)**. Consulta il file [LICENSE](LICENSE) per i dettagli.  
Le immagini cliniche Open Access visualizzate durante i casi provengono da Wikimedia Commons e NIH/NLM Open-i sotto licenze libere (Public Domain, CC0, CC BY, CC BY-SA) con attribuzione, autore e link alla fonte originale.
