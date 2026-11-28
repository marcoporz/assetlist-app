# AssetList — Lista della Spesa per Video Production

> **Trascina un file audio/video → Ottieni una lista precisa di tutti gli asset (clip, immagini, loghi, PNG, SFX, music) che ti servono per montare il video.**

![AssetList Main Window](resources/screenshot-main.png)

*Finestra principale: drag & drop zona sinistra, tab risultati a destra con lista asset filtratile*

---

## 🎯 Cosa fa

## 🎯 Cosa fa

| Input | Output |
|-------|--------|
| Qualsiasi file audio/video (anche 60+ min) | `assetlist.json` (dati completi) |
| | `assetlist.md` (tabella leggibile con checkbox) |
| | `assetlist.csv` (per downloader bulk / script) |

**Analizza il contenuto** (tramite Whisper + LLM locale o API) e per ogni segmento del discorso ti dice:
- **Cosa mostrare** (descrizione precisa, non generica)
- **Che tipo di asset** (clip, immagine, logo, PNG, SFX, musica, footage)
- **Dove trovarlo** (Pexels, Pixabay, screen-record, self-record, AI generate, ecc.)
- **Priorità** (high/medium/low)
- **Durata stimata**
- **Stato** (hai già / manca / descrizione incompleta)

## 🚀 Installazione

### Requisiti
- **Python 3.10+**
- **ffmpeg** (deve essere nel PATH)
- **Ollama** (opzionale, per LLM locale) — `ollama pull llama3.1:8b`

### Installazione rapida

```bash
# 1. Clona / entra nella cartella
cd /Users/marcokat/Desktop/AI\ projects/assetlist-app

# 2. Crea virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. Installa dipendenze
pip install -r requirements.txt

# 4. (Opzionale) Modello Whisper più veloce su GPU
pip install "faster-whisper[cuda]"

# 5. (Opzionale) Ollama per LLM locale gratuito
# https://ollama.ai → ollama pull llama3.1:8b
```

### ffmpeg (necessario)
```bash
# macOS
brew install ffmpeg

# Linux (Ubuntu/Debian)
sudo apt install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg
# oppure Scarica da https://ffmpeg.org/download.html e aggiungi al PATH
```

## ▶️ Utilizzo

### GUI (consigliato)

![AssetList Asset List Tab](resources/screenshot-assets.png)

*Tab "Lista Asset": tabella con filtri per tipo, stato, ricerca; color coding verde/rosso/giallo*
```bash
source .venv/bin/activate
python run.py
```
1. Trascina il file audio/video nella zona centrale
2. (Opzionale) Clicca **⚙️ Impostazioni** per cambiare modello Whisper, LLM, cartella output
3. Clicca **🔍 Analizza e Genera Lista**
4. Aspetta il completamento (barra di progresso + log)
5. Risultati in 3 tab: **Lista Asset** (tabella filtratile), **Markdown**, **Log**
6. Clicca **📂 Apri Cartella Output** per vedere i file generati

### CLI (per automazione)
```bash
# Basic
python -m src.cli analyze mio_video.mp4

# Con opzioni
python -m src.cli analyze video.mp4 \
  --whisper-model medium \
  --llm-engine ollama \
  --ollama-model llama3.1:8b \
  --output-dir ./projects \
  --project-name mio-progetto
```

## 📁 Struttura Output

```
projects/
└── mio-video/
    ├── assetlist.json      # Dati completi (per script/integrazioni)
    ├── assetlist.md        # Tabella markdown con checkbox ✅/☐
    └── assetlist.csv       # Per downloader bulk / Excel
```

### Esempio `assetlist.md`

```markdown
# Asset List: mio-video
**Source:** `raw_recording.mp4`  
**Duration:** 142.3s  
**Language:** it  

## Summary
- **Total assets:** 12
- ✅ **Have:** 3
- 🔴 **Need:** 9

## Assets
| ✅ | ID | Tipo | Ruolo | Priorità | Stato | Descrizione | Parole chiave | Durata | Fonti | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| ☑️ | seg_001_a00 | clip | broll | high | ✅ Hai | Terminal che mostra 'git push' e workflow GitHub Actions | terminal, github actions, ci pipeline | 4.0s | screen-record, pexels | Registrare proprio schermo |
| ☐ | seg_001_a01 | logo | overlay | medium | 🔴 Serve | Logo GitHub Actions ufficiale (bianco su blu) | github actions logo, svg | 8.4s | pexels, self-create | Scaricare da github.com/logos |
```

## ⚙️ Configurazione

### Impostazioni GUI (⚙️ Impostazioni)

![AssetList Settings Dialog](resources/screenshot-settings.png)

*Dialog impostazioni con 3 tab: Trascrizione, LLM Analysis, Output*

| Sezione | Opzioni |
|---------|---------|
| **Trascrizione** | Modello Whisper (tiny→large-v3), Lingua, Device (cpu/cuda), Compute type |
| **LLM Analysis** | Engine: Ollama (locale) / OpenAI / Anthropic / None (euristiche), Modello, API Key |
| **Output** | Nome progetto, Cartella output, Formati (JSON/MD/CSV), Auto-sync media index |

### File `.env` (opzionale)
```bash
# .env nella root del progetto
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
OLLAMA_HOST=http://localhost:11434
```

## 🔧 Integrazione con `shorts-studio`

AssetList genera la **lista della spesa**. `shorts-studio` fa il **montaggio**.

```bash
# 1. AssetList genera la lista
python run.py  # → projects/mio-video/assetlist.json

# 2. Tu scarichi/crei gli asset mancanti e li metti in media/
#    (rispettando i path suggeriti o aggiornando media/index.json)

# 3. Converte assetlist.json → shotlist.json (manuale o script futuro)
#    projects/mio-video/shotlist.json

# 4. shorts-studio fa il resto
cd ../shorts-studio
.venv/bin/python scripts/shorts.py validate mio-video
.venv/bin/python scripts/shorts.py placeholders mio-video
.venv/bin/python scripts/shorts.py lua mio-video
```

## 🏗️ Architettura

![AssetList Pipeline](resources/workflow-diagram.png)

*Pipeline di elaborazione: Audio/Video → ffmpeg → Whisper → Segmentazione → LLM Analysis → Media Index Sync → Export*

```
src/
├── core/
│   ├── models.py          # Pydantic models (Asset, Segment, Project, Config)
│   ├── transcriber.py     # faster-whisper + ffmpeg audio extraction
│   ├── analyzer.py        # LLM context analysis + asset planning
│   ├── media_index.py     # media/index.json sync
│   └── pipeline.py        # Orchestrazione completa
├── gui/
│   └── main_window.py     # PySide6 GUI (drag&drop, tree, tabs, progress)
├── cli/                   # (da implementare)
└── utils/
```

## 🎨 Personalizzazione

### Prompt LLM (in `src/core/analyzer.py`)
Modifica `CONTEXT_ANALYSIS_PROMPT` e `ASSET_PLANNING_PROMPT` per cambiare come l'LLM analizza e pianifica.

### Modelli Whisper consigliati
| Modello | Velocità | Qualità | VRAM | Uso consigliato |
|---------|----------|---------|------|-----------------|
| `tiny` | ~32x | Bassa | ~1 GB | Bozze veloci |
| `base` | ~16x | Media | ~1 GB | Default bilanciato |
| `small` | ~6x | Buona | ~2 GB | **Consigliato default** |
| `medium` | ~3x | Molto buona | ~5 GB | Produzione qualità |
| `large-v3` | ~1x | Migliore | ~10 GB | Massima qualità |

### Modelli Ollama consigliati
- `llama3.1:8b` — Bilanciato, veloce (4.7 GB)
- `llama3.1:70b` — Qualità superiore (40 GB, serve GPU)
- `qwen2.5:7b` — Ottimo per italiano/inglese
- `mistral-nemo:12b` — Buon compromesso

## 🐛 Troubleshooting

| Problema | Soluzione |
|----------|-----------|
| `ffmpeg not found` | Installa ffmpeg e aggiungi al PATH |
| `Ollama connection refused` | Avvia `ollama serve` o cambia host in impostazioni |
| `CUDA out of memory` | Usa `--compute-type int8` o modello più piccolo |
| `Whisper lento` | Usa GPU (`device: cuda`) o modello `distil-*` |
| `LLM timeout` | Aumenta timeout in `analyzer.py` o usa modello più piccolo |

## 📄 Licenza

MIT — Usa, modifica, distribuisci liberamente.

## 🤝 Contribuire

1. Fork
2. Crea branch (`git checkout -b feature/amazing`)
3. Commit (`git commit -am 'Add amazing feature'`)
4. Push (`git push origin feature/amazing`)
5. Pull Request

---

**AssetList** — Perché cercare asset a caso quando puoi avere la lista esatta? 🎬