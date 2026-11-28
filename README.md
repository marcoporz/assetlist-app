# AssetList — Video Production Asset Planner

> **Drag & drop an audio/video file → Get a precise shopping list of every asset (clips, images, logos, PNGs, SFX, music) you need to edit your video.**

![AssetList Main Window](resources/screenshot-main.png)

*Main window: drag & drop zone on the left, results tabs on the right with filterable asset list*

---

## 🎯 What It Does

| Input | Output |
|-------|--------|
| Any audio/video file (even 60+ min) | `assetlist.json` (complete data) |
| | `assetlist.md` (readable table with checkboxes) |
| | `assetlist.csv` (for bulk downloaders / scripts) |

**Analyzes the content** (via Whisper + local LLM or API) and for each speech segment tells you:
- **What to show** (precise description, not generic)
- **Asset type** (clip, image, logo, PNG, SFX, music, footage)
- **Why it's needed at that exact timestamp** (rationale: what the speaker says that makes this visual necessary)
- **Where to find it** (Pexels, Pixabay, screen-record, self-record, AI generate, etc.)
- **Priority** (high/medium/low)
- **Estimated duration**
- **Status** (have it / need it / missing description)

---

## 🚀 Installation

### Requirements
- **Python 3.10+**
- **ffmpeg** (must be in PATH)
- **Ollama** (optional, for local LLM) — `ollama pull llama3.1:8b`

### Quick Install

```bash
# 1. Clone / enter folder
cd /Users/marcokat/Desktop/AI\ projects/assetlist-app

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Faster Whisper on GPU
pip install "faster-whisper[cuda]"

# 5. (Optional) Ollama for free local LLM
# https://ollama.ai → ollama pull llama3.1:8b
```

### ffmpeg (required)
```bash
# macOS
brew install ffmpeg

# Linux (Ubuntu/Debian)
sudo apt install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg
# or Download from https://ffmpeg.org/download.html and add to PATH
```

## ▶️ Usage

### GUI (recommended)
```bash
source .venv/bin/activate
python run.py
```
1. Drag your audio/video file into the center drop zone
2. (Optional) Click **⚙️ Settings** to change Whisper model, LLM, output folder, UI language
3. Click **🔍 Analyze & Generate Asset List**
4. Wait for completion (progress bar + log)
5. Results in 3 tabs: **Asset List** (filterable table), **Markdown**, **Log**
6. Click **📂 Open Output Folder** to see generated files

![AssetList Asset List Tab](resources/screenshot-assets.png)

*Asset List tab: filterable table by type, status, search; color-coded green/red/yellow*

### CLI (for automation)
```bash
# Basic
python -m src.cli analyze my_video.mp4

# With options
python -m src.cli analyze video.mp4 \
  --whisper-model medium \
  --llm-engine ollama \
  --ollama-model llama3.1:8b \
  --output-dir ./projects \
  --project-name my-project
```

---

## 📁 Output Structure

```
projects/
└── my-video/
    ├── assetlist.json      # Complete data (for scripts/integrations)
    ├── assetlist.md        # Markdown table with checkboxes ✅/☐
    └── assetlist.csv       # For bulk downloaders / Excel
```

### Example `assetlist.md`

```markdown
# Asset List: my-video
**Source:** `raw_recording.mp4`  
**Duration:** 142.3s  
**Language:** en  

## Summary
- **Total assets:** 12
- ✅ **Have:** 3
- 🔴 **Need:** 9

## Assets
| ✅ | ID | Type | Role | Priority | Status | Description | Rationale | Keywords | Duration | Sources | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ☑️ | seg_001_a00 | clip | broll | high | ✅ Have | Terminal showing 'git push' and GitHub Actions workflow | Speaker says "as you push, the workflow triggers" - need to show the trigger | terminal, github actions, ci pipeline | 4.0s | screen-record, pexels | Record own screen |
| ☐ | seg_001_a01 | logo | overlay | medium | 🔴 Need | GitHub Actions official logo (white on blue) | Speaker mentions "GitHub Actions" by name - logo reinforces brand | github actions logo, svg | 8.4s | pexels, self-create | Download from github.com/logos |
```

---

## ⚙️ Configuration

### GUI Settings (⚙️ Settings)

![AssetList Settings Dialog](resources/screenshot-settings.png)

*Settings dialog with 3 tabs: Transcription, LLM Analysis, Output*

| Section | Options |
|---------|---------|
| **Transcription** | Whisper Model (tiny→large-v3), Language, Device (cpu/cuda), Compute type |
| **LLM Analysis** | Engine: Ollama (local) / OpenAI / Anthropic / None (heuristics), Model, API Key |
| **Output** | Project name, Output folder, Formats (JSON/MD/CSV), Auto-sync media index |
| **UI Language** | English / Italiano |

### `.env` file (optional)
```bash
# .env in project root
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
OLLAMA_HOST=http://localhost:11434
```

---

## 🏗️ Architecture

![AssetList Pipeline](resources/workflow-diagram.png)

*Processing pipeline: Audio/Video → ffmpeg → Whisper → Segmentation → LLM Analysis → Media Index Sync → Export*

```
src/
├── core/
│   ├── models.py          # Pydantic models (Asset, Segment, Project, Config)
│   ├── transcriber.py     # faster-whisper + ffmpeg audio extraction
│   ├── analyzer.py        # LLM context analysis + asset planning
│   ├── media_index.py     # media/index.json sync
│   └── pipeline.py        # Full orchestration
├── gui/
│   └── main_window.py     # PySide6 GUI (drag&drop, tree, tabs, progress)
├── cli/                   # CLI with click + rich
└── utils/
```

---

## 🎨 Customization

### LLM Prompts (in `src/core/analyzer.py`)
Modify `CONTEXT_ANALYSIS_PROMPT` and `ASSET_PLANNING_PROMPT` to change how the LLM analyzes and plans.

### Recommended Whisper Models
| Model | Speed | Quality | VRAM | Recommended For |
|-------|-------|---------|------|-----------------|
| `tiny` | ~32x | Low | ~1 GB | Quick drafts |
| `base` | ~16x | Medium | ~1 GB | Balanced default |
| `small` | ~6x | Good | ~2 GB | **Recommended default** |
| `medium` | ~3x | Very good | ~5 GB | Production quality |
| `large-v3` | ~1x | Best | ~10 GB | Maximum quality |

### Recommended Ollama Models
- `llama3.1:8b` — Balanced, fast (4.7 GB)
- `llama3.1:70b` — Higher quality (40 GB, needs GPU)
- `qwen2.5:7b` — Excellent for Italian/English
- `mistral-nemo:12b` — Good compromise

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ffmpeg not found` | Install ffmpeg and add to PATH |
| `Ollama connection refused` | Start `ollama serve` or change host in settings |
| `CUDA out of memory` | Use `--compute-type int8` or smaller model |
| `Whisper slow` | Use GPU (`device: cuda`) or `distil-*` models |
| `LLM timeout` | Increase timeout in `analyzer.py` or use smaller model |

---

## 📄 License

MIT — Use, modify, distribute freely.

## 🤝 Contributing

1. Fork
2. Create branch (`git checkout -b feature/amazing`)
3. Commit (`git commit -am 'Add amazing feature'`)
4. Push (`git push origin feature/amazing`)
5. Pull Request

---

**AssetList** — Why hunt for assets randomly when you can have the exact list? 🎬