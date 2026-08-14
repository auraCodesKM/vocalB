<div align="center">

# VocalWell Backend

**Voice pathology screening API — acoustic DSP + CNN inference + PDF reporting**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

VocalWell's backend is a Flask REST API for automated voice pathology screening. It accepts a voice recording, extracts acoustic features with digital signal processing, runs a TensorFlow CNN classifier (Healthy / Laryngitis / Vocal Polyp), compiles a multi-page PDF report, and persists a record of every analysis in SQLite.

[Quick Start](#quick-start) · [API Endpoints](#api-endpoints) · [Architecture](#architecture-flow) · [Design Decisions](#design-decisions--implementation-notes)

</div>

> **Scope.** This is a research/portfolio screening tool, not a certified diagnostic device — the model has not undergone clinical validation, and its output is not medical advice.

---

## Contents

- [Architecture Flow](#architecture-flow)
- [Technical Stack](#technical-stack)
- [Model & Acoustic Features](#model--acoustic-features)
- [Directory Structure](#directory-structure)
- [Quick Start](#quick-start)
- [API Endpoints](#api-endpoints)
- [Testing](#testing)
- [Deployment](#deployment)
- [Design Decisions & Implementation Notes](#design-decisions--implementation-notes)

---

## Architecture Flow

```
   [Audio Input]
         │
         ▼
 ┌──────────────┐
 │  Flask API   │ ◄── Receives audio file upload via REST
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │ Librosa DSP  │ ◄── Extracts F0, Jitter, Shimmer, HNR, LPC Formants, MFCC
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │ TensorFlow   │ ◄── Runs 3-class CNN model inference (lsm_model3)
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │  ReportLab   │ ◄── Compiles multi-page PDF report + confidence plot
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │   SQLite     │ ◄── Persists analysis record metadata
 └──────┬───────┘
        │
        ▼
  [HTTP Response] ◄── Prediction, class, risk level, plot/report paths
```

---

## Technical Stack

| Layer | Technology | Why |
|---|---|---|
| **Web framework** | Flask + Flask-CORS | A single synchronous inference endpoint has no I/O-bound concurrency to gain from async — TensorFlow inference is CPU-bound regardless of the web layer |
| **Signal processing** | Librosa | F0 (YIN), Jitter, Shimmer, HNR, LPC formants, 13 MFCCs, and the Mel-spectrogram fed to the model |
| **Deep learning** | TensorFlow / Keras | Pre-trained CNN (`lsm_model3`) for three-class classification |
| **PDF generation** | ReportLab + Matplotlib | 3-page report with embedded waveform, spectrogram, and formant charts |
| **Persistence** | SQLite (stdlib `sqlite3`) | Lightweight analysis history — zero extra local-dev infrastructure |
| **Containerization** | Docker | Reproducible runtime for Hugging Face Spaces, Railway, and Render |

---

## Model & Acoustic Features

| | |
|---|---|
| **Model** | `lsm_model3` — custom CNN, TensorFlow 2.15 SavedModel |
| **Input** | `(1, 128, 128, 1)` mel-spectrogram, normalized |
| **Output** | 3-class softmax — `Healthy`, `Laryngitis`, `Vocal Polyp` |
| **Size** | ~3MB |

**Risk scoring from confidence:** `>80%` → `high` · `60–80%` → `moderate` · `<60%` → `low`

**Features extracted** (Librosa, 22,050 Hz, 5-second window): F0 mean/std (YIN, `librosa.pyin`), Jitter, Shimmer, HNR, voice period, voiced ratio, Formants F1–F3 (LPC), 13 MFCCs.

---

## Directory Structure

```
vocalB/
├── app.py                    # Flask REST API — route handlers, CORS, logging, DB wiring
├── db.py                     # SQLite persistence — init/insert/list/get analysis records
├── model.py                  # Feature extraction, inference, PDF generation
├── huggingface_app.py        # Standalone Gradio UI (not wired into the Docker/Procfile entrypoint)
├── upload.py                 # IPFS upload CLI utility (Pinata)
├── requirements.txt          # Python dependencies
├── Dockerfile                # Container (python:3.9-slim + ffmpeg)
├── Procfile                  # Gunicorn process for Heroku/Render
├── railway.toml              # Railway config with persistent volumes
├── render.yaml                # Render one-click deploy
├── .env.example                # Environment template
├── lsm_model3/                 # Pre-trained TensorFlow SavedModel (~3MB)
├── assets/                     # Logo used in PDF report headers
├── plots/                      # Auto-generated prediction charts (56 reference samples)
├── reports/                    # Auto-generated PDF reports (56 reference samples)
├── data/                       # SQLite database (gitignored)
└── temp/                       # Ephemeral audio uploads (gitignored)
```

---

## Quick Start

**Requirements:**

```bash
# macOS
brew install libsndfile ffmpeg

# Ubuntu / Debian
sudo apt-get install libsndfile1 ffmpeg
```

TensorFlow 2.15 requires Python ≤3.11 — pin the interpreter if your system default is newer:

```bash
git clone https://github.com/auraCodesKM/vocalB.git && cd vocalB

python3.11 -m venv venv        # or: uv venv --python 3.11 .venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
```

**Run locally:**

```bash
python app.py
# → http://localhost:7860
```

**Or with Docker:**

```bash
docker build -t vocalwell-backend .
docker run -p 7860:7860 \
  -v $(pwd)/reports:/app/reports \
  -v $(pwd)/plots:/app/plots \
  vocalwell-backend
```

---

## API Endpoints

Base URL (production): `https://auracodes-vocalwell-backend.hf.space`
Base URL (local): `http://localhost:7860`

<table>
<tr><td colspan="2"><b>POST /analyze</b> — analyze a voice recording</td></tr>
<tr><td>Request</td><td><code>multipart/form-data</code> — <code>audio</code>: file (<code>.wav</code>)</td></tr>
<tr><td>Response</td><td><code>200 OK</code> — see below</td></tr>
<tr><td>Errors</td><td><code>400</code> no file / non-audio input · <code>500</code> unexpected server error</td></tr>
</table>

```json
{
  "Prediction": "Your voice shows moderate indication of Vocal Polyp",
  "Class": "Vocal Polyp",
  "RiskLevel": "moderate",
  "PlotPath": "analysis_plot_1786688281.png",
  "ReportPath": "voice_analysis_report_1786688281.pdf"
}
```

```bash
curl -X POST http://localhost:7860/analyze -F "audio=@your_voice.wav"
```

| # | Endpoint | Response |
|---|---|---|
| 2 | `GET /analyses` | `200` — JSON array of analysis records, newest first |
| 3 | `GET /analyses/<id>` | `200` (JSON record) or `404` |
| 4 | `GET /plot/<plot_path>` | `200` (`image/png`) or `404` |
| 5 | `GET /report/<report_path>` — optional `?download=true` | `200` (`application/pdf`, inline or attachment) or `404` |
| 6 | `GET /health` | `200` — `{"status": "healthy"}`, used by Railway/Render/HF Spaces monitors |

---

## Testing

No formal test suite ships in this repo. Verify a running instance directly:

```bash
curl http://localhost:7860/health
curl -X POST http://localhost:7860/analyze -F "audio=@your_voice.wav"
curl http://localhost:7860/analyses
```

---

## Deployment

**Hugging Face Spaces** *(current production target)*

```bash
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/vocalwell-backend
git push hf main
```

The `Dockerfile` installs system dependencies (`libsndfile1`, `ffmpeg`), installs Python packages, creates required directories, and starts Gunicorn on port `7860`.

**Railway / Render**

`railway.toml` and `render.yaml` are pre-configured (Nixpacks/Python runtime, `/health` health check, persistent volumes for `reports/`, `plots/`, `data/`).

**CORS** — allowed origins: `https://vocalwell.vercel.app`, `http://localhost:3000`, `http://127.0.0.1:3000` (configured in `app.py`).

---

## Design Decisions & Implementation Notes

- **Flask over FastAPI** — a single synchronous inference endpoint with no concurrent I/O to overlap doesn't benefit from an async framework; TensorFlow inference dominates request latency either way. The tradeoff: no auto-generated OpenAPI docs, which Flask doesn't provide for free.
- **SQLite over PostgreSQL** — the analysis history is a small, single-instance metadata log, not a multi-writer workload. SQLite (stdlib, zero extra services) covers it without adding a DB container to local dev. A history-insert failure is logged and does not fail the `/analyze` response — the diagnosis is the product, the history record is a convenience.
- **Pre-trained CNN, loaded once** — the Keras model loads into memory at import time (`model.py`), not per-request. Training inside a request is infeasible; per-request loading would dominate latency.
- **PDF generation** — `ReportLab` composes the report directly from raw audio properties and `Matplotlib` chart output as byte streams, served either inline or as an attachment via `/report`.

---

<div align="center">

**Frontend** — [auraCodesKM/VocalF](https://github.com/auraCodesKM/VocalF) — Next.js 14 client with voice recording, dashboard, exercises, blockchain reports, and doctor connect

</div>
