# VocalWell Backend

VocalWell's backend is a Flask REST API for automated voice pathology screening. It accepts a voice recording, extracts acoustic features using digital signal processing, runs a TensorFlow CNN classifier (Healthy, Laryngitis, Vocal Polyp), compiles a multi-page PDF report, and persists a record of every analysis in SQLite.

**Scope:** this is a research/portfolio screening tool, not a certified diagnostic device — the model has not undergone clinical validation, and its output is not medical advice.

---

## Architecture Flow

```
   [Audio Input]
         │
         ▼
 ┌──────────────┐
 │  Flask API   │ <── (Receives audio file upload via REST)
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │ Librosa DSP  │ <── (Extracts F0, Jitter, Shimmer, HNR, LPC Formants, MFCC)
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │ TensorFlow   │ <── (Runs 3-class CNN model inference, lsm_model3)
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │  ReportLab   │ <── (Compiles multi-page PDF report + confidence plot)
 └──────┬───────┘
        │
        ▼
 ┌──────────────┐
 │   SQLite     │ <── (Persists analysis record metadata)
 └──────┬───────┘
        │
        ▼
  [HTTP Response] <── (Prediction, class, risk level, plot/report paths)
```

---

## Technical Stack

*   **Web API Framework**: Flask + Flask-CORS — a single synchronous inference endpoint has no I/O-bound concurrency to gain from an async framework; TensorFlow inference is CPU-bound regardless of the web layer.
*   **Signal Processing**: Librosa — extracts F0 (YIN), Jitter, Shimmer, Harmonics-to-Noise Ratio, and LPC formants, and computes the Mel-spectrogram fed to the model.
*   **Deep Learning**: TensorFlow/Keras — loads a pre-trained CNN (`lsm_model3`) to perform three-class classification.
*   **PDF Generation**: ReportLab & Matplotlib — generates a 3-page report with embedded waveform, spectrogram, and formant frequency charts.
*   **Persistence**: SQLite (stdlib `sqlite3`) — a lightweight history of every analysis, with zero local-dev infrastructure beyond the Python environment itself.
*   **Containerization**: Docker — containerizes the service for reproducible runtime on Hugging Face Spaces, Railway, and Render.

---

## Model & Acoustic Features

**Model:** `lsm_model3` — custom CNN, TensorFlow 2.15 SavedModel, `(1, 128, 128, 1)` mel-spectrogram input, 3-class softmax output, ~3MB.

**Risk scoring from confidence:** `>80%` → `high` · `60–80%` → `moderate` · `<60%` → `low`.

**Features extracted** (Librosa, 22,050 Hz, 5-second window): F0 mean/std (YIN), Jitter, Shimmer, HNR, voice period, voiced ratio, Formants F1–F3 (LPC), 13 MFCCs.

---

## Directory Structure

```
vocalB/
├── app.py                # Flask REST API — route handlers, CORS, logging, DB wiring
├── db.py                 # SQLite persistence — init/insert/list/get analysis records
├── model.py               # Feature extraction, inference, PDF generation
├── requirements.txt       # Python package dependencies
├── Dockerfile              # Container build (python:3.9-slim + ffmpeg)
├── Procfile                 # Gunicorn process for Heroku/Render
├── railway.toml              # Railway config with persistent volumes
├── render.yaml                # Render one-click deploy
├── assets/
│   └── vocalwell_logo.png       # Logo asset for PDF report header
├── lsm_model3/                   # Serialized TensorFlow CNN weights
├── plots/                         # Reference prediction charts (56 samples)
└── reports/                        # Reference PDF reports (56 samples)
```

---

## Quick Start

### Requirements

```bash
# macOS
brew install libsndfile ffmpeg

# Ubuntu / Debian
sudo apt-get install libsndfile1 ffmpeg
```

TensorFlow 2.15 requires Python ≤3.11 — pin the interpreter if your system default is newer.

### Run Locally

```bash
git clone https://github.com/auraCodesKM/vocalB.git
cd vocalB

python3.11 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env

python app.py
```

The server listens on `http://localhost:7860`.

### Run with Docker

```bash
docker build -t vocalwell-backend .
docker run -p 7860:7860 vocalwell-backend
```

---

## API Endpoints

Base URL (production): `https://auracodes-vocalwell-backend.hf.space`
Base URL (local): `http://localhost:7860`

### 1. Analyze Audio

*   **Endpoint**: `POST /analyze`
*   **Request**: `multipart/form-data`
    *   `audio`: Audio file (`.wav`)
*   **Response**: `200 OK` (JSON)
    *   `Prediction`: friendly result summary string
    *   `Class`: detected class (`Healthy`, `Laryngitis`, or `Vocal Polyp`)
    *   `RiskLevel`: classified risk severity (`low`, `moderate`, or `high`)
    *   `PlotPath`: confidence chart filename — fetch via `/plot/<path>`
    *   `ReportPath`: PDF report filename — fetch via `/report/<path>`

```json
{
  "Prediction": "Your voice shows moderate indication of Vocal Polyp",
  "Class": "Vocal Polyp",
  "RiskLevel": "moderate",
  "PlotPath": "analysis_plot_1786688281.png",
  "ReportPath": "voice_analysis_report_1786688281.pdf"
}
```

### 2. List Analysis History

*   **Endpoint**: `GET /analyses`
*   **Response**: `200 OK` (JSON array of records, newest first)

### 3. Get Analysis by ID

*   **Endpoint**: `GET /analyses/{analysis_id}`
*   **Response**: `200 OK` (JSON object) or `404 Not Found`

### 4. Retrieve Confidence Plot

*   **Endpoint**: `GET /plot/{plot_path}`
*   **Response**: `200 OK` (`image/png`) or `404 Not Found`

### 5. Retrieve PDF Report

*   **Endpoint**: `GET /report/{report_path}`, optional query `download=true`
*   **Response**: `200 OK` (`application/pdf`, inline or attachment) or `404 Not Found`

### 6. Health Check

*   **Endpoint**: `GET /health`
*   **Response**: `200 OK` (`{"status": "healthy"}`) — used by Railway, Render, and HF Spaces monitors

---

## Testing

No formal test suite ships in this repo. Verify a running instance directly:

```bash
curl http://localhost:7860/health

curl -X POST http://localhost:7860/analyze \
  -F "audio=@your_voice.wav"

curl http://localhost:7860/analyses
```

---

## Deployment

### Hugging Face Spaces (current production target)

```bash
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/vocalwell-backend
git push hf main
```

The `Dockerfile` installs system dependencies (`libsndfile1`, `ffmpeg`), installs Python packages, and starts Gunicorn on port `7860`.

### Railway / Render

`railway.toml` and `render.yaml` are pre-configured for one-click deploy, with a `/health` health check and persistent volumes for `reports/`, `plots/`, and `data/`.

---

## Design Decisions & Implementation Notes

*   **Flask over FastAPI**: a single synchronous inference endpoint with no concurrent I/O to overlap doesn't benefit from an async framework — TensorFlow inference dominates request latency either way. The tradeoff is FastAPI's auto-generated OpenAPI docs, which Flask doesn't provide for free.
*   **SQLite over PostgreSQL**: the analysis history is a small, single-instance metadata log, not a multi-writer workload. SQLite (stdlib, zero extra services) covers it without adding a database container to local dev. A history-insert failure is logged and does not fail the `/analyze` response — the diagnosis is the product, the history record is a convenience.
*   **Pre-trained CNN, loaded once**: the Keras model is loaded into memory at import time (`model.py`), not per-request — training inside a request is infeasible, and per-request loading would dominate latency.
*   **PDF Generation Layer**: `ReportLab` composes the report directly from raw audio properties and `Matplotlib` chart output as byte streams, serving files either as inline views or attachment downloads via `/report`.

---

## Related

**Frontend** — [auraCodesKM/VocalF](https://github.com/auraCodesKM/VocalF) — Next.js 14 client with voice recording, dashboard, exercises, blockchain reports, and doctor connect.
