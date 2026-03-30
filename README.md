<div align="center">

<img src="screenshots/vocalwell_logo.png" alt="VocalWell.ai Logo" width="280"/>

# VocalWell.ai — Backend Engine

**Clinical-grade AI voice pathology detection powered by deep learning**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

> Analyze voice recordings in seconds. Detect Laryngitis, Vocal Polyps, or a healthy voice — with clinical-grade acoustic metrics, confidence scoring, and automated multi-page PDF reporting.

[API Reference](#api-reference) · [Model Details](#model-architecture) · [Deploy](#deployment) · [Reports](#reports)

</div>

---

## Overview

VocalWell.ai's backend is a production-ready Flask REST API that wraps a pre-trained CNN-based TensorFlow model for voice pathology classification. It accepts raw WAV audio uploads, performs deep acoustic feature extraction (F0, Jitter, Shimmer, HNR, Formants, MFCC), generates prediction confidence plots, and produces comprehensive 3-page clinical PDF reports — all in a single API call.

The model classifies voice recordings into three categories:

| Class | Description |
|---|---|
| **Healthy** | Normal voice characteristics, all acoustic parameters within clinical range |
| **Laryngitis** | Vocal cord inflammation — elevated Jitter/Shimmer, reduced HNR |
| **Vocal Polyp** | Structural lesion — significant perturbations across all acoustic parameters |

---

## How It Works

```
User uploads WAV audio
        │
        ▼
   /analyze  (POST)
        │
        ▼
┌───────────────────────────┐
│   Audio Feature Extraction │
│  ─────────────────────────│
│  • Mel-spectrogram 128×128 │
│  • F0 / Jitter / Shimmer   │
│  • HNR / Formants (F1–F3)  │
│  • 13 MFCC coefficients    │
└───────────┬───────────────┘
            │
            ▼
┌───────────────────────────┐
│   CNN Model (lsm_model3)  │
│   TensorFlow SavedModel   │
│   3-class softmax output  │
└───────────┬───────────────┘
            │
            ▼
┌───────────────────────────┐
│   Report & Plot Generation │
│  ─────────────────────────│
│  • Confidence bar chart    │
│  • 3-page clinical PDF     │
│    – Acoustic metrics      │
│    – Waveform + Spectrogram│
│    – MFCC + Formant charts │
└───────────┬───────────────┘
            │
            ▼
     JSON response with
  prediction, risk, paths
```

---

## API Reference

Base URL (production): `https://auracodeskm-vocalwell.hf.space`
Base URL (local): `http://localhost:7860`

---

### `POST /analyze`

Analyze a voice recording and receive a full diagnosis.

**Request** — `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `audio` | File (`.wav`) | Yes | Voice recording, WAV format |

**Response — 200 OK**

```json
{
  "Prediction": "Your voice shows moderate indication of Laryngitis",
  "Class": "Laryngitis",
  "RiskLevel": "moderate",
  "PlotPath": "analysis_plot_1741970876.png",
  "ReportPath": "voice_analysis_report_1741970872.pdf"
}
```

| Field | Values | Description |
|---|---|---|
| `Class` | `Healthy` \| `Laryngitis` \| `Vocal Polyp` | Model classification result |
| `RiskLevel` | `low` \| `moderate` \| `high` | Confidence-based risk tier |
| `PlotPath` | `analysis_plot_<ts>.png` | Fetch via `/plot/<path>` |
| `ReportPath` | `voice_analysis_report_<ts>.pdf` | Fetch via `/report/<path>` |

**Error responses**

```json
{ "error": "No audio file in request" }          // 400
{ "error": "Could not process audio file: ..." }  // 400
{ "error": "Server error: ..." }                   // 500
```

---

### `GET /plot/<plot_path>`

Retrieve the prediction confidence bar chart (PNG).

```
GET /plot/analysis_plot_1741970876.png
→ Content-Type: image/png
```

---

### `GET /report/<report_path>`

Retrieve the full clinical analysis PDF.

```
GET /report/voice_analysis_report_1741970872.pdf
GET /report/voice_analysis_report_1741970872.pdf?download=true
```

| Query Param | Value | Behavior |
|---|---|---|
| `download` | `true` | Forces browser file download |
| `download` | `false` (default) | Renders PDF inline in browser |

---

### `GET /health`

Deployment health check used by Railway, Render, and HF Spaces monitors.

```json
{ "status": "healthy" }
```

---

## Model Architecture

**Model:** `lsm_model3` — Custom CNN (TensorFlow 2.15 SavedModel)

| Detail | Value |
|---|---|
| Input shape | `(1, 128, 128, 1)` |
| Input type | Mel-spectrogram, normalized `[0, 1]` |
| Output | 3-class softmax probabilities |
| Model size | ~3MB |
| Classes | `Healthy`, `Laryngitis`, `Vocal Polyp` |

**Risk scoring from confidence:**

| Model Confidence | Risk Level |
|---|---|
| > 80% | `high` |
| 60–80% | `moderate` |
| < 60% | `low` |

---

## Acoustic Features Extracted

The analysis engine in `model.py` performs full clinical-grade acoustic feature extraction using Librosa at 22,050 Hz sample rate (5-second window):

| Feature | Description | Normal Range |
|---|---|---|
| **F0 — Mean** | Average fundamental frequency (pitch) | 85–255 Hz |
| **F0 — Std Dev** | Pitch stability / variation | Low |
| **Jitter** | Cycle-to-cycle frequency perturbation | < 2.2% |
| **Shimmer** | Cycle-to-cycle amplitude perturbation | < 3.81% |
| **HNR** | Harmonic-to-Noise Ratio | 10–20 dB |
| **Voice Period** | Reciprocal of mean F0 | 0.003–0.005 s |
| **Voiced Ratio** | Fraction of voiced frames | 0.4–0.8 |
| **Formant F1** | First vocal tract resonance | 300–800 Hz |
| **Formant F2** | Second vocal tract resonance | 850–2500 Hz |
| **Formant F3** | Third vocal tract resonance | 2500–3500 Hz |
| **MFCC 1–13** | Mel-frequency cepstral coefficients | — |

Formants are extracted via LPC (Linear Predictive Coding) analysis. F0 uses the probabilistic YIN algorithm (`librosa.pyin`, C2–C7 range).

---

## Reports

The backend has generated **56 clinical reports** in active deployment. All PDF reports are persisted in `reports/` and prediction plots in `plots/`.

### Sample Prediction Confidence Charts

<table>
<tr>
<td align="center">
<img src="screenshots/sample-prediction-1.png" width="260" alt="Vocal Polyp — High Confidence"/>
<br/><sub>Vocal Polyp — High Confidence</sub>
</td>
<td align="center">
<img src="screenshots/sample-prediction-2.png" width="260" alt="Vocal Polyp — Moderate Confidence"/>
<br/><sub>Vocal Polyp — Moderate Confidence</sub>
</td>
<td align="center">
<img src="screenshots/sample-prediction-3.png" width="260" alt="Classification Output"/>
<br/><sub>3-Class Confidence Distribution</sub>
</td>
</tr>
</table>

---

### Full Clinical PDF Report — Sample

A real report generated by the system (Vocal Polyp case, 60.36% confidence, 2025-11-03):

**Page 1 — Patient Info, Acoustic Measurements & Detailed Analysis**

<img src="screenshots/report_page_1.png" width="720" alt="Report Page 1 — Acoustic Measurements"/>

> Acoustic parameter table with measured values vs. clinical normal ranges. Jitter at 2.30% (above the 2.2% threshold), Shimmer at 8.35% (above 3.81%), and F0 Mean at 66.79 Hz (below the 85–255 Hz range) — all consistent with structural vocal fold pathology.

---

**Page 2 — Voice Waveform & Mel-frequency Spectrogram**

<img src="screenshots/report_page_2.png" width="720" alt="Report Page 2 — Waveform and Spectrogram"/>

> Time-domain waveform showing amplitude irregularities and reduced stability in the second half of the recording. The mel-spectrogram reveals concentrated low-frequency energy with reduced harmonic structure in upper frequency bands.

---

**Page 3 — MFCC Analysis & Formant Frequencies**

<img src="screenshots/report_page_3.png" width="720" alt="Report Page 3 — MFCC and Formant Analysis"/>

> 13-coefficient MFCC heatmap showing spectral envelope over time. Formant frequency analysis (F1, F2, F3) with clinical normal-range overlays.

---

Reports are named `voice_analysis_report_<unix_timestamp>.pdf` — timestamp-based naming prevents collision under concurrent load. Sample reports are stored in `reports/` for reference and testing.

---

## Diagnosis Summaries

Each prediction class generates a unique clinical summary:

**Healthy Voice**
> Acoustic and clinical analysis indicates normal voice characteristics. All parameters fall within typical ranges. Continue vocal hygiene practices.

**Laryngitis** (Inflammatory condition)
> Elevated jitter and shimmer with reduced HNR indicate vocal cord inflammation or swelling. Recommendations: voice rest, hydration, steam inhalation, warm salt water gargles, avoid spicy foods. Seek medical evaluation if symptoms persist beyond 2 weeks.

**Vocal Polyp** (Structural lesion)
> Significant perturbations across jitter, shimmer, and HNR with irregular F0 patterns suggest a structural vocal cord lesion. Prevention: stay hydrated, avoid yelling/screaming, use proper vocal technique, limit caffeine/alcohol/smoking, manage acid reflux, and rest your voice when sick.

---

## Tech Stack

| Layer | Technology | Version |
|---|---|---|
| Web Framework | Flask + Flask-CORS | 3.0.3 / 4.0.0 |
| ML Framework | TensorFlow | 2.15.0 |
| Audio Analysis | Librosa | 0.10.1 |
| Signal Processing | SciPy | ≥1.10.0 |
| PDF Generation | ReportLab | 4.1.0 |
| Visualization | Matplotlib | 3.8.3 |
| Interpretability | SHAP | 0.44.1 |
| Data Processing | NumPy + Pandas | — / 2.2.2 |
| Gradio UI | Gradio | 4.19.2 |
| WSGI Server | Gunicorn | — |
| Containerization | Docker | python:3.9-slim |

---

## Getting Started

### Prerequisites

```bash
# macOS
brew install libsndfile ffmpeg

# Ubuntu / Debian
sudo apt-get install libsndfile1 ffmpeg
```

### Installation

```bash
git clone https://github.com/auraCodesKM/vocalB.git
cd vocalB

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
```

```env
PORT=8080
DEBUG=False

# Optional — IPFS uploads via Pinata
PINATA_API_KEY=your_key_here
PINATA_API_SECRET=your_secret_here
```

### Run Locally

```bash
python app.py
# → http://localhost:7860
```

**Test with curl:**

```bash
curl -X POST http://localhost:7860/analyze \
  -F "audio=@your_voice.wav" \
  -H "Accept: application/json"
```

**Health check:**

```bash
curl http://localhost:7860/health
# → {"status": "healthy"}
```

---

## Deployment

### Hugging Face Spaces (Recommended)

1. Create a new Space (SDK: **Docker**)
2. Push this repository to the Space remote:

```bash
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/vocalwell-backend
git push hf main
```

The `Dockerfile` handles all system dependencies (`libsndfile1`, `ffmpeg`), installs Python packages, creates required directories (`temp/`, `plots/`, `reports/`, `data/`), and starts Gunicorn on port `7860`.

---

### Railway

`railway.toml` is pre-configured with:
- Nixpacks builder
- Health check at `/health` (100s timeout)
- Persistent volumes for `reports/`, `plots/`, `data/`

```bash
railway up
```

---

### Render

`render.yaml` is included for one-click Render deploy:
- Python 3.10.0 runtime
- Port 8080
- 10GB persistent disk at `/data`
- Auto-deploy on git push

---

### Docker

```bash
docker build -t vocalwell-backend .

docker run -p 7860:7860 \
  -v $(pwd)/reports:/app/reports \
  -v $(pwd)/plots:/app/plots \
  vocalwell-backend
```

---

## Project Structure

```
vocalB/
├── app.py                   # Flask REST API — route handlers + CORS
├── model.py                 # Core ML engine (522 lines)
│                            #   └── feature extraction, prediction, PDF generation
├── huggingface_app.py       # Gradio web interface for HF Spaces
├── upload.py                # IPFS upload CLI utility (Pinata)
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container (python:3.9-slim + ffmpeg)
├── Procfile                 # Gunicorn process for Heroku/Render
├── railway.toml             # Railway config with persistent volumes
├── render.yaml              # Render one-click deploy
├── .env.example             # Environment template
├── lsm_model3/              # Pre-trained TensorFlow SavedModel (~3MB)
│   ├── saved_model.pb       # Model graph
│   ├── keras_metadata.pb    # Keras layer metadata
│   └── variables/           # Trained weights
├── assets/
│   └── vocalwell_logo.png   # Logo used in PDF report headers
├── screenshots/             # README visuals and sample outputs
├── plots/                   # Auto-generated prediction charts (56 samples)
├── reports/                 # Auto-generated clinical PDFs (56 samples)
└── temp/                    # Ephemeral audio uploads (gitignored)
```

---

## CORS Configuration

Allowed origins:

```
https://vocalwell.vercel.app
http://localhost:3000
http://127.0.0.1:3000
```

To add origins, update the `CORS` block in `app.py`.

---

## Frontend — Live Screenshots

The VocalWell.ai frontend is live at **[vocalwell.vercel.app](https://vocalwell.vercel.app)**

<img src="screenshots/homepage.png" width="100%" alt="VocalWell.ai Homepage — Your Voice. Your Health."/>

<table>
<tr>
<td align="center" width="50%">
<img src="screenshots/features-page.png" width="100%" alt="Features Page"/>
<br/><sub>Advanced Voice Analysis Technology</sub>
</td>
<td align="center" width="50%">
<img src="screenshots/signin.png" width="100%" alt="Sign In — Google OAuth"/>
<br/><sub>Secure Google OAuth Sign In</sub>
</td>
</tr>
</table>

---

## Related

**Frontend** — [auraCodesKM/VocalF](https://github.com/auraCodesKM/VocalF)
Next.js 14 client with voice recording, dashboard, exercises, blockchain reports, and doctor connect.

---

<div align="center">

Built with precision for vocal health — VocalWell.ai

</div>
