# VocalWell.ai — Backend Project Report

**Project:** VocalWell.ai Backend (vocalB)
**Repository:** [auraCodesKM/vocalB](https://github.com/auraCodesKM/vocalB)
**Stack:** Python 3.9, Flask 3.0.3, TensorFlow 2.15, Librosa, ReportLab
**Deployment:** Hugging Face Spaces (Docker), Railway, Render
**Report Date:** March 2025

---

## 1. Project Summary

The vocalB backend is a Flask REST API that powers VocalWell.ai's voice pathology detection pipeline. It accepts WAV audio uploads, extracts clinical-grade acoustic features, runs inference through a pre-trained bidirectional LSTM model, and returns a JSON response containing the predicted condition, risk level, a confidence bar chart, and a downloadable 3-page clinical PDF report.

The system has processed **56 voice analysis sessions** in active deployment, with all reports and plots persisted for reference and download.

---

## 2. System Architecture

```
Client (Next.js frontend)
        │
        │  POST /analyze
        │  multipart/form-data (WAV audio)
        ▼
┌────────────────────────────────────────────┐
│              app.py — Flask API            │
│  ─────────────────────────────────────────│
│  • CORS: vocalwell.vercel.app + localhost  │
│  • Routes: /analyze, /report, /plot,       │
│            /health                         │
│  • Error handling + temp file cleanup      │
└────────────────┬───────────────────────────┘
                 │
                 ▼
┌────────────────────────────────────────────┐
│           model.py — Analysis Engine       │
│  ─────────────────────────────────────────│
│                                            │
│  1. extract_audio_features(wav_path)       │
│     └── Librosa feature extraction         │
│         • Mel-spectrogram (128×128)        │
│         • F0/Jitter/Shimmer via pyin       │
│         • HNR via HPSS                     │
│         • Formants via LPC analysis        │
│         • MFCC (13 coefficients)           │
│                                            │
│  2. predict_with_interpretable_probs()     │
│     └── Load lsm_model3 (SavedModel)       │
│     └── Run inference (1, 128, 128, 1)     │
│     └── 3-class softmax output             │
│     └── Generate confidence bar chart     │
│     └── Determine risk level              │
│                                            │
│  3. generate_report(features, prediction)  │
│     └── ReportLab 3-page PDF               │
│         • Page 1: Acoustic measurements   │
│         • Page 2: Waveform + Spectrogram   │
│         • Page 3: MFCC + Formants          │
└────────────────────────────────────────────┘
                 │
                 ▼
        JSON response to client
        {Prediction, Class, RiskLevel,
         PlotPath, ReportPath}
```

---

## 3. API Endpoints

| Method | Route | Description |
|---|---|---|
| `POST` | `/analyze` | Submit WAV audio, receive prediction + report paths |
| `GET` | `/report/<path>` | Download or view clinical PDF report |
| `GET` | `/plot/<path>` | Retrieve prediction confidence chart (PNG) |
| `GET` | `/health` | Health check — returns `{"status": "healthy"}` |

### `/analyze` Request / Response

**Request:**
```
Content-Type: multipart/form-data
Field: audio (WAV file)
```

**Response (200):**
```json
{
  "Prediction": "Your voice shows high indication of Vocal Polyp",
  "Class": "Vocal Polyp",
  "RiskLevel": "high",
  "PlotPath": "analysis_plot_1764433993.png",
  "ReportPath": "voice_analysis_report_1764433993.pdf"
}
```

**Risk level mapping:**

| Model Confidence | RiskLevel |
|---|---|
| > 80% | `high` |
| 60–80% | `moderate` |
| < 60% | `low` |

---

## 4. ML Model — lsm_model3

**Format:** TensorFlow 2.15 SavedModel
**Size:** ~3MB (saved_model.pb + variables/)

| Attribute | Value |
|---|---|
| Input shape | `(1, 128, 128, 1)` |
| Input normalization | `[0.0, 1.0]` |
| Output | 3-class softmax probabilities |
| Class 0 | Healthy |
| Class 1 | Laryngitis |
| Class 2 | Vocal Polyp |
| Architecture | Bidirectional LSTM (128 units) + Dense softmax — see [`MODEL_CARD.md`](../MODEL_CARD.md); verified via `model.summary()`, not the CNN this table previously (incorrectly) claimed |
| Training feature | Mel-spectrogram (128 freq bins × 128 time frames) |

The model was trained on voice recordings categorized into three clinical classes. The mel-spectrogram is generated from the first 5 seconds of audio at 22,050 Hz sample rate, resized to exactly 128×128 before inference.

---

## 5. Acoustic Feature Extraction

Feature extraction is performed in `model.py::extract_audio_features()` using Librosa 0.10.1.

**Audio preprocessing:**
- Sample rate: 22,050 Hz
- Duration cap: 5 seconds
- Amplitude normalization applied

**Features extracted:**

| Feature | Method | Clinical Significance |
|---|---|---|
| F0 Mean | `librosa.pyin` (C2–C7 range) | Average pitch; elevated in polyps |
| F0 Std Dev | From pyin voicing probability | Pitch instability indicator |
| Jitter | `mean(|ΔF0|) / mean(F0) × 100` | Frequency perturbation; >2.2% abnormal |
| Shimmer | `mean(|ΔRMS|) / mean(RMS) × 100` | Amplitude perturbation; >3.81% abnormal |
| HNR | `10 × log10(H_power / N_power)` | Signal quality; <10 dB indicates dysphonia |
| Voice Period | `1 / mean(F0)` | Reciprocal of fundamental frequency |
| Voiced Ratio | Fraction of voiced pyin frames | Continuity of phonation |
| Formant F1 | LPC analysis (order 10) | First resonance; 300–800 Hz normal |
| Formant F2 | LPC analysis (order 10) | Second resonance; 850–2500 Hz normal |
| Formant F3 | LPC analysis (order 10) | Third resonance; 2500–3500 Hz normal |
| MFCC 1–13 | `librosa.feature.mfcc` (n_mfcc=13) | Spectral envelope shape |

Jitter uses the pyin-extracted F0 contour. Shimmer uses per-frame RMS energy. HNR uses HPSS (Harmonic-Percussive Source Separation) to isolate harmonic and noise components.

---

## 6. Report Generation

Reports are generated by `model.py::generate_report()` using ReportLab 4.1.0. Each report is a 3-page PDF named `voice_analysis_report_<unix_timestamp>.pdf`.

**Page 1 — Clinical Acoustic Measurements**
- VocalWell logo header
- Analysis date and session information
- Full acoustic parameter table with measurement values and clinical interpretation
- Diagnosis-specific summary paragraph

**Page 2 — Signal Visualizations**
- Time-domain waveform (matplotlib)
- Mel-spectrogram heatmap (matplotlib, log-scale frequency)

**Page 3 — Advanced Feature Analysis**
- MFCC coefficient bar chart (13 coefficients)
- MFCC interpretation guide (vocal tract shape reference)
- Formant frequency bar chart with normal-range overlays
- Formant table: F1, F2, F3 measured vs. normal ranges

**Diagnosis-specific content:**

| Diagnosis | Key Clinical Notes in Report |
|---|---|
| **Healthy** | All parameters within normal range; continue vocal hygiene |
| **Laryngitis** | Elevated jitter/shimmer, reduced HNR; inflammation indicators; recommendations: rest, hydration, steam, medical evaluation if >2 weeks |
| **Vocal Polyp** | Significant perturbations across all parameters; structural lesion indicators; recommendations: hydration, avoid yelling, voice technique, limit irritants |

---

## 7. CORS Configuration

The backend accepts requests from:

```python
origins = [
    "https://vocalwell.vercel.app",    # Production frontend
    "http://localhost:3000",            # Local Next.js dev
    "http://127.0.0.1:3000"            # Local Next.js dev (alternate)
]
methods = ["GET", "POST", "OPTIONS"]
headers = ["Content-Type", "Authorization"]
```

---

## 8. Deployment Configurations

### Hugging Face Spaces (Docker)

`Dockerfile` — `python:3.9-slim` base:
- System deps: `libsndfile1`, `ffmpeg`
- Port: `7860`
- Entry: `gunicorn app:app`
- Creates: `temp/`, `plots/`, `reports/`, `data/`

### Railway

`railway.toml`:
- Builder: Nixpacks
- Health check: `/health` (100s timeout)
- Persistent volumes:
  - `voice_analysis_reports` → `/app/reports`
  - `voice_analysis_plots` → `/app/plots`
  - `voice_analysis_data` → `/app/data`

### Render

`render.yaml`:
- Runtime: Python 3.10.0
- Port: `8080`
- Persistent disk: 10GB at `/data`
- Auto-deploy on push

---

## 9. IPFS Upload Utility

`upload.py` provides CLI-based IPFS report upload via Pinata:

```bash
python upload.py \
  --file reports/voice_analysis_report_1741970872.pdf \
  --title "Voice Analysis Report" \
  --description "Clinical voice pathology analysis" \
  --category medical
```

Output: `IPFS_HASH:QmXXXXXXXXXXXXXXXXX`

The IPFS CID is then stored by the frontend on the EduChain smart contract for tamper-proof report verification.

---

## 10. Analysis Statistics

| Metric | Value |
|---|---|
| Total analyses run | 56 |
| PDF reports generated | 56 |
| Prediction confidence plots | 56 |
| Date range | Jan 2025 – Mar 2025 |
| Report storage size | ~800 KB per report |
| Plot storage size | ~67 KB per plot |

---

## 11. Dependencies Summary

| Package | Version | Purpose |
|---|---|---|
| Flask | 3.0.3 | Web framework |
| Flask-CORS | 4.0.0 | Cross-origin resource sharing |
| TensorFlow | 2.15.0 | ML inference |
| TensorFlow Hub | 0.16.0 | Pre-trained model utilities |
| TensorFlow Probability | 0.23.0 | Probabilistic modeling support |
| Librosa | 0.10.1 | Audio feature extraction |
| SciPy | ≥1.10.0 | Signal processing |
| NumPy | ≥1.21,<2.0 | Numerical computation |
| Pandas | 2.2.2 | Data handling |
| Scikit-learn | 1.4.1 | ML utilities |
| Matplotlib | 3.8.3 | Visualization + PDF charts |
| ReportLab | 4.1.0 | PDF generation |
| SHAP | 0.44.1 | Model interpretability |
| Gradio | 4.19.2 | HuggingFace UI interface |
| Gunicorn | — | Production WSGI server |

---

## 12. Git History

| Commit | Description |
|---|---|
| `13a8b6e` | Chore: trigger redeploy with backend URL |
| `4bf27b8` | Fix: properly track model files with LFS |
| `59420ea` | Remove old lsm_model, keep lsm_model3 only |
| `35c713a` | Chore: track model files with Git LFS |
| `e5e53cf` | Feat: prepare backend for Hugging Face Spaces deployment |
| `e4d7a26` | Fix: rename /audio to /analyze endpoint |
| `804ce59` | Fix: update CORS to allow Vercel deployment |
| `22b576c` | Feat: voice pathology detection backend with clinical AI engine |

---

*Report generated for VocalWell.ai Backend — March 2025*
