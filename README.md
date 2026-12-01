<div align="center">

# VocalWell Backend

**Flask API that screens a 3–5 second sustained "aaah" for laryngitis and vocal polyps: ffmpeg decoding, input
validation, 11 Praat voice measures, a calibrated logistic-regression classifier evaluated once on 169 held-out
speakers, and a PDF report with the patient's real jitter, shimmer and HNR.**

[![ci](https://github.com/auraCodesKM/vocalB/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/auraCodesKM/vocalB/actions/workflows/ci.yml)
[![Hugging Face: Space](https://img.shields.io/badge/Hugging%20Face-Space-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/auraCodes/vocalwell-backend)
[![frontend: VocalF](https://img.shields.io/badge/frontend-VocalF-000000?logo=nextdotjs&logoColor=white)](https://github.com/auraCodesKM/VocalF)

![Python: 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)
![Praat: parselmouth](https://img.shields.io/badge/Praat-parselmouth-6A1B9A)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![data: SVD, CC BY 4.0](https://img.shields.io/badge/data-SVD%20%C2%B7%20CC%20BY%204.0-lightgrey)

</div>

- **Live API:** `https://auracodes-vocalwell-backend.hf.space` (`/health`, `POST /analyze`)
- **Live app:** [vocalwell.vercel.app](https://vocalwell.vercel.app) · **Frontend repo:** [`auraCodesKM/VocalF`](https://github.com/auraCodesKM/VocalF)
- **Model card:** [`MODEL_CARD.md`](MODEL_CARD.md) · **Model metadata:** [`models/model_meta.json`](models/model_meta.json)

Started as the backend of the team project that placed 1st of 436 teams at Swasth-a-thon (IIT Delhi). The original
TensorFlow BiLSTM was later found to score at chance on the Saarbrücken Voice Database, so the model was rebuilt
from scratch with a speaker-independent evaluation protocol fixed before training.

**Research prototype, not a diagnostic device.** Trained and tested on one German clinical database; browser and
phone microphones differ from the training recordings.

## Results at a glance

Held-out test: 169 speakers (174 sessions) never used for training or model selection, evaluated **once**.

| Measure | This model | Previous model (`lsm_model3`), same speakers |
|---|---|---|
| 3-class balanced accuracy (chance 0.33) | **0.51** (95% CI 0.37–0.64) | 0.38 |
| Sessions classified correctly | **115 / 174** | 58 / 174 (McNemar p = 3e-9) |
| Healthy vs any pathology, ROC-AUC | **0.83** | 0.54 (paired gain +0.28, 95% CI 0.16–0.40) |
| Healthy vs any pathology, balanced accuracy | 0.70 (95% CI 0.62–0.77) | — |
| Sensitivity / specificity for any pathology | 0.86 / 0.54 | — |
| Recall: Healthy / Laryngitis / Vocal Polyp | 0.72 / 0.48 / 0.33 (polyp: 3 of 9) | never predicts Laryngitis |

Read with care:
- The 3-class balanced-accuracy gain (+0.13) has a 95% CI of −0.05 to +0.27; the session-level and AUC gains are the
  significant ones.
- Healthy SVD speakers are much younger than patients (median age 23 vs 52–56). Within ages 30–75 the 3-class balanced
  accuracy is 0.46. Details and the age+sex-only baseline are in [`MODEL_CARD.md`](MODEL_CARD.md).

## Latency

Same MacBook (M3 CPU), Flask test client, full `/analyze` including the plot and PDF.

| | Previous (TensorFlow BiLSTM) | This version |
|---|---|---|
| Cold start (import, model load, first request; median of 5) | 6.88 s | **1.20 s** |
| 1.7 s `.wav`, warm, p50 / p95 (n = 30) | 1,961 / 2,129 ms | **344 / 388 ms** |
| 5 s browser `.webm`, warm, p50 / p95 (n = 30) | 2,657 / 2,894 ms | **592 / 663 ms** |

Dropping TensorFlow, librosa, pandas, transformers, gradio and shap also shrank the runtime dependency set to 11
packages.

## Highlights

| Signal | Where to see it |
|---|---|
| Any browser recording works: `.webm`, `.ogg` and `.m4a` from `MediaRecorder` are decoded to mono 16-bit PCM with ffmpeg, including webm bytes mislabelled `.wav` | `voice_features.py`, `tests/test_api.py` |
| Bad audio is rejected before inference with the same `400 {"error"}` shape: silence (< −45 dBFS), clipping (> 0.5% of samples at full scale), < 16 kHz, > 60 s, < 1 s of voiced sound, undecodable files | `voice_features.py` |
| Real clinical measures, not proxies: Praat F0, jitter (local, RAP, PPQ5), shimmer (local, dB, APQ3, APQ5), HNR and voiced fraction, with the same settings used in training | `voice_features.py` |
| Calibrated risk level: probabilities are temperature-scaled (T fitted on development data only) before mapping to high / moderate / low | `model.py`, `models/model_meta.json` |
| The served model is the exact object that was tested; a parity test checks predictions against the research pipeline | `tests/fixtures/reference.json` |
| Response contract unchanged, so the deployed frontend needed no API changes | `app.py` |
| PDF report shows the speaker's real values next to SVD class medians, the measured performance and the disclaimer | `model.py` |

## How a request moves through it

```
POST /analyze (multipart "audio": .wav / .webm / .ogg / .m4a)
  → ffmpeg decode → mono 16-bit PCM WAV
  → validate: silence · clipping · sample rate · duration · voiced frames   ──✗──→ 400 {"error"}
  → Praat: F0 · jitter ×3 · shimmer ×4 · HNR · voiced fraction  (11 features)
  → imputer → scaler → logistic regression → temperature scaling
  → RiskLevel (top-class probability > 0.8 high, > 0.6 moderate, else low)
  → confidence chart (PNG) + 2-page PDF report → SQLite history → JSON
```

## Tech stack

| Layer | Used |
|---|---|
| API | Flask 3, Flask-CORS, gunicorn |
| Audio | ffmpeg (decode), Praat via `praat-parselmouth` (voice measures) |
| Model | scikit-learn logistic regression (`class_weight=balanced`), joblib, temperature scaling |
| Reports | Matplotlib (chart), ReportLab (PDF) |
| Storage | SQLite analysis history |
| Delivery | Docker (`python:3.12-slim` + ffmpeg) on Hugging Face Spaces, GitHub Actions CI, Git LFS for model and fixtures |

## Quickstart

Needs Python 3.12 and ffmpeg.

```bash
brew install ffmpeg                       # macOS (Debian/Ubuntu: sudo apt-get install ffmpeg)
git clone https://github.com/auraCodesKM/vocalB.git && cd vocalB
git lfs pull                              # model + test fixtures
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py                             # http://localhost:7860

curl -X POST http://localhost:7860/analyze -F "audio=@aaah.wav"
```

```json
{
  "Prediction": "Your voice shows moderate indication of Vocal Polyp",
  "Class": "Vocal Polyp",
  "RiskLevel": "moderate",
  "PlotPath": "analysis_plot_1786688281.png",
  "ReportPath": "voice_analysis_report_1786688281.pdf"
}
```

Docker: `docker build -t vocalwell-backend . && docker run -p 7860:7860 vocalwell-backend`

Tests: `pip install -r requirements-dev.txt && python -m pytest tests -q` (15 tests: the `/analyze` contract on SVD
clips and webm/ogg/m4a recordings, rejection of silence, short voice, clipping and non-audio input, prediction parity
with the research pipeline, path-traversal attempts on `/report` and `/plot`, unique output names under concurrent
requests, and the other routes).

## Endpoints

| Method | Path | Does |
|---|---|---|
| `POST` | `/analyze` | Upload a recording (field `audio`), get the screening result |
| `GET` | `/analyses` | Past analyses, newest first |
| `GET` | `/analyses/{id}` | One analysis |
| `GET` | `/plot/{name}` | Confidence chart (PNG) |
| `GET` | `/report/{name}` | PDF report (`?download=true` to force download) |
| `GET` | `/health`, `/ping`, `/` | Liveness and info |

## Repository layout

```
app.py              Flask routes, CORS, logging, SQLite wiring
voice_features.py   ffmpeg decode, input validation, Praat measures
model.py            classification, calibration, chart + PDF report
db.py               SQLite history
models/             praat11_lr.joblib (scikit-learn 1.9.1) + model_meta.json
tests/              pytest suite + fixtures (SVD clips, CC BY 4.0)
MODEL_CARD.md       data, protocol, results, limitations
Dockerfile          python:3.12-slim + ffmpeg, gunicorn on port 7860
assets/             PDF header logo
```

## Design choices and roadmap

- **Simple model, chosen by a rule written before training.** Seven model families were compared under 5-fold
  speaker-grouped cross-validation (Praat features, CNN on log-mel with SpecAugment, wav2vec2 / HuBERT / WavLM
  embeddings, the original BiLSTM). The rule picked the simplest model within one standard deviation of the best; its
  held-out score (0.51) matched its cross-validation score (0.52).
- **Confounds measured, not ignored.** Age+sex-only and clip-length-only baselines are reported next to every model.
- **One clip, because the app records one clip.** A model using a full 13-recording clinical session reached a
  healthy-vs-pathological ROC-AUC of 0.91 in cross-validation (0.85 within ages 30–75, against 0.68 for age+sex). It
  is not served because the app captures a single vowel.
- **Roadmap:** a guided multi-vowel recording flow to use the session model, recordings from phone microphones for
  domain shift, and an age-matched external test set.

## Data

The model is trained on the Saarbrücken Voice Database ([Zenodo 16874898](https://zenodo.org/records/16874898),
CC BY 4.0). Test fixtures are SVD clips under the same licence.
