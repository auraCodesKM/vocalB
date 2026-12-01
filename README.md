# VocalWell Backend

A Flask API that turns a short recording of a sustained "aaah" into a voice-pathology screening result:
- Praat voice measures (jitter, shimmer, HNR, F0)
- a logistic-regression classifier (Healthy / Laryngitis / Vocal Polyp)
- a PDF report
- a SQLite history of every analysis

**Research prototype, not a diagnostic device.** The model was trained and tested on one German clinical database. Measured performance is modest (see below), and browser or phone microphones differ from the training recordings.

## How a request moves through it

1. **Upload:** `POST /analyze` receives the recording in the multipart field `audio`. It can be a `.wav` upload or a browser recording (`.webm`, `.ogg`, `.m4a`).
2. **Decode:** `voice_features.py` converts any format to mono 16-bit PCM WAV with ffmpeg.
3. **Validate:** the input is rejected with HTTP 400 `{"error": ...}` if it is:
   - silent (< −45 dBFS) or clipped (> 0.5% of samples at full scale);
   - below a 16 kHz sample rate, longer than 60 s, or with less than 1 s of voiced sound;
   - not decodable.
4. **Measure:** Praat (via `praat-parselmouth`) computes 11 measures:
   - F0 mean and SD;
   - jitter local, RAP and PPQ5;
   - shimmer local, local dB, APQ3 and APQ5;
   - HNR;
   - voiced-frame fraction.

   These are the same settings the model was trained with.
5. **Classify:** `models/praat11_lr.joblib` (imputer → scaler → logistic regression) outputs 3 class probabilities. These are temperature-scaled (T = 0.85, fitted on development data only). `RiskLevel` comes from the calibrated probability of the top class: > 80% high, > 60% moderate, else low.
6. **Report and respond:** a confidence chart (PNG) and a 2-page PDF are written. The PDF holds the real Praat values, the SVD reference medians, the model's measured performance, and the disclaimer. The result is stored in SQLite and returned.

## Model performance (held-out test, evaluated once)
Trained on the Saarbrücken Voice Database (SVD, CC BY 4.0): sustained /a/, 694 development sessions. It was evaluated on 169 held-out speakers (174 sessions) that were never used for training or model selection. Training code and full report: `vocalwell-retrain` (not part of this repo).

| Metric | This model | Previous model (`lsm_model3`), same speakers |
|---|---|---|
| 3-class balanced accuracy (chance 0.33) | **0.51** (95% CI 0.37–0.64) | 0.38 |
| Recall: Healthy / Laryngitis / Vocal Polyp | 0.72 / 0.48 / 0.33 (polyp: 3 of 9) | — |
| Healthy vs any pathology: balanced accuracy | 0.70 (95% CI 0.62–0.77) | — |
| Sensitivity / specificity (any pathology) | 0.86 / 0.54 | — |

- **Old vs new, paired on the same speakers:**
  - More sessions correct: 115 vs 58 of 174 (McNemar p = 3e-9).
  - The balanced-accuracy gain is +0.13, but its 95% CI is −0.05 to +0.27, so it isn't conclusive on its own.
  - Healthy-vs-pathological AUC improves by +0.28 (95% CI 0.16 to 0.40).
- **Known confound:** in SVD, healthy speakers are much younger than patients (median age 23 vs 52–56). Within ages 30–75 the 3-class balanced accuracy is lower (0.46 on test). See MODEL_CARD.md.

## Latency (same MacBook, M3 CPU, Flask test client, full `/analyze` including PDF)
| | Previous (`lsm_model3`, TensorFlow) | This version |
|---|---|---|
| Cold start (import + model load + first request, median of 5) | 6.88 s | **1.20 s** |
| 1.7 s `.wav`, warm, p50 / p95 (n = 30) | 1,961 / 2,129 ms | **344 / 388 ms** |
| 5 s browser `.webm`, warm, p50 / p95 (n = 30) | 2,657 / 2,894 ms | **592 / 663 ms** |

## Running it
Needs Python 3.12 and ffmpeg.

```bash
brew install ffmpeg                       # macOS
sudo apt-get install ffmpeg               # Ubuntu/Debian
git clone https://github.com/auraCodesKM/vocalB.git && cd vocalB
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py                             # http://localhost:7860
```

Docker: `docker build -t vocalwell-backend . && docker run -p 7860:7860 vocalwell-backend`.

Tests: `pip install -r requirements-dev.txt && python -m pytest tests -q`. The suite covers:
- the /analyze contract on 3 SVD wavs and on webm/ogg/m4a;
- rejection of silence, short voice, clipping and non-audio input;
- prediction parity with the research pipeline;
- the other routes.

## Endpoints
| Method | Path | Does |
|---|---|---|
| `POST` | `/analyze` | Upload a recording (field `audio`), get the result |
| `GET` | `/analyses` | List past analyses, newest first |
| `GET` | `/analyses/{id}` | One analysis by id |
| `GET` | `/plot/{name}` | The confidence bar chart (PNG) |
| `GET` | `/report/{name}` | The PDF report; add `?download=true` to force a download |
| `GET` | `/health`, `/ping`, `/` | Liveness and info |

```bash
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
On bad input the response is HTTP 400 with `{"error": "Could not process audio file: <reason>"}`.

## Layout
```
vocalB/
├── app.py              Flask routes, CORS, logging, DB wiring
├── model.py            classification, calibration, plot + PDF report
├── voice_features.py   ffmpeg decode, input validation, Praat measures
├── db.py               SQLite: init / insert / list / get
├── models/             praat11_lr.joblib (sklearn 1.9.1) + model_meta.json
├── tests/              pytest suite + fixtures (SVD clips, CC BY 4.0)
├── MODEL_CARD.md       data, evaluation, limitations
├── requirements.txt    pinned runtime deps (requirements-dev.txt: pytest)
├── Dockerfile          python:3.12-slim + ffmpeg, gunicorn on 7860
├── Procfile, railway.toml, render.yaml
├── assets/             logo used in the PDF header
├── plots/, reports/    sample outputs from the previous model, kept for reference
```

## Deploying
**Hugging Face Spaces:** the Dockerfile installs ffmpeg and starts gunicorn on port 7860. Model and test-fixture binaries are tracked with Git LFS.

**Railway / Render:** `render.yaml` now asks for Python 3.12.9. scikit-learn 1.9.1 needs Python 3.11 or newer.

---

Frontend: [auraCodesKM/VocalF](https://github.com/auraCodesKM/VocalF), the Next.js client for recording, dashboard and reports.
