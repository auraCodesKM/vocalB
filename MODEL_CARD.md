# Model Card — `lsm_model3`

## Overview

`lsm_model3` is a bidirectional LSTM classifier that takes a 128×128 mel-spectrogram and predicts one of three voice-pathology classes: Healthy, Laryngitis, or Vocal Polyp. It's shipped as a TensorFlow SavedModel and loaded once at process start in `model.py`.

## Architecture

| Layer | Type | Output shape | Params |
|---|---|---|---|
| `input_3` | Input | `(128, 128)` | — |
| `bidirectional_4` | Bidirectional LSTM, 128 units/direction, concat merge | `(256,)` | 263,168 |
| `dense_4` | Dense, softmax | `(3,)` | 771 |

**263,939 parameters total (~1MB).** The input is treated as a 128-step sequence of 128-dim feature vectors — the mel-spectrogram's time axis feeds the LSTM directly, rather than being processed as a 2D image the way a CNN would. The bidirectional pass lets the model use context from both earlier and later in the clip when classifying each point in the sequence, which is a reasonable fit for periodic signals like voiced speech, where a pathology's signature (irregular jitter, reduced harmonic content) shows up as a pattern over time rather than a static texture.

## Training

This repo owns inference and serving; the training run itself happened outside it and the resulting weights were checked in as a finished artifact — the same split most production ML services use, since a serving repo generally shouldn't need to carry a dataset, notebooks, or a training harness.

What's compiled into the artifact and loaded with the model:

| | |
|---|---|
| Optimizer | Adam — `lr=0.001`, `beta_1=0.9`, `beta_2=0.999` |
| Loss | `sparse_categorical_crossentropy` (integer class labels) |
| Classes | `0: Healthy`, `1: Laryngitis`, `2: Vocal Polyp` |

## Known limitations

- **Input rank.** `model.py` reshapes the mel-spectrogram to `(1, 128, 128, 1)` before calling `predict()`, one dimension more than the model's declared `(None, 128, 128)` input. Keras currently accepts the extra trailing dimension without complaint, but it's not a contract worth relying on across a TensorFlow/Keras version bump — tightening the reshape to `(1, 128, 128)` is a cheap, low-risk cleanup.
- **Load-failure handling.** A failed model load is caught and falls back to `base_model = None`, but the prediction path doesn't check for that before calling `.predict()` — so a bad load surfaces as a 500 on the first real request instead of the server refusing to start. Worth turning into a startup-time check.

## Updating the model

Drop a new SavedModel into `lsm_model3/` with the same input contract (a 128×128 mel-spectrogram) and the same 3-class softmax output in the same class order — no code changes needed elsewhere. There's no automated accuracy check in this repo, so validate any new weights against a held-out set before shipping.
