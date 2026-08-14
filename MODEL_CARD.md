# Model Card — `lsm_model3`

This documents the actual model checked into `lsm_model3/`, reverse-engineered from the SavedModel itself (`model.summary()`, `model.get_config()`, and the optimizer state Keras saved alongside the weights) — not copied from prior documentation. Where prior docs disagree with what the artifact actually contains, that's called out explicitly below.

## Architecture

The model is a **Bidirectional LSTM**, not a CNN. Verified by loading `lsm_model3/` and calling `model.summary()`:

```
Model: "model_4"
_________________________________________________________________
 Layer (type)                Output Shape              Param #
=================================================================
 input_3 (InputLayer)        [(None, 128, 128)]        0
 bidirectional_4 (Bidirecti  (None, 256)               263168
 onal)
 dense_4 (Dense)             (None, 3)                 771
=================================================================
Total params: 263,939 (1.01 MB)
Trainable params: 263,939
```

| Layer | Detail |
|---|---|
| Input | `(None, 128, 128)` — a sequence of 128 timesteps, 128 features each |
| `bidirectional_4` | `Bidirectional(LSTM(units=128))`, `merge_mode="concat"` → 256-dim output. 263,168 params = 2 × 4 × (128×128 + 128×128 + 128), the standard LSTM gate-parameter count, doubled for the two directions. |
| `dense_4` | `Dense(3, activation="softmax")`, 771 params = (256 + 1) × 3 |

Every prior description of this model — this repo's own `reports/PROJECT_REPORT.md`, the sibling reference implementation's README, and earlier drafts of this project's own README — calls it "a CNN (Conv2D + MaxPooling + Dense)". That's wrong: there are zero convolutional layers in the actual artifact. `model.py` still imports `Conv2D`, `MaxPooling2D`, `Dense`, `Dropout`, `BatchNormalization` from `keras.layers` — none of them are used anywhere in the file. That's dead code, almost certainly left over from an earlier CNN-based iteration of this pipeline before it was swapped for the LSTM model that's actually checked in now (the model's own name, `lsm_model3`, reads as "LSTM model, version 3").

## Training configuration

TensorFlow's SavedModel format persists the optimizer state alongside the weights, so this much is recoverable directly from the artifact (`model.optimizer.get_config()`, `model.loss`):

| | |
|---|---|
| Optimizer | Adam — `lr=0.001`, `beta_1=0.9`, `beta_2=0.999`, `epsilon=1e-7` (Keras defaults; no evidence of custom tuning) |
| Loss | `sparse_categorical_crossentropy` (integer-encoded labels, not one-hot) |
| Tracked metric | `accuracy` |
| Classes | `0: Healthy`, `1: Laryngitis`, `2: Vocal Polyp` (`model.py::label_mapping`) |

## What's not recoverable

There is no training script, no notebook, and no dataset in this repository or its git history (checked — `git log --all -- '*train*'` and a full-tree search for `.ipynb` files both come back empty). The SavedModel was trained elsewhere and checked in as a finished artifact; the earliest commit touching it (`22b576c`) already contains the finished weights, and a later commit (`35c713a`) just moves them onto Git LFS. That means the following are genuinely unknown from this repo alone, and shouldn't be claimed:

- Dataset source, size, or class balance
- Train/validation/test split
- Number of epochs, batch size, or final accuracy/loss
- Any data augmentation or preprocessing used at training time beyond what `extract_audio_features()` does at inference time (which is assumed to mirror it, not verified to)

## A real shape mismatch, currently silently tolerated

`model.py::extract_audio_features()` builds `model_input = mel_spec_db.reshape(1, 128, 128, 1)` — a 4-D array — and passes it straight to `base_model.predict(model_input)`. The model's actual input contract is 3-D, `(None, 128, 128)`. Reproduced directly:

```python
>>> m.predict(np.random.rand(1, 128, 128, 1).astype("float32"), verbose=0).shape
(1, 3)   # works — Keras silently tolerates the extra trailing size-1 dim
```

It works, but it's not a clean contract, and it's the kind of thing that stops working silently on a future TensorFlow/Keras upgrade. Worth tightening to `reshape(1, 128, 128)` to match what the model actually declares.

## Failure mode: a bad model load isn't guarded downstream

`model.py` loads the model at import time and catches a failure:

```python
try:
    base_model = load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {str(e)}")
    base_model = None
```

but the prediction call later (`base_model.predict(...)`) never checks for `None`. If the load fails — a missing LFS object being the realistic cause, since the weights are Git-LFS-tracked and a clone without `git-lfs` installed checks out pointer files instead of real weights — the app starts fine and looks healthy (`/health` doesn't touch the model), then every `/analyze` call fails with an `AttributeError` surfaced as a generic 500, instead of the server refusing to start in the first place.

## Retraining / replacing the model

Not part of this repository — there's no training pipeline here to run. To ship a new model: keep the same input contract (a 128×128 mel-spectrogram, whatever rank you settle on) and the same 3-class softmax output in the same class order, drop the new SavedModel into `lsm_model3/`, and validate it externally before shipping — there's no accuracy/regression check in this repo that would catch a worse model automatically.
