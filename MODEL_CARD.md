# Model Card: `praat11_lr`

## Overview
`models/praat11_lr.joblib` is a scikit-learn pipeline: `SimpleImputer(median)` → `StandardScaler` → `LogisticRegression(C=1, class_weight="balanced")`.
- **Input:** 11 Praat voice measures of a sustained /a/ (listed in `models/model_meta.json` and `voice_features.py`).
- **Output:** probabilities for `0: Healthy`, `1: Laryngitis`, `2: Vocal Polyp`. The class order is unchanged from the previous model.
- **Calibration:** temperature scaling with T = 0.847, fitted on development out-of-fold predictions only.
  - In CV it lowered expected calibration error (ECE) from 0.106 to 0.084.
  - On the held-out test it did **not** help: ECE 0.123 raw vs 0.136 scaled.
  - `RiskLevel` uses the scaled probability. Treat the probabilities as rough.
- **Size:** 2.2 KB. It was pickled with scikit-learn 1.9.1, numpy 2.5.5 and joblib 1.6.0, and those exact versions are pinned in `requirements.txt`.

It replaces `lsm_model3` (TensorFlow BiLSTM on a 128×128 mel-spectrogram). That model scored at chance on the training database and never predicted Laryngitis.

**Research prototype, not a diagnostic device.**

## Data
- **Database:** Saarbrücken Voice Database (Pützer & Barry, Saarland University), CC BY 4.0, from Zenodo record 16874898.
- **Recordings:** sustained /a/ at normal pitch, 50 kHz.
- **Sessions:** 868 in total: Healthy 687, Laryngitis 138, Vocal Polyp 43. Two sessions listed under two classes were removed.
- **Language and setting:** German speakers, clinic recordings from 1997–2004.

## Evaluation
- **Splits:** speaker-independent. 169 speakers (174 sessions: 138 / 27 / 9) were held out before modelling and **evaluated once**. Model selection used 5-fold speaker-grouped cross-validation on the remaining 694 sessions.
- **Selection rule (pre-registered):** the simplest model within 1 SD of the best CV mean. This model scored 0.517 ± 0.076 CV balanced accuracy.

| Held-out test | Value | 95% CI (speaker bootstrap) |
|---|---|---|
| Balanced accuracy, 3-class (chance 0.333) | 0.511 | 0.375–0.637 |
| Macro-F1 | 0.458 | 0.355–0.552 |
| Recall Healthy / Laryngitis / Vocal Polyp | 0.717 / 0.481 / 0.333 | 0.64–0.79 / 0.24–0.69 / 0.00–0.67 |
| Healthy vs pathological, balanced accuracy | 0.699 | 0.621–0.769 |
| Sensitivity / specificity (pathological) | 0.861 / 0.536 | |
| Balanced accuracy, age 30–75 only (n = 65) | 0.462 | |

**Previous model on the same 174 sessions:** balanced accuracy 0.383 and 58 sessions correct, against 115 for this model.
- McNemar p = 3e-9.
- The paired balanced-accuracy difference is +0.13, 95% CI −0.05 to +0.27. It is not significant on its own, because only 9 polyp sessions are in the test set.

**Test confusion matrix** (rows = true, columns = predicted H / L / P):
- Healthy: 99 / 28 / 11
- Laryngitis: 9 / 13 / 5
- Polyp: 2 / 4 / 3

## Limitations
- **Age and sex confound:** healthy SVD speakers are much younger (median 22.6 y vs 51.6 / 56.3 y) and more often female. An age+sex-only baseline reached 0.46 CV balanced accuracy. Within ages 30–75, this model reached 0.45 in CV against 0.28 for age+sex, so the voice measures add signal beyond age, but less than the overall number suggests.
- **Domain shift:** trained on clinic recordings of about 1–2 s. The app records 3–8 s through browser or phone microphones, and codecs (Opus, AAC) and room noise change jitter/shimmer/HNR. No external validation exists.
- **Small minority class:** 43 polyp sessions in total, 9 in test.
- **Labels:** these are database pathology tags. Some "polyp" sessions are post-surgery.
- **Input scope:** one sustained vowel only. A model using a full SVD session (13 recordings) did better in cross-validation (healthy-vs-pathological AUC 0.91), but that is not what the app captures, and it was never run on the test set.
- **Input gate:** recordings with less than 1 s of voiced sound are rejected. A severely dysphonic voice may therefore be turned away rather than scored.

## Updating the model
1. Keep the 11-feature input contract and the class order, or update `model_meta.json`, which is checked at import.
2. Re-run `tests/test_api.py`. Its parity test compares raw probabilities against `tests/fixtures/reference.json`.
3. Validate any new weights on held-out speakers before shipping.
