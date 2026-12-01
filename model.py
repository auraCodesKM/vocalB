"""VocalWell inference + report.

Model: logistic regression on 11 Praat voice measures of a sustained /a/ (models/praat11_lr.joblib),
trained on the Saarbruecken Voice Database (SVD), classes Healthy / Laryngitis / Vocal Polyp.
Held-out test (169 speakers, evaluated once): 3-class balanced accuracy 0.51 (95% CI 0.37-0.64).
Research prototype, not a diagnostic device. See MODEL_CARD.md.
"""
import io
import json
import logging
import os
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from voice_features import FEATURE_NAMES, AudioValidationError, load_and_measure  # noqa: E402,F401

logger = logging.getLogger("vocalwell-backend")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "praat11_lr.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "model_meta.json")
LOGO_PATH = os.path.join(BASE_DIR, "assets", "vocalwell_logo.png")

label_mapping = {0: "Healthy", 1: "Laryngitis", 2: "Vocal Polyp"}

# Loaded once at import; a missing/incompatible model fails the worker at startup, not on the first request.
model = joblib.load(MODEL_PATH)
META = json.load(open(META_PATH))
TEMPERATURE = float(META["temperature"])
assert META["classes"] == [label_mapping[i] for i in range(3)], "class order mismatch"
assert META["feature_names"] == FEATURE_NAMES, "feature order mismatch"

# Commonly cited MDVP reference thresholds (Kay Elemetrics) for the two perturbation measures.
MDVP_THRESHOLDS = {"jitter_local": 1.04, "shimmer_local": 3.81}  # percent


def calibrated_probabilities(measures):
    """Class probabilities after temperature scaling (temperature fitted on development data only)."""
    x = np.array([[measures[n] for n in FEATURE_NAMES]], dtype=np.float32)
    x = np.where(np.isfinite(x), x, np.nan)  # undefined Praat values -> median-imputed by the pipeline
    p = model.predict_proba(x)[0]
    z = np.log(np.clip(p, 1e-9, 1.0)) / TEMPERATURE
    e = np.exp(z - z.max())
    return e / e.sum()


def risk_from_confidence(confidence_pct):
    """Same thresholds as before (>80 high, >60 moderate), now on the calibrated probability."""
    return "high" if confidence_pct > 80 else "moderate" if confidence_pct > 60 else "low"


def _save_plot(confidence_scores, timestamp):
    plt.figure(figsize=(10, 6))
    labels = list(confidence_scores.keys())
    probs = list(confidence_scores.values())
    palette = {"Healthy": "#2ecc71", "Laryngitis": "#e74c3c", "Vocal Polyp": "#f1c40f"}
    plt.bar(labels, probs, color=[palette[label] for label in labels])
    plt.title("Prediction Confidence (research prototype, not a diagnosis)")
    plt.ylabel("Confidence (%)")
    plt.ylim(0, 100)
    plot_filename = f"analysis_plot_{timestamp}.png"
    plt.savefig(os.path.join("./plots", plot_filename), dpi=150, bbox_inches="tight")
    plt.close()
    return plot_filename


def _fig_to_image(fig, width, height):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width, height=height)


def _measure_rows(m):
    """(parameter, value, unit, SVD healthy median, SVD pathological medians) using real Praat values."""
    med = META["svd_class_medians"]
    pct = {"jitter_local", "jitter_rap", "jitter_ppq5", "shimmer_local", "shimmer_apq3", "shimmer_apq5"}

    def f(name, value):
        if value is None or not np.isfinite(value):
            return "n/a"
        return f"{value * 100:.2f}" if name in pct else f"{value:.2f}"

    spec = [("Fundamental frequency (mean)", "f0_mean", "Hz"), ("Fundamental frequency (SD)", "f0_sd", "Hz"),
            ("Jitter (local)", "jitter_local", "%"), ("Jitter (RAP)", "jitter_rap", "%"), ("Jitter (PPQ5)", "jitter_ppq5", "%"),
            ("Shimmer (local)", "shimmer_local", "%"), ("Shimmer (local, dB)", "shimmer_localdb", "dB"),
            ("Shimmer (APQ3)", "shimmer_apq3", "%"), ("Shimmer (APQ5)", "shimmer_apq5", "%"),
            ("Harmonics-to-noise ratio", "hnr_db", "dB"), ("Voiced frames", "voiced_frac", "fraction")]
    rows = [["Parameter", "Value", "Unit", "SVD healthy median", "SVD laryngitis / polyp median"]]
    for label, name, unit in spec:
        rows.append([label, f(name, m.get(name)), unit, f(name, med["Healthy"][name]),
                     f"{f(name, med['Laryngitis'][name])} / {f(name, med['Vocal Polyp'][name])}"])
    return rows


def _findings(m):
    """Plain-language statements derived from the measured values (not from the class label)."""
    out = []
    j, s, h = m["jitter_local"] * 100, m["shimmer_local"] * 100, m["hnr_db"]
    for name, val, label in (("jitter_local", j, "Jitter (local)"), ("shimmer_local", s, "Shimmer (local)")):
        if np.isfinite(val):
            thr = MDVP_THRESHOLDS[name]
            rel = "above" if val > thr else "within"
            out.append(f"{label} is {val:.2f}%, {rel} the commonly cited MDVP threshold of {thr:.2f}%.")
    if np.isfinite(h):
        hm = META["svd_class_medians"]["Healthy"]["hnr_db"]
        out.append(f"Harmonics-to-noise ratio is {h:.1f} dB (healthy SVD median {hm:.1f} dB; lower means a noisier voice).")
    out.append(f"{m['voiced_s']:.1f} s of voiced sound was analysed out of a {m['duration_s']:.1f} s recording.")
    return out


def generate_report(prediction_result, features, waveform=None, sr=None):
    """PDF report with the real Praat measurements, the model output and its measured performance."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SectionHeader", parent=styles["Heading1"], fontSize=14, spaceBefore=15,
                              spaceAfter=10, backColor=colors.HexColor("#E8F5E9"), textColor=colors.black))
    styles.add(ParagraphStyle(name="Disclaimer", parent=styles["Normal"], fontSize=8,
                              textColor=colors.HexColor("#666666"), alignment=1, spaceBefore=20))
    title = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=20, alignment=1, textColor=colors.HexColor("#2C3E50"))
    el = []
    if os.path.exists(LOGO_PATH):
        header = Table([[Image(LOGO_PATH, width=1.5 * inch, height=0.75 * inch), Paragraph("VOICE ANALYSIS REPORT", title)]],
                       colWidths=[2 * inch, 4 * inch])
        header.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        el.append(header)
    else:
        el.append(Paragraph("VOICE ANALYSIS REPORT", title))
    el.append(Paragraph("Research prototype, not a diagnostic device.", styles["Normal"]))
    el.append(Spacer(1, 12))

    el.append(Paragraph("Result", styles["SectionHeader"]))
    probs = prediction_result["all_probabilities"]
    el.append(Paragraph(f"Analysis date: {datetime.now().strftime('%Y-%m-%d')}<br/>"
                        f"Model output: <b>{prediction_result['predicted_class']}</b> "
                        f"({prediction_result['confidence']:.1f}% calibrated probability)<br/>"
                        + ", ".join(f"{k}: {v:.1f}%" for k, v in probs.items()), styles["Normal"]))

    el.append(Paragraph("Acoustic measurements (Praat)", styles["SectionHeader"]))
    t = Table(_measure_rows(features), colWidths=[150, 60, 50, 105, 150])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F5E9")),
                           ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
                           ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8F8F8")])]))
    el.append(t)
    el.append(Spacer(1, 10))
    for line in _findings(features):
        el.append(Paragraph("&bull; " + line, styles["Normal"]))
    el.append(Paragraph("If hoarseness lasts more than two weeks, see an ENT specialist.", styles["Normal"]))

    el.append(Paragraph("About the model", styles["SectionHeader"]))
    perf = META["performance"]
    el.append(Paragraph(
        "Logistic regression on 11 Praat measures of a sustained vowel, trained on the Saarbruecken Voice Database "
        "(German speakers, clinic recordings). On held-out speakers (169 speakers, evaluated once) it reached a "
        f"3-class balanced accuracy of {perf['balanced_accuracy_3class']:.2f} "
        f"(95% CI {perf['balanced_accuracy_3class_ci95'][0]:.2f}-{perf['balanced_accuracy_3class_ci95'][1]:.2f}; chance 0.33). "
        f"Recall: Healthy {perf['recall']['Healthy']:.2f}, Laryngitis {perf['recall']['Laryngitis']:.2f}, "
        f"Vocal Polyp {perf['recall']['Vocal Polyp']:.2f} (only 9 polyp cases). Healthy vs any pathology: balanced accuracy "
        f"{perf['healthy_vs_pathological_balanced_accuracy']:.2f}, sensitivity {perf['sensitivity_pathological']:.2f}, "
        f"specificity {perf['specificity_pathological']:.2f}. Browser and phone microphones differ from the training "
        "recordings, so real-world accuracy may be lower.", styles["Normal"]))

    if waveform is not None and sr:
        el.append(PageBreak())
        el.append(Paragraph("Signal", styles["SectionHeader"]))
        fig = plt.figure(figsize=(10, 3))
        tt = np.arange(len(waveform)) / sr
        plt.plot(tt, waveform, color="#3498db", linewidth=0.5)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Waveform")
        el.append(_fig_to_image(fig, 450, 150))
        fig = plt.figure(figsize=(10, 4))
        plt.specgram(waveform, NFFT=1024, Fs=sr, noverlap=768, cmap="magma")
        plt.ylim(0, 5000)
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.title("Spectrogram")
        el.append(_fig_to_image(fig, 450, 200))

    el.append(Paragraph("DISCLAIMER: VocalWell is a research prototype, not a diagnostic device. It does not replace "
                        "examination by a qualified clinician.", styles["Disclaimer"]))
    doc.build(el)
    buffer.seek(0)
    return buffer


def predict_with_interpretable_probabilities(audio_file_path, timestamp=None):
    """Decode, validate, measure, classify, plot, report.
    Returns (class label, risk level, PDF buffer, plot filename).
    Raises AudioValidationError (bad input) or other exceptions; app.py turns them into a 4xx JSON error."""
    timestamp = timestamp or int(datetime.now().timestamp())
    measures, waveform, sr = load_and_measure(audio_file_path)
    p = calibrated_probabilities(measures)
    predicted = int(np.argmax(p))
    confidence_scores = dict(sorted({label_mapping[i]: float(v * 100) for i, v in enumerate(p)}.items(),
                                    key=lambda kv: kv[1], reverse=True))
    plot_filename = _save_plot(confidence_scores, timestamp)
    result = {"predicted_class": label_mapping[predicted], "confidence": confidence_scores[label_mapping[predicted]],
              "all_probabilities": confidence_scores}
    pdf_buffer = generate_report(result, measures, waveform, sr)
    risk_level = risk_from_confidence(result["confidence"])
    logger.info("prediction=%s confidence=%.1f voiced_s=%.2f", result["predicted_class"], result["confidence"], measures["voiced_s"])
    return label_mapping[predicted], risk_level, pdf_buffer, plot_filename
