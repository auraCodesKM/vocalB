"""API contract tests for POST /analyze and the other HF Space routes.

Fixtures (tests/fixtures): test1-3.wav are sustained /a/ recordings from the Saarbruecken Voice Database
(CC BY 4.0; Puetzer & Barry, Saarland University), one per class, from speakers held out of training.
test1.webm / .ogg / .m4a are test1.wav re-encoded with ffmpeg, like browser MediaRecorder uploads.
"""
import io
import json
import math
import os
import struct
import sys
import wave
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures"
KEYS = {"Class", "Prediction", "RiskLevel", "PlotPath", "ReportPath"}
CLASSES = {"Healthy", "Laryngitis", "Vocal Polyp"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Run the app from a scratch working directory so plots/reports/db don't touch the repo."""
    work = tmp_path_factory.mktemp("work")
    old = os.getcwd()
    os.chdir(work)
    sys.path.insert(0, str(REPO))
    import app as app_module
    app_module.app.config["TESTING"] = True
    app_module.app.root_path = str(work)  # send_file resolves relative paths against root_path (== /app in Docker)
    yield app_module.app.test_client()
    os.chdir(old)


def post(client, path, name=None, mimetype="audio/wav"):
    data = Path(path).read_bytes() if not isinstance(path, bytes) else path
    return client.post("/analyze", data={"audio": (io.BytesIO(data), name or Path(path).name, mimetype)},
                       content_type="multipart/form-data")


def wav_bytes(samples, sr=44100):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, int(s)))) for s in samples))
    return buf.getvalue()


def check_contract(client, r):
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert set(body) == KEYS
    assert body["Class"] in CLASSES
    assert body["RiskLevel"] in {"high", "moderate", "low"}
    if body["Class"] == "Healthy":
        assert body["Prediction"] == "Your voice appears to be healthy"
    else:
        assert body["Prediction"] == f"Your voice shows {body['RiskLevel']} indication of {body['Class']}"
    assert client.get(f"/plot/{body['PlotPath']}").status_code == 200
    rep = client.get(f"/report/{body['ReportPath']}")
    assert rep.status_code == 200 and rep.data[:4] == b"%PDF"
    return body


@pytest.mark.parametrize("name", ["test1.wav", "test2.wav", "test3.wav"])
def test_analyze_wav_fixtures(client, name):
    check_contract(client, post(client, FIX / name))


@pytest.mark.parametrize("name,mime", [("test1.webm", "audio/webm"), ("test1.ogg", "audio/ogg"), ("test1.m4a", "audio/mp4")])
def test_analyze_browser_formats(client, name, mime):
    check_contract(client, post(client, FIX / name, name=f"recording_123{Path(name).suffix}", mimetype=mime))


def test_browser_recording_named_wav_but_webm_inside(client):
    """Older frontend builds sent webm bytes named recording_*.wav; ffmpeg probes the content."""
    check_contract(client, post(client, FIX / "test1.webm", name="recording_123.wav"))


def test_wav_prediction_matches_research_pipeline():
    """Same features + model as the evaluated research pipeline: raw (uncalibrated) probabilities must match."""
    sys.path.insert(0, str(REPO))
    import numpy as np
    from model import FEATURE_NAMES, model
    from voice_features import load_and_measure
    ref = json.loads((FIX / "reference.json").read_text())
    for name, r in ref.items():
        m, _, _ = load_and_measure(str(FIX / name))
        p = model.predict_proba(np.array([[m[n] for n in FEATURE_NAMES]], dtype=np.float32))[0]
        assert np.allclose(p, r["raw_probabilities"], atol=1e-4), name


def test_silence_rejected(client):
    r = post(client, wav_bytes([0] * 44100 * 2), name="silence.wav")
    assert r.status_code == 400 and "silent" in r.get_json()["error"]


def test_too_short_voice_rejected(client):
    tone = [8000 * math.sin(2 * math.pi * 150 * i / 44100) for i in range(int(44100 * 0.5))]
    r = post(client, wav_bytes(tone), name="short.wav")
    assert r.status_code == 400 and "voice detected" in r.get_json()["error"]


def test_clipping_rejected(client):
    sq = [32767 if math.sin(2 * math.pi * 150 * i / 44100) > 0 else -32768 for i in range(44100 * 2)]
    r = post(client, wav_bytes(sq), name="clipped.wav")
    assert r.status_code == 400 and "clipped" in r.get_json()["error"]


def test_garbage_rejected(client):
    r = post(client, b"this is not audio", name="x.wav")
    assert r.status_code == 400 and set(r.get_json()) == {"error"}


def test_file_routes_reject_path_traversal(client):
    # A file next to reports/ and plots/ must not be reachable through them
    Path("secret.txt").write_text("do-not-serve")
    for route in ("/report/..%2Fsecret.txt", "/report/../secret.txt", "/plot/..%2Fsecret.txt"):
        r = client.get(route)
        assert r.status_code == 404 and b"do-not-serve" not in r.data


def test_same_second_requests_get_distinct_outputs(client):
    a = post(client, FIX / "test1.wav").get_json()
    b = post(client, FIX / "test1.wav").get_json()
    assert a["ReportPath"] != b["ReportPath"] and a["PlotPath"] != b["PlotPath"]


def test_missing_field_and_routes(client):
    assert client.post("/analyze", data={}, content_type="multipart/form-data").status_code == 400
    for route, code in (("/", 200), ("/health", 200), ("/ping", 200), ("/analyses", 200)):
        assert client.get(route).status_code == code
