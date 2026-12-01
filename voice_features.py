"""Audio decoding, input validation and Praat voice measures for the VocalWell model.

The 11 measures (and their Praat settings) are identical to the ones the model was trained on
(Saarbruecken Voice Database, sustained /a/): F0 mean/sd, jitter (local, rap, ppq5),
shimmer (local, local dB, apq3, apq5), mean HNR (cross-correlation) and voiced-frame fraction.
"""
import os
import subprocess
import tempfile
import wave

import numpy as np
import parselmouth
from parselmouth.praat import call

FEATURE_NAMES = ["f0_mean", "f0_sd", "jitter_local", "jitter_rap", "jitter_ppq5", "shimmer_local",
                 "shimmer_localdb", "shimmer_apq3", "shimmer_apq5", "hnr_db", "voiced_frac"]

# Input contract
MIN_SAMPLE_RATE = 16000
MAX_DURATION_S = 60.0
MIN_VOICED_S = 1.0            # at least 1 s of voiced (pitched) sound
SILENCE_DBFS = -45.0          # whole-clip RMS below this = silent
CLIP_LEVEL = 32767 * 0.999    # int16 full scale
MAX_CLIPPED_FRACTION = 0.005  # more than 0.5% of samples at full scale = clipped
PITCH_FLOOR, PITCH_CEILING = 75, 600


class AudioValidationError(ValueError):
    """The recording can't be scored; the message is safe to show to the user."""


def decode_to_wav(src_path):
    """Decode any container/codec ffmpeg understands (wav, webm, ogg, m4a, mp3...) to mono 16-bit PCM WAV
    at the original sample rate. Returns the path of a new temporary file (caller deletes it)."""
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src_path, "-vn", "-ac", "1", "-c:a", "pcm_s16le", out]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        os.remove(out)
        raise AudioValidationError("Audio decoding timed out")
    if r.returncode != 0 or os.path.getsize(out) <= 44:
        os.remove(out)
        raise AudioValidationError("Could not decode audio (unsupported or corrupt file)")
    return out


def read_wav(path):
    """Read a mono 16-bit PCM WAV (as written by decode_to_wav). Returns (int16 samples, sample rate)."""
    with wave.open(path, "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2")
    return data, sr


def validate(samples, sr):
    """Raise AudioValidationError for audio the model must not score."""
    if sr < MIN_SAMPLE_RATE:
        raise AudioValidationError(f"Sample rate {sr} Hz is below {MIN_SAMPLE_RATE} Hz")
    duration = len(samples) / sr if sr else 0.0
    if duration > MAX_DURATION_S:
        raise AudioValidationError(f"Recording is too long ({duration:.1f} s, max {MAX_DURATION_S:.0f} s)")
    if len(samples) == 0:
        raise AudioValidationError("Recording is empty")
    x = samples.astype(np.float64) / 32768.0
    rms_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    if rms_db < SILENCE_DBFS:
        raise AudioValidationError(f"Recording is silent or too quiet ({rms_db:.0f} dBFS)")
    clipped = float(np.mean(np.abs(samples.astype(np.int32)) >= CLIP_LEVEL))
    if clipped > MAX_CLIPPED_FRACTION:
        raise AudioValidationError(f"Recording is clipped ({clipped:.1%} of samples at full scale); move further from the microphone")


def praat_measures(samples, sr):
    """The 11 model features plus voiced duration. Raises AudioValidationError if < MIN_VOICED_S is voiced."""
    snd = parselmouth.Sound(samples.astype(np.float64) / 32768.0, sampling_frequency=sr)
    pitch = call(snd, "To Pitch", 0.0, PITCH_FLOOR, PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    voiced_s = len(voiced) * pitch.get_time_step()
    if voiced_s < MIN_VOICED_S:
        raise AudioValidationError(f"Only {voiced_s:.1f} s of voice detected; hold a steady 'aaah' for 3-5 seconds")
    pp = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    jitter = [call(pp, f"Get jitter ({k})", 0, 0, 0.0001, 0.02, 1.3) for k in ("local", "rap", "ppq5")]
    shimmer = [call([snd, pp], f"Get shimmer ({k})", 0, 0, 0.0001, 0.02, 1.3, 1.6)
               for k in ("local", "local_dB", "apq3", "apq5")]
    hnr = call(call(snd, "To Harmonicity (cc)", 0.01, PITCH_FLOOR, 0.1, 1.0), "Get mean", 0, 0)
    values = [np.mean(voiced), np.std(voiced), *jitter, *shimmer, hnr, len(voiced) / max(len(f0), 1)]
    m = {k: float(v) for k, v in zip(FEATURE_NAMES, values)}
    m["voiced_s"] = float(voiced_s)
    m["duration_s"] = len(samples) / sr
    return m


def load_and_measure(path):
    """Decode -> validate -> measure. Returns (measures dict, mono float waveform in [-1, 1], sample rate)."""
    wav = decode_to_wav(path)
    try:
        samples, sr = read_wav(wav)
    finally:
        os.remove(wav)
    validate(samples, sr)
    return praat_measures(samples, sr), samples.astype(np.float32) / 32768.0, sr
