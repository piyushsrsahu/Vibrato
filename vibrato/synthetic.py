"""Synthetic training data.

Real labelled singing (e.g. VocalSet) is several GB, so the bundled models are
trained on audio from a simple source-filter voice model and on simulated
pitch-error contours. train.py can retrain the voice model on real files.
"""

import numpy as np
from scipy.signal import lfilter

from .pitch import HOP, SR

VOICE_TYPES = ["bass", "tenor", "alto", "soprano"]
QUALITY = ["steady", "wobbly", "off-key"]

# comfortable classical ranges as MIDI numbers (E2-E4, C3-C5, F3-F5, C4-C6)
RANGES = {"bass": (40, 64), "tenor": (48, 72), "alto": (53, 77), "soprano": (60, 84)}

# Peterson & Barney style formants for an adult male; other voices scale the
# whole set up (shorter vocal tract).
VOWELS = {
    "a": (730, 1090, 2440),
    "e": (530, 1840, 2480),
    "i": (270, 2290, 3010),
    "o": (570, 840, 2410),
    "u": (300, 870, 2240),
}
TRACT = {"bass": 0.92, "tenor": 1.0, "alto": 1.12, "soprano": 1.2}


def _formant(x, f, bw, sr):
    r = np.exp(-np.pi * bw / sr)
    a = [1, -2 * r * np.cos(2 * np.pi * f / sr), r * r]
    return lfilter([1 - r], a, x)


def voice(kind, seconds=3.0, sr=SR, rng=None):
    """A short sung scale inside the voice type's range, with vibrato."""
    rng = rng or np.random.default_rng()
    lo, hi = RANGES[kind]
    n = int(seconds * sr)
    k = int(rng.integers(4, 9))
    # The app asks for a slow scale over the comfortable range, so clips cover
    # half to all of it rather than a few random notes.
    width = (hi - lo) * rng.uniform(0.5, 1.0)
    start = rng.uniform(lo, hi - width)
    notes = np.linspace(start, start + width, k) + rng.normal(0, 0.3, k)
    if rng.random() < 0.5:
        notes = notes[::-1]
    midi = np.repeat(notes, int(np.ceil(n / k)))[:n]
    # portamento between notes, then vibrato and a bit of slow jitter
    glide = int(0.05 * sr)
    midi = np.convolve(np.pad(midi, glide, mode="edge"), np.ones(glide) / glide, mode="same")[
        glide:-glide
    ]
    t = np.arange(n) / sr
    midi = midi + rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * t)
    midi = midi + 0.1 * np.cumsum(rng.normal(0, 1, n)) / np.sqrt(sr)
    f0 = 440.0 * 2 ** ((midi - 69) / 12)

    phase = 2 * np.pi * np.cumsum(f0) / sr
    tilt = rng.uniform(1.0, 1.6)
    src = np.zeros(n)
    for h in range(1, int(0.45 * sr / f0.min()) + 1):
        src += np.where(h * f0 < 0.45 * sr, np.sin(h * phase) / h**tilt, 0)

    scale = TRACT[kind] * rng.uniform(0.95, 1.05)
    y = src
    for f, bw in zip(VOWELS[rng.choice(list(VOWELS))], (90, 110, 170)):
        y = _formant(y, f * scale, bw, sr)
    y = y + rng.normal(0, 0.02 * np.abs(y).max(), n)

    env = np.minimum(1, np.minimum(t, t[::-1]) / 0.05)
    y = y * env
    return (rng.uniform(0.1, 0.6) * y / np.abs(y).max()).astype(np.float32)


def error_contour(kind, n=None, rate=SR / HOP, rng=None):
    """Simulated per-frame cents error of a take (what scoring.Result.cents holds)."""
    rng = rng or np.random.default_rng()
    n = n or int(rng.integers(60, 600))
    t = np.arange(n) / rate
    c = rng.normal(0, rng.uniform(3, 12), n)
    c = np.convolve(c, np.ones(3) / 3, mode="same")  # pYIN's HMM smooths frame noise
    sign = rng.choice([-1, 1])

    # class boundaries overlap on purpose (a 45-cent bias is borderline in real life too)
    if kind == "steady":
        c += rng.uniform(-40, 40)
        c += rng.uniform(0, 15) * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t)
        if rng.random() < 0.5:  # healthy vibrato is fast and still counts as steady
            c += rng.uniform(10, 70) * np.sin(2 * np.pi * rng.uniform(4.5, 7.0) * t)
    elif kind == "wobbly":
        c += rng.uniform(-30, 30)
        if rng.random() < 0.6:
            amp = rng.uniform(35, 130) * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t))
            c += amp * np.sin(2 * np.pi * rng.uniform(1.2, 4.5) * t + rng.uniform(0, 6.3))
        else:  # aimless wandering around the note
            walk = np.cumsum(rng.normal(0, 1, n))
            walk = np.convolve(walk - walk.mean(), np.ones(8) / 8, mode="same")
            c += rng.uniform(45, 120) * walk / (walk.std() + 1e-9)
    elif kind == "off-key":
        if rng.random() < 0.6:
            c += sign * rng.uniform(45, 200)
        else:  # starts close, drifts away (common when the singer tires)
            c += sign * np.linspace(rng.uniform(0, 30), rng.uniform(70, 220), n)
        if rng.random() < 0.3:
            c += rng.uniform(10, 40) * np.sin(2 * np.pi * rng.uniform(4.8, 7.0) * t)
    else:
        raise ValueError(kind)

    # scoops at note changes
    for _ in range(int(rng.integers(0, n // 40 + 1))):
        p, w = int(rng.integers(n)), int(rng.integers(2, 6))
        c[p : p + w] += rng.choice([-1, 1]) * rng.uniform(40, 150)
    return c
