import librosa
import numpy as np

from . import pitch

N_MFCC = 13
VOICE_FEATURES = (
    ["pitch_p5", "pitch_p50", "pitch_p95"]
    + [f"mfcc{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"mfcc{i}_std" for i in range(1, N_MFCC + 1)]
)
STABILITY_FEATURES = [
    "mean",
    "abs_mean",
    "median_abs",
    "std",
    "trend_std",
    "wobble_std",
    "wobble_rate",
    "jitter",
    "frac_in_tune",
]


def voice_features(y, sr=pitch.SR, f0=None):
    """Pitch range percentiles + MFCC mean/std over voiced frames (29 values)."""
    if f0 is None:
        _, f0, _ = pitch.track(y, sr)
    voiced = np.isfinite(f0)
    if voiced.sum() < 10:
        raise ValueError("Not enough voiced audio to estimate the voice type.")
    lo, mid, hi = np.percentile(pitch.to_midi(f0[voiced]), [5, 50, 95])

    # c0 is just loudness / mic gain, so it's dropped
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC + 1, n_fft=pitch.FRAME, hop_length=pitch.HOP
    )[1:]
    n = min(mfcc.shape[1], len(f0))
    mfcc = mfcc[:, :n][:, voiced[:n]]
    return np.concatenate([[lo, mid, hi], mfcc.mean(axis=1), mfcc.std(axis=1)])


def stability_features(cents, rate=pitch.SR / pitch.HOP):
    """Summary of a cents-error contour, used to tell steady / wobbly / off-key."""
    c = np.asarray(cents, dtype=float)
    # Half-second moving average = slow drift. What's left over is vibrato or
    # wobble; its dominant frequency separates the two (vibrato is ~5-7 Hz).
    k = min(len(c), max(3, int(0.5 * rate)))
    trend = np.convolve(np.pad(c, k, mode="edge"), np.ones(k) / k, mode="same")[k:-k]
    resid = c - trend

    spec = np.abs(np.fft.rfft(resid * np.hanning(len(resid))))
    freqs = np.fft.rfftfreq(len(resid), 1 / rate)
    band = (freqs >= 0.5) & (freqs <= 12)
    rate_hz = freqs[band][np.argmax(spec[band])] if band.any() else 0.0

    return np.array(
        [
            c.mean(),
            abs(c.mean()),
            np.median(np.abs(c)),
            c.std(),
            trend.std(),
            resid.std(),
            rate_hz,
            np.mean(np.abs(np.diff(c))) if len(c) > 1 else 0.0,
            np.mean(np.abs(c) <= 50),
        ]
    )
