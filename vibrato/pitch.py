import librosa
import numpy as np

SR = 22050
HOP = 512
FRAME = 2048
# Bass low E is ~82 Hz and soprano high C is ~1047 Hz; C2..C6 leaves a little headroom.
FMIN = librosa.note_to_hz("C2")
FMAX = librosa.note_to_hz("C6")


def load_audio(src, sr=SR):
    """Load any file/file-like librosa can read as mono float32 at `sr`."""
    y, _ = librosa.load(src, sr=sr, mono=True)
    return y


def track(y, sr=SR, hop=HOP, fmin=FMIN, fmax=FMAX):
    """Run pYIN over a mono signal.

    Returns (times, f0, voiced_prob). f0 is in Hz with NaN for unvoiced frames.
    """
    f0, _, prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, frame_length=FRAME, hop_length=hop
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    return times, f0, prob


def to_midi(hz):
    hz = np.asarray(hz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return librosa.hz_to_midi(hz)


def note_name(hz):
    """Nearest equal-tempered note, e.g. 440 -> 'A4'. NaN/0 -> '-'."""
    if not np.isfinite(hz) or hz <= 0:
        return "-"
    return librosa.hz_to_note(hz, unicode=False)


def midi_name(m):
    return librosa.midi_to_note(int(round(m)), unicode=False)


def cents_off(hz):
    """Deviation from the nearest note in cents, in [-50, 50]."""
    m = to_midi(hz)
    return 100 * (m - np.round(m))


def cents(hz, ref_hz):
    return 1200 * np.log2(np.asarray(hz, dtype=float) / ref_hz)


def note_range(f0, lo=5, hi=95):
    """Low / median / high sung MIDI pitch using percentiles so stray frames don't count."""
    m = to_midi(f0)
    m = m[np.isfinite(m)]
    if m.size == 0:
        return None
    return tuple(float(v) for v in np.percentile(m, [lo, 50, hi]))
