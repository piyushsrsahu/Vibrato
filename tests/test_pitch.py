import numpy as np
import pytest
import soundfile as sf

from vibrato import pitch


def sine(freq, secs=1.0, sr=pitch.SR, amp=0.3):
    t = np.arange(int(secs * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize(
    "hz, name",
    [(440.0, "A4"), (261.63, "C4"), (450.0, "A4"), (455.0, "A#4"), (82.41, "E2")],
)
def test_note_name(hz, name):
    assert pitch.note_name(hz) == name


def test_note_name_handles_unvoiced():
    assert pitch.note_name(np.nan) == "-"
    assert pitch.note_name(0) == "-"


def test_cents_off():
    assert pitch.cents_off(440.0) == pytest.approx(0, abs=1e-9)
    assert pitch.cents_off(445.0) == pytest.approx(19.56, abs=0.01)
    # 430 Hz is closer to A4 than G#4, so it reads as flat A4
    assert pitch.cents_off(430.0) == pytest.approx(-39.8, abs=0.1)


def test_cents_between_octaves():
    assert pitch.cents(880, 440) == pytest.approx(1200)
    assert pitch.cents(440 * 2 ** (1 / 12), 440) == pytest.approx(100)


def test_to_midi_keeps_nan():
    m = pitch.to_midi([440.0, np.nan, 220.0])
    assert m[0] == pytest.approx(69)
    assert np.isnan(m[1])
    assert m[2] == pytest.approx(57)


@pytest.mark.parametrize("freq", [110.0, 220.0, 440.0, 880.0])
def test_track_pure_tone(freq):
    times, f0, prob = pitch.track(sine(freq, 1.5))
    assert times.shape == f0.shape == prob.shape
    voiced = f0[np.isfinite(f0)]
    assert voiced.size > 0.8 * f0.size
    assert abs(pitch.cents(np.median(voiced), freq)) < 5


def test_track_silence_is_unvoiced():
    _, f0, _ = pitch.track(np.zeros(pitch.SR, dtype=np.float32))
    assert np.all(np.isnan(f0))


def test_track_follows_note_change():
    y = np.concatenate([sine(220.0, 1.0), sine(329.63, 1.0)])
    times, f0, _ = pitch.track(y)
    first = f0[(times > 0.2) & (times < 0.8)]
    second = f0[(times > 1.2) & (times < 1.8)]
    assert pitch.note_name(np.nanmedian(first)) == "A3"
    assert pitch.note_name(np.nanmedian(second)) == "E4"


def test_load_audio_resamples(tmp_path):
    path = tmp_path / "take.wav"
    sf.write(path, sine(440.0, 2.0, sr=16000), 16000)
    y = pitch.load_audio(path)
    assert y.ndim == 1
    assert len(y) == pytest.approx(2 * pitch.SR, rel=0.01)


def test_note_range_ignores_outliers():
    f0 = np.full(100, 220.0)
    f0[0] = 1000.0  # one octave-jump glitch
    f0[1:5] = np.nan
    lo, mid, hi = pitch.note_range(f0)
    assert lo == pytest.approx(57) and hi == pytest.approx(57)


def test_note_range_empty():
    assert pitch.note_range(np.full(10, np.nan)) is None
