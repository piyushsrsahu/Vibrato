"""Audio in, score out: synthesised takes through load -> pYIN -> DTW -> score."""

import numpy as np
import pytest
import soundfile as sf

from vibrato import melodies, pitch, scoring

ODE = melodies.melody("Ode to Joy")


def run(y, ref, **kw):
    _, f0, _ = pitch.track(y)
    return scoring.score(ref, f0, **kw)


def test_reference_scores_itself_perfectly():
    res = run(melodies.synth(ODE), ODE)
    assert res.note_acc == 100
    assert res.time_acc > 90
    assert res.mean_cents < 15


def test_slower_take_still_aligns():
    slow = melodies.synth(ODE.at_tempo(ODE.bpm * 0.7))
    res = run(slow, ODE)
    assert res.note_acc == 100


def test_faster_take_still_aligns():
    res = run(melodies.synth(ODE.at_tempo(ODE.bpm * 1.4)), ODE)
    assert res.note_acc == 100


def test_wrong_key_fails():
    res = run(melodies.synth(ODE.transpose(1)), ODE)
    assert res.note_acc == 0
    assert res.mean_cents == pytest.approx(100, abs=15)


def test_octave_lower_with_octave_free():
    low = melodies.synth(ODE.transpose(-12))
    assert run(low, ODE, octave_free=True).note_acc == 100


def test_uploaded_file_round_trip(tmp_path):
    ref = melodies.melody("Major arpeggio", transpose=-5)
    path = tmp_path / "take.wav"
    sf.write(path, melodies.synth(ref, sr=44100), 44100)
    res = run(pitch.load_audio(path), ref)
    assert res.note_acc == 100


def test_noisy_take():
    rng = np.random.default_rng(1)
    y = melodies.synth(ODE)
    y = y + rng.normal(0, 0.02, len(y)).astype(np.float32)
    assert run(y, ODE).note_acc >= 90
