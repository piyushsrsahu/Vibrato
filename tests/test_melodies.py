import numpy as np
import pytest

from vibrato import melodies, pitch
from vibrato.melodies import Reference


def test_parse():
    assert melodies.parse("C4 D4:2 R:0.5") == (("C4", 1.0), ("D4", 2.0), ("R", 0.5))


def test_library_notes_are_valid():
    for ref in melodies.MELODIES.values():
        assert ref.sung, ref.name
        midi, _ = melodies.contour(ref)
        assert np.nanmin(midi) >= 36 and np.nanmax(midi) <= 84


def test_seconds_follow_tempo():
    ref = Reference("x", melodies.parse("C4 C4 C4 C4"), bpm=120)
    assert ref.seconds == pytest.approx(2.0)
    assert ref.at_tempo(60).seconds == pytest.approx(4.0)


def test_transpose():
    ref = melodies.melody("C major scale", transpose=-12)
    assert ref.sung[0][0] == "C3"
    assert ref.sung[-1][0] == "C4"
    up = melodies.melody("Major arpeggio", transpose=2)
    assert [n for n, _ in up.sung[:3]] == ["D4", "F#4", "A4"]


def test_transpose_keeps_rests():
    ref = Reference("x", melodies.parse("C4 R E4")).transpose(1)
    assert [n for n, _ in ref.notes] == ["C#4", "R", "F4"]


def test_contour_matches_frame_grid():
    ref = Reference("x", melodies.parse("A4:2 R:1 C5:1"), bpm=60)
    midi, idx = melodies.contour(ref)
    rate = pitch.SR / pitch.HOP
    assert len(midi) == round(4 * rate)
    assert midi[0] == 69 and idx[0] == 0
    rest = midi[round(2.2 * rate) : round(2.8 * rate)]
    assert np.all(np.isnan(rest))
    assert midi[-1] == 72 and idx[-1] == 1


def test_single_note():
    ref = melodies.single_note("G3", 3)
    assert ref.seconds == pytest.approx(3)
    assert ref.sung == [("G3", 3.0)]


def test_synth_length_and_level():
    ref = melodies.melody("Five-note warm-up")
    y = melodies.synth(ref)
    assert len(y) == pytest.approx(ref.seconds * pitch.SR, abs=2)
    assert np.abs(y).max() == pytest.approx(0.3, rel=1e-3)


def test_synth_pitch_is_correct():
    y = melodies.synth(melodies.single_note("E3", 1.5))
    _, f0, _ = pitch.track(y)
    assert pitch.note_name(np.nanmedian(f0)) == "E3"


def test_synth_rest_is_silent():
    ref = Reference("x", melodies.parse("C4 R C4"), bpm=60)
    y = melodies.synth(ref)
    assert np.all(y[int(1.1 * pitch.SR) : int(1.9 * pitch.SR)] == 0)
