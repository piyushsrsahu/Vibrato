import librosa
import numpy as np
import pytest

from vibrato import melodies, scoring
from vibrato.melodies import Reference

SCALE = melodies.melody("C major scale")


def fake_take(ref, stretch=1.0, cents=0.0, noise=0.0, octave=0, pad=20, seed=0):
    """f0 track of an imaginary singer: the reference contour, resampled in
    time, shifted and with some jitter, plus unvoiced padding at both ends."""
    rng = np.random.default_rng(seed)
    midi, _ = melodies.contour(ref)
    midi = midi[np.isfinite(midi)]
    n = int(len(midi) * stretch)
    m = midi[np.linspace(0, len(midi) - 1, n).round().astype(int)]
    m = m + cents / 100 + 12 * octave + rng.normal(0, noise / 100, n)
    gap = np.full(pad, np.nan)
    return np.concatenate([gap, librosa.midi_to_hz(m), gap])


def test_align_path_is_monotonic_and_complete():
    ref = np.array([60, 60, 62, 62, 64], dtype=float)
    user = np.array([60, 62, 62, 62, 62, 64, 64], dtype=float)
    path = scoring.align(ref, user)
    assert tuple(path[0]) == (0, 0)
    assert tuple(path[-1]) == (len(ref) - 1, len(user) - 1)
    assert np.all(np.diff(path, axis=0) >= 0)
    # the long run of 62s in the take must all map onto the 62s in the reference
    assert set(path[(path[:, 1] >= 1) & (path[:, 1] <= 4), 0]) <= {2, 3}


def test_perfect_take():
    res = scoring.score(SCALE, fake_take(SCALE))
    assert res.note_acc == 100
    assert res.time_acc == 100
    assert res.mean_cents == pytest.approx(0, abs=1e-6)
    assert len(res.notes) == len(SCALE.sung)


@pytest.mark.parametrize("stretch", [0.5, 0.75, 1.5, 2.0])
def test_tempo_changes_do_not_cost_points(stretch):
    res = scoring.score(SCALE, fake_take(SCALE, stretch=stretch))
    assert res.note_acc == 100
    assert res.mean_cents < 1


def test_uneven_tempo():
    # rushes the start, then sits on the top C for ages; this pulls the take's
    # median pitch up, which must not throw the key-offset search off
    midi, idx = melodies.contour(SCALE)
    reps = np.where(idx < 4, 1, 2)
    reps[idx == 7] = 6
    f0 = librosa.midi_to_hz(np.repeat(midi, reps)[::2])
    res = scoring.score(SCALE, f0)
    assert res.note_acc == 100


def test_small_error_still_in_tune():
    res = scoring.score(SCALE, fake_take(SCALE, cents=30, noise=5))
    assert res.note_acc == 100
    assert res.mean_cents == pytest.approx(30, abs=3)
    assert res.mean_offset > 0


def test_semitone_sharp_is_out_of_tune():
    res = scoring.score(SCALE, fake_take(SCALE, cents=100))
    assert res.note_acc == 0
    assert res.time_acc == 0
    assert res.mean_cents == pytest.approx(100, abs=1)
    assert all(nt["cents"] == pytest.approx(100, abs=1) for nt in res.notes)


def test_flat_take_has_negative_offset():
    res = scoring.score(SCALE, fake_take(SCALE, cents=-70))
    assert res.mean_offset == pytest.approx(-70, abs=1)
    assert res.note_acc == 0


def test_single_wrong_note_is_caught():
    midi, idx = melodies.contour(SCALE)
    midi[idx == 3] += 1.5  # F4 sung a semitone and a half sharp
    f0 = librosa.midi_to_hz(midi)
    res = scoring.score(SCALE, f0)
    flags = [nt["in_tune"] for nt in res.notes]
    assert flags[3] is False
    assert sum(flags) == len(flags) - 1
    assert res.note_acc == pytest.approx(100 * 7 / 8)


def test_octave_down_needs_octave_free():
    f0 = fake_take(SCALE, octave=-1)
    assert scoring.score(SCALE, f0).note_acc == 0
    res = scoring.score(SCALE, f0, octave_free=True)
    assert res.note_acc == 100
    # plotted target follows the singer's octave
    assert np.nanmax(res.target) <= 60


def test_unvoiced_gaps_are_ignored():
    f0 = fake_take(SCALE)
    f0[100:130] = np.nan  # breath in the middle
    res = scoring.score(SCALE, f0)
    assert res.note_acc == 100
    assert 100 not in res.frames


def test_rests_in_reference():
    ref = Reference("x", melodies.parse("C4 R E4 R G4"), bpm=80)
    res = scoring.score(ref, fake_take(ref, stretch=1.3))
    assert [nt["note"] for nt in res.notes] == ["C4", "E4", "G4"]
    assert res.note_acc == 100


def test_single_note_reference():
    ref = melodies.single_note("A3", 3)
    res = scoring.score(ref, fake_take(ref, cents=-20, noise=15))
    assert res.note_acc == 100
    assert res.time_acc > 95


def test_silent_take_raises():
    with pytest.raises(ValueError):
        scoring.score(SCALE, np.full(200, np.nan))


def test_result_arrays_line_up():
    f0 = fake_take(SCALE, stretch=1.2, noise=10)
    res = scoring.score(SCALE, f0)
    assert res.frames.shape == res.target.shape == res.cents.shape
    assert np.all(np.isfinite(f0[res.frames]))
