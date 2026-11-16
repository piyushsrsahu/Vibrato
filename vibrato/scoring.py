from dataclasses import dataclass

import librosa
import numpy as np

from . import melodies, pitch

TOLERANCE = 50  # cents either side of the target that still counts as in tune
MIN_FRAMES = 10  # ~0.25 s of voiced audio


@dataclass
class Result:
    note_acc: float  # % of reference notes in tune
    time_acc: float  # % of voiced take frames in tune
    mean_cents: float  # mean |error| over voiced take frames
    notes: list  # per reference note: {"note", "cents", "in_tune"}
    frames: np.ndarray  # indices into the take's f0 array that were voiced
    target: np.ndarray  # target MIDI aligned to each of those frames
    cents: np.ndarray  # signed error (cents) for each of those frames

    @property
    def mean_offset(self):
        return float(np.mean(self.cents))


def _diff(user, ref, octave_free):
    d = user - ref
    if octave_free:
        d = d - 12 * np.round(d / 12)
    return d


def align(ref_midi, user_midi, octave_free=False):
    """DTW between two NaN-free MIDI sequences.

    Plain DTW on absolute pitch "explains away" a take sung in the wrong key:
    it warps the wrong notes onto other reference notes that happen to have
    that pitch, and the singer gets credit for them. So we align on the shape
    of the melody instead - try every global key offset in half-semitone steps
    and keep the cheapest path. Scoring still uses absolute pitch.

    (Guessing the offset from the median pitch of each sequence is not enough:
    holding one note for a long time drags the median by several semitones.)

    Returns the warping path as (ref_i, user_j) rows in time order.
    """
    span = 6 if octave_free else 12
    best, path = np.inf, None
    for shift in np.arange(-span, span + 0.5, 0.5):
        cost = np.abs(_diff(user_midi[None, :] - shift, ref_midi[:, None], octave_free))
        D, wp = librosa.sequence.dtw(C=cost)
        c = D[-1, -1] / len(wp)  # per step, paths differ in length
        if c < best:
            best, path = c, wp
    return path[::-1]


def score(ref, f0, octave_free=False, tol=TOLERANCE):
    target, idx = melodies.contour(ref)
    keep = np.isfinite(target)
    target, idx = target[keep], idx[keep]

    user = pitch.to_midi(f0)
    frames = np.flatnonzero(np.isfinite(user))
    if frames.size < MIN_FRAMES:
        raise ValueError("No clear singing found in the take - try again closer to the mic.")
    user = user[frames]

    path = align(target, user, octave_free)
    i, j = path[:, 0], path[:, 1]
    err = 100 * _diff(user[j], target[i], octave_free)

    # When the singer is faster than the reference one take frame is matched to
    # several reference frames; average those so every take frame counts once.
    n = user.size
    per_frame = np.bincount(j, weights=err, minlength=n) / np.bincount(j, minlength=n)

    notes = []
    for k, (name, _) in enumerate(ref.sung):
        e = err[idx[i] == k]
        if e.size == 0:  # note shorter than one frame at silly tempos
            continue
        # median rather than mean so the scoop into a note doesn't fail it
        med = float(np.median(e))
        notes.append({"note": name, "cents": med, "in_tune": abs(med) <= tol})

    return Result(
        note_acc=100 * float(np.mean([nt["in_tune"] for nt in notes])),
        time_acc=100 * float(np.mean(np.abs(per_frame) <= tol)),
        mean_cents=float(np.mean(np.abs(per_frame))),
        notes=notes,
        frames=frames,
        target=user - per_frame / 100,
        cents=per_frame,
    )
