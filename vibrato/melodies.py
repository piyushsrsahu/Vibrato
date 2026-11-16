from dataclasses import dataclass, replace

import librosa
import numpy as np

from .pitch import HOP, SR

REST = "R"


def parse(text):
    """'C4 D4 E4:2 R:0.5' -> (('C4', 1.0), ('D4', 1.0), ('E4', 2.0), ('R', 0.5))"""
    notes = []
    for tok in text.split():
        name, _, beats = tok.partition(":")
        notes.append((name, float(beats or 1)))
    return tuple(notes)


@dataclass(frozen=True)
class Reference:
    name: str
    notes: tuple  # ((note, beats), ...)
    bpm: float = 90.0

    @property
    def beat(self):
        return 60.0 / self.bpm

    @property
    def seconds(self):
        return sum(b for _, b in self.notes) * self.beat

    @property
    def sung(self):
        return [(n, b) for n, b in self.notes if n != REST]

    def transpose(self, semis):
        if semis == 0:
            return self
        shifted = tuple(
            (n if n == REST else librosa.midi_to_note(librosa.note_to_midi(n) + semis, unicode=False), b)
            for n, b in self.notes
        )
        return replace(self, notes=shifted)

    def at_tempo(self, bpm):
        return replace(self, bpm=float(bpm))


# Traditional / public-domain tunes, written in C so transposition is easy to reason about.
MELODIES = {
    m.name: m
    for m in [
        Reference("C major scale", parse("C4 D4 E4 F4 G4 A4 B4 C5:2"), 100),
        Reference("Sargam (aroh-avroh)", parse("C4 D4 E4 F4 G4 A4 B4 C5:2 B4 A4 G4 F4 E4 D4 C4:2"), 100),
        Reference("Five-note warm-up", parse("C4 D4 E4 F4 G4 F4 E4 D4 C4:2"), 110),
        Reference("Major arpeggio", parse("C4 E4 G4 C5:2 G4 E4 C4:2"), 90),
        Reference("Twinkle Twinkle", parse("C4 C4 G4 G4 A4 A4 G4:2 F4 F4 E4 E4 D4 D4 C4:2"), 100),
        Reference("Mary Had a Little Lamb", parse("E4 D4 C4 D4 E4 E4 E4:2 D4 D4 D4:2 E4 G4 G4:2"), 110),
        Reference("Ode to Joy", parse("E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 E4:1.5 D4:0.5 D4:2"), 100),
    ]
}

NOTE_CHOICES = [librosa.midi_to_note(m, unicode=False) for m in range(36, 85)]  # C2..C6


def melody(name, transpose=0, bpm=None):
    ref = MELODIES[name].transpose(transpose)
    return ref.at_tempo(bpm) if bpm else ref


def single_note(note, seconds=4.0):
    return Reference(note, ((note, float(seconds)),), bpm=60.0)


def _bounds(ref, rate):
    # cumulative rounding so long melodies don't drift by a frame per note
    edges = np.round(np.cumsum([0] + [b * ref.beat for _, b in ref.notes]) * rate)
    return edges.astype(int)


def contour(ref, sr=SR, hop=HOP):
    """Frame-level target on the same grid as pitch.track.

    Returns (midi, idx): target MIDI per frame (NaN on rests) and the index of
    the sung note each frame belongs to (-1 on rests).
    """
    edges = _bounds(ref, sr / hop)
    midi = np.full(edges[-1], np.nan)
    idx = np.full(edges[-1], -1)
    k = 0
    for (name, _), a, b in zip(ref.notes, edges[:-1], edges[1:]):
        if name == REST:
            continue
        midi[a:b] = librosa.note_to_midi(name)
        idx[a:b] = k
        k += 1
    return midi, idx


def synth(ref, sr=SR):
    """Simple harmonic tone per note, for the 'listen first' button and for tests."""
    edges = _bounds(ref, sr)
    y = np.zeros(edges[-1], dtype=np.float32)
    fade_in, fade_out = int(0.02 * sr), int(0.06 * sr)
    for (name, _), a, b in zip(ref.notes, edges[:-1], edges[1:]):
        if name == REST or b <= a:
            continue
        f = librosa.note_to_hz(name)
        t = np.arange(b - a) / sr
        tone = sum(amp * np.sin(2 * np.pi * f * h * t) for h, amp in [(1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12)])
        env = np.ones_like(t)
        n_in, n_out = min(fade_in, len(t) // 2), min(fade_out, len(t) // 2)
        env[:n_in] = np.linspace(0, 1, n_in)
        env[len(t) - n_out :] = np.linspace(1, 0, n_out)
        y[a:b] = tone * env
    peak = np.abs(y).max()
    return (0.3 * y / peak).astype(np.float32) if peak > 0 else y
