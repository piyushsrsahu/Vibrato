# Development Log

Short record of what was done in each increment, decisions taken and
problems hit. Used as input for the final report.

## Increment 0 - Planning

- Wrote proposal, requirements (13 FR, 6 NFR, 4 use cases), architecture and project plan.
- Chose a layered design: UI-free `vibrato` package + thin Streamlit script.
- Environment: Python 3.12, librosa 1.0.1, Streamlit 1.67, scikit-learn 1.9.1.

## Increment 1 - Pitch tracking

- `vibrato/pitch.py`: audio loading (librosa, resampled to 22.05 kHz mono),
  pYIN tracking (frame 2048, hop 512, C2-C6), Hz -> MIDI / note name / cents,
  percentile-based sung range.
- librosa 1.x makes `fmin`/`fmax` keyword-only and `hz_to_note` returns the
  Unicode sharp sign by default, so `unicode=False` is passed to get `A#4`.
- pYIN on a 10 s clip takes ~0.15 s on the dev laptop, well inside NFR1.
- Tests (`tests/test_pitch.py`, 18 cases): note naming and rounding, cents
  maths, NaN handling, pure tones at 110-880 Hz within 5 cents, silence is
  unvoiced, note change detection, resampling on load, outlier-robust range.

## Increment 2 - Reference melodies and DTW scoring

- `vibrato/melodies.py`: `Reference` (notes + beats + bpm), compact
  `"C4 D4:2 R"` notation, 7 built-in public-domain/traditional melodies
  including Sargam, transpose / tempo change, frame-level target contour on the
  pYIN frame grid, additive-synth reference audio.
- `vibrato/scoring.py`: DTW alignment on a semitone cost matrix, per-note median
  cents error, note accuracy, time accuracy, mean |cents|, "ignore octave" mode.
- Bug found by tests: a take one semitone sharp scored 12.5% instead of 0%,
  because DTW warped wrong notes onto reference notes with the same pitch.
  First fix (search offsets around the median pitch difference) failed a new
  uneven-tempo test; final fix searches every offset in +/-12 semitones.
- Tests: `test_melodies.py` (10), `test_scoring.py` (17, synthetic f0 tracks:
  perfect, tempo x0.5-x2, sharp/flat, one wrong note, octave, gaps, rests),
  `test_integration.py` (7, synthesised audio through pYIN + DTW, WAV round trip,
  added noise). 52 tests pass in ~3 s.
