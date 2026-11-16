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
