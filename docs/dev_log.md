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

## Increment 3 - Machine learning

- `vibrato/synthetic.py`: source-filter singing generator (harmonic source,
  spectral tilt, vibrato, portamento, 3 formant resonators scaled per voice
  type) and simulated cents-error contours for steady / wobbly / off-key.
- `vibrato/features.py`: 29 voice features (pitch p5/p50/p95 + MFCC 1-13
  mean/std over voiced frames; c0 dropped because it only tracks mic gain) and
  9 stability features (trend vs residual, FFT wobble rate, jitter, ...).
- `train.py`: builds datasets, 80/20 split + 5-fold CV, prints report and
  confusion matrix, refits on all data, saves `models/*.joblib` + `metrics.json`.
  Supports real data with `--voice-data DIR/<type>/*.wav` (long files chunked to 3 s).
- `vibrato/classify.py`: model loading and prediction helpers for the UI.
- Iterations on the training data:
  1. Voice clips of 3-6 random notes -> 83% test accuracy, soprano often
     predicted as alto. Changed clips to short scales covering 50-100% of the
     range, matching what the app asks the user to sing -> 96% (CV 94%).
  2. Quality contours first gave 100% (classes too far apart). Made the
     boundaries overlap (biases near +/-45 cents, smaller wobbles) -> 99% (CV 98.75%).
- Checked the quality model on real scoring output: clean take -> steady,
  +80 / -60 cents -> off-key, 2.5 Hz +/-90 cent wobble -> wobbly (even though
  all notes were "in tune"), 6 Hz vibrato -> steady.
- Tests: `test_classify.py` (19): feature shape and volume invariance, silence,
  synthetic ranges, stability feature semantics, models on unseen seeds,
  quality on scored takes and synthesised audio, `fit` report, folder loader.
  71 tests pass in ~10 s. Full training run takes ~70 s.

## Increment 4 - Streamlit UI and SQLite history

- `vibrato/history.py`: `sessions` table, `connect` (creates folder + table),
  `add` (column whitelist + bound parameters, so no SQL injection), `fetch`
  (chronological, optional exercise filter, returns a DataFrame), `clear`.
  DB path defaults to `data/history.db`, overridable with `VIBRATO_DB`.
- `app.py`: sidebar for exercise settings (melody / single note, transpose,
  tempo, ignore octave); tabs:
  - **Practice**: target notes, synthesised reference player, record
    (`st.audio_input`) or upload, metrics, coaching tip, pitch-vs-target chart
    with a +/-50 cent band, per-note dot chart, auto-save to history.
  - **Voice type**: range recording, predicted type with probabilities,
    detected range, suggested transpose for the built-in melodies.
  - **History**: summary metrics, progress chart per exercise (time in tune,
    notes in tune or average error), table, clear-all with confirmation.
- Streamlit reruns the whole script on every interaction, so analysis is
  cached on the audio bytes (`st.cache_data`) and each take is saved once,
  keyed on the upload's `file_id` + exercise.
- Manual check in the browser with a generated take (C major scale at 80 BPM
  against a 100 BPM reference, 5.5 Hz vibrato, A4 sung 70 cents flat):
  88% notes in tune, 87% time in tune, 19 cents average, "steady",
  "furthest off: A4 (-70 cents)". Voice tab on a synthetic tenor clip: tenor, 84%.
- UI fixes after the manual check: per-note bars were invisible for notes
  that were spot on (0 cents) -> switched to a dot chart; similar colours for
  exercises in the history chart -> qualitative palette; raw column names in
  the history table -> labelled columns.
- Tests: `test_history.py` (9). 80 tests pass.

## Increment 5 - Functional tests, README, cleanup

- `tests/test_app.py` (12): drives `app.py` headlessly with Streamlit AppTest,
  injecting WAV recordings into `st.audio_input` / `st.file_uploader`. Covers
  all four use cases plus wrong key, ignore octave, slower take, upload,
  silent take, single save per take and clear history.
- Added an end-to-end test of `train.py` writing models to a temp folder
  (coverage of `train.py` 59% -> 93%).
- Formatted with Black (line length 100), linted with Ruff (pyflakes,
  pycodestyle, isort, bugbear); rewrote two spots Black made hard to read.
- README with setup, usage, scoring explanation, layout, tests, retraining.
- Test report (`04_testing.md`), final report summary (`06_final_report.md`),
  project plan actuals.
- Final numbers: 93 tests, 98% coverage, 0.84 KLOC source, 0.56 s to analyse
  an 11 s take on an Apple M1.

## Increment 6 - Voice model on real singers

- Measured the synthetic-only voice model on real recordings for the first
  time: 47.8% on choir singers (chance 25%). Altos were called soprano, tenors
  bass or soprano. The 96% from increment 3 was only separability of synthetic data.
- Dataset: Choral Singing Dataset (Cuesta et al., 2018), 16 singers, 4 per
  SATB section, close-mic tracks of three pieces, 1.1 GB, CC BY-NC 4.0. Chosen
  over VocalSet because the section label is in the file name. Kept outside
  git in `datasets/`, linked into `datasets/voice/<type>/<singer>/`.
- Checked that singer numbers mean the same person in all three pieces (an
  MFCC speaker-ID model trained on two pieces picked the right singer in the
  third 63-100% of the time, chance 25%).
- `train.py`:
  - `folder_voices` reads `<type>/<singer>/*.wav`, cuts 6 s excerpts, skips
    excerpts less than half voiced, and returns the singer of each excerpt.
  - `fit` takes `groups` and holds out whole singers (`StratifiedGroupKFold`)
    for both the test split and CV. A random split gave 96.6% against 90.2%
    on unseen singers, because it rewards recognising the person.
  - `fit` takes `extra` training-only data; the 600 synthetic scales are
    added there so the model also sees full-range takes, without ever being
    scored on them. Reports a CV confusion matrix over every excerpt.
- `evaluate_voice.py` compares six setups on unseen singers (excerpts and
  whole recordings). Pitch-only features were best on 6 s excerpts (92.1%) but
  the full 29-feature set trained on real + synthetic data was best on whole
  recordings (99.3%), which is what the app classifies, so that one ships.
  6 s excerpts beat 3 s (90.4% vs 87.2%).
- Result: 94.6% on the held-out fold (alto/4, bass/4, soprano/2, tenor/2),
  89.2% 4-fold CV. Stability model unchanged (byte-identical file).
- Tests: 3 new in `test_classify.py` (whole-singer split, training-only extra
  data, `--voice-data` CLI path). 96 tests, 99% coverage.
- Refreshed `confusion.png` and `voice_type.png` (Tenor 89% on the demo
  take), added `voice_models.png`.
