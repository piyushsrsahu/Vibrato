# Architectural Design

## 1. Architecture style

A layered, single-process application. The Streamlit script is a thin
presentation layer; all signal processing, scoring, ML and storage live in the
`vibrato` package so they can be tested without a browser.

```
+--------------------------------------------------------------+
| Presentation   app.py (Streamlit: Practice / Voice / History) |
+--------------------------------------------------------------+
| Domain         pitch.py     melodies.py     scoring.py        |
|                features.py  classify.py     synthetic.py      |
+--------------------------------------------------------------+
| Data           history.py (SQLite)    models/*.joblib         |
+--------------------------------------------------------------+
| Libraries      librosa  numpy  scikit-learn  plotly  sqlite3  |
+--------------------------------------------------------------+
```

## 2. Modules

| Module | Responsibility | Main functions |
|---|---|---|
| `vibrato/pitch.py` | Load audio, pYIN tracking, Hz/MIDI/note/cents conversion | `load_audio`, `track`, `to_midi`, `note_name`, `cents_off` |
| `vibrato/melodies.py` | Built-in melody library, transposition, frame-level target contour, reference synthesis | `Reference`, `MELODIES`, `melody`, `single_note`, `contour`, `synth` |
| `vibrato/scoring.py` | DTW alignment of take vs reference, per-note and per-frame scoring | `align`, `score`, `Result` |
| `vibrato/features.py` | Feature vectors for the two classifiers | `voice_features`, `stability_features` |
| `vibrato/synthetic.py` | Synthetic singing and pitch-error contours for training/tests | `voice`, `error_contour` |
| `vibrato/classify.py` | Load saved models and run predictions | `load`, `voice_type`, `quality` |
| `vibrato/history.py` | SQLite persistence of practice sessions | `connect`, `add`, `fetch`, `clear` |
| `train.py` | Train and evaluate both RandomForest models, save to `models/` | CLI |
| `app.py` | Streamlit UI | - |

## 3. Data flow (practise a melody)

```
mic / file --> load_audio (22.05 kHz mono)
           --> track (pYIN, hop 512)      -> times, f0[Hz] (NaN = unvoiced)
reference  --> contour (same hop)         -> target MIDI per frame, note index
f0, target --> align (DTW on semitone cost matrix) -> warping path
           --> score  -> note accuracy, time accuracy, mean |cents|, per-note table
cents error --> stability_features --> quality model -> steady / wobbly / off-key
result     --> history.add (SQLite)  --> History tab chart
```

## 4. Sequence diagram (UC2)

```
Student      app.py        pitch       scoring      classify     history
   | record     |             |            |            |            |
   |----------->| load+track  |            |            |            |
   |            |------------>|            |            |            |
   |            |<-- f0 ------|            |            |            |
   |            | score(ref, f0)           |            |            |
   |            |------------------------->|            |            |
   |            |<-- Result ---------------|            |            |
   |            | quality(cents)                        |            |
   |            |-------------------------------------->|            |
   |            |<-- label -----------------------------|            |
   |            | add(session)                                       |
   |            |--------------------------------------------------->|
   |<-- chart, metrics, per-note table                               |
```

## 5. Key algorithms

**pYIN** (`librosa.pyin`): probabilistic YIN. Computes YIN difference
functions for many thresholds, turns them into pitch candidates with
probabilities, then picks a smooth path with an HMM (Viterbi). Gives f0 and a
voiced/unvoiced decision per frame. Search range C2 (65 Hz) to C6 (1047 Hz).

**Cents:** `cents = 1200 * log2(f / f_ref)`. 100 cents = 1 semitone. A note is
"in tune" when its error is within +/-50 cents (i.e. it rounds to the right
semitone).

**DTW** (`librosa.sequence.dtw`): unvoiced frames are dropped from the take
and rests from the reference. A cost matrix `C[i, j] = |ref_midi[i] - user_midi[j]|`
(semitones) is built and DTW finds the cheapest monotonic path through it,
so a slower or faster take still lines up note for note. In "ignore octave"
mode the difference is folded to the nearest octave before taking the
absolute value.

The alignment is made transposition-invariant: DTW is run for every global
key offset from -12 to +12 semitones in 0.5 steps (+/-6 in "ignore octave"
mode) and the path with the lowest cost per step is kept. Without this, a take
sung in the wrong key gets partial credit because DTW warps wrong notes onto
other reference notes that share their pitch. The score itself is still
computed on absolute pitch along the chosen path.

**Scoring:**
- per note: median signed cents error over the take frames aligned to that
  note (median ignores scoops at note boundaries); in tune if |median| <= 50,
- note accuracy = % of reference notes in tune,
- time accuracy = % of voiced take frames within +/-50 cents of their aligned target,
- mean cents error = mean |error| over voiced take frames.

**Voice type model:** RandomForest on 29 features: 5th/50th/95th percentile
of sung MIDI pitch + mean and std of 13 MFCCs over voiced frames.

**Quality model:** RandomForest on 9 features of the cents-error contour:
mean, |mean|, median |error|, overall std, std of the slow trend (0.5 s moving
average), std of what is left after removing the trend, dominant oscillation
rate of that residual (FFT peak, 0.5-12 Hz), frame-to-frame jitter and
fraction in tune. The oscillation rate is what separates healthy vibrato
(5-7 Hz) from a wobble (1-4 Hz).

**Training data:** `vibrato/synthetic.py` generates (a) source-filter singing
(harmonic glottal source with spectral tilt, vibrato, portamento, three
formant resonators scaled per voice type) as short scales inside each voice
type's range, and (b) simulated cents-error contours for each quality label,
including scoops at note changes and deliberately overlapping class
boundaries.

The bundled voice model is trained on real recordings from the Choral Singing
Dataset (16 singers, 4 per section) with `train.py --voice-data DIR`, where
`DIR/<type>/<singer>/*.wav`. Files are cut into 6 s excerpts, excerpts less than
half voiced are skipped, and evaluation folds hold out whole singers
(`StratifiedGroupKFold`) so scores are for unseen voices. The synthetic scales
are added to the training folds only, to cover full-range takes.

## 6. Database schema

```sql
CREATE TABLE sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created     TEXT NOT NULL,      -- ISO-8601 local time
    mode        TEXT NOT NULL,      -- 'note' | 'melody'
    exercise    TEXT NOT NULL,      -- e.g. 'Ode to Joy' or 'A3'
    transpose   INTEGER DEFAULT 0,
    note_acc    REAL,               -- % notes in tune
    time_acc    REAL,               -- % voiced frames in tune
    mean_cents  REAL,               -- mean |cents error|
    quality     TEXT,               -- steady | wobbly | off-key
    duration    REAL                -- take length in seconds
);
```

## 7. Design decisions

| Decision | Alternatives | Why |
|---|---|---|
| Streamlit for UI | Flask + JS, React | Built-in mic widget, Python only, fast to build |
| After-recording analysis | Real-time WebRTC stream | Streamlit reruns the script per interaction; real-time needs extra components |
| DTW on pitch only | DTW on chroma/MFCC | Pitch is what we score; chroma would also match timbre noise |
| RandomForest | SVM, small CNN | Small tabular data, no scaling needed, gives feature importance |
| Voice model trained on Choral Singing Dataset + synthetic scales | Synthetic only; VocalSet | Synthetic-only scored 48% on real singers; CSD has section labels and 4 singers per type for singer-independent testing |
| Evaluate by held-out singer | Random split | Random split rewards recognising the person (96.6% vs 90.2%) |
| Keep MFCCs with pitch percentiles | Pitch percentiles only | Pitch-only is 2 points better on 6 s excerpts, but the full set is best on whole takes (99.3%), which is what the app classifies |
| SQLite | JSON files, PostgreSQL | Transactions + SQL queries with no server |
