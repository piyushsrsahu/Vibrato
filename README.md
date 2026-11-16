# Vibrato - Singing Pitch Trainer

Vibrato is a small web app that helps music students practise singing in tune.
Pick a note or a short melody, listen to it, sing it back into the browser mic,
and Vibrato shows how close you were - note by note - even if you sang slower or
faster than the reference.

- Pitch tracking with **pYIN** (`librosa.pyin`), converted to note names and cents
- **Dynamic Time Warping** (`librosa.sequence.dtw`) to line your take up with the reference
- Score: **% of notes in tune** (within +/-50 cents), % of time in tune, average cents error
- Pitch-vs-target chart and a per-note error chart
- **Voice-type classifier** (soprano / alto / tenor / bass) from pitch range + MFCC timbre features,
  trained on recordings of 16 real choir singers
- **Stability classifier** that rates a take as steady / wobbly / off-key
- Practice **history in SQLite** with a progress chart

## Quick start

Needs Python 3.11-3.13 (developed on 3.12) and a browser with microphone access.

```bash
git clone https://github.com/piyushsrsahu/Vibrato.git
cd Vibrato
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The trained models are already in
`models/`, so there is nothing else to set up.

## Using the app

**Practice tab**
1. In the sidebar choose *Melody* or *Single note*. For melodies you can
   transpose (deeper voices: try -12) and change the tempo.
2. Press play to hear the reference.
3. Record your take with the mic widget (or upload a WAV/MP3/OGG/FLAC/M4A file).
4. Read the score, the coaching tip and the charts. The green band on the chart
   is +/-50 cents around the target.
5. Tick *Ignore octave* if you sang the melody an octave above or below.

**Voice type tab** - sing a slow scale from your lowest to your highest
comfortable note. You get a predicted voice type, the detected range and a
suggested transpose value for the built-in melodies.

**History tab** - every analysed take is stored in `data/history.db`. See your
progress per exercise, the full table, or clear it.

## How scoring works

1. The take is resampled to 22.05 kHz and pYIN estimates the pitch every 512
   samples (~23 ms), searching C2-C6. Unvoiced frames (breaths, silence) are dropped.
2. The reference melody is expanded to a target pitch on the same frame grid.
3. DTW finds the cheapest monotonic alignment between the two pitch sequences,
   so tempo differences do not count as mistakes. The alignment is searched
   over global key offsets so that singing in the wrong key cannot "borrow"
   matching notes from elsewhere in the melody - the score itself always uses
   absolute pitch.
4. For each reference note, the median cents error of the aligned frames
   decides whether the note is in tune (|error| <= 50 cents).

Cents: `1200 * log2(f / f_target)`; 100 cents = 1 semitone.

## Project layout

```
app.py                 Streamlit UI
train.py               trains both classifiers and writes models/
evaluate_voice.py      compares voice-type models on real singers left out of training
vibrato/
  pitch.py             audio loading, pYIN, Hz <-> note/cents
  melodies.py          built-in melodies, transpose/tempo, target contour, synth
  scoring.py           DTW alignment and scoring
  features.py          classifier features
  synthetic.py         synthetic training data (voices, error contours)
  classify.py          load models and predict
  history.py           SQLite storage
models/                voice_type.joblib, quality.joblib, metrics.json
tests/                 unit, integration and functional (AppTest) tests
docs/                  proposal, requirements, design, testing, plan, report
```

## Running the tests

```bash
pytest
```

96 tests run in about 40 seconds:

| File | Level | What it covers |
|---|---|---|
| `test_pitch.py` | unit | note names, cents, pYIN accuracy on tones, silence, resampling |
| `test_melodies.py` | unit | parsing, transpose, tempo, contour grid, synthesiser |
| `test_scoring.py` | unit | DTW path, perfect/slow/fast/sharp/flat takes, wrong note, octave, rests |
| `test_classify.py` | unit | features, synthetic data, saved models, training script |
| `test_history.py` | unit | SQLite round trip, ordering, filtering, SQL injection, clear |
| `test_integration.py` | integration | synthesised audio -> pYIN -> DTW -> score |
| `test_app.py` | functional | the real Streamlit app driven headlessly, one test per use case |

Coverage: `pytest --cov=vibrato --cov=app --cov=train` (99% at the last run).

## Retraining the models

```bash
python train.py
```

trains both models on synthetic data only (see `vibrato/synthetic.py`): a
source-filter voice model singing short scales in each voice type's range, and
simulated pitch-error contours for steady/wobbly/off-key. It needs no
downloads and reproduces the stability model exactly. It also overwrites the
bundled voice model with a synthetic-only one, which is far less accurate on
real voices, so use the command below to rebuild that one.

The bundled **voice-type model** was trained on real singers from the
[Choral Singing Dataset](https://zenodo.org/records/2649950) (Cuesta et al.,
2018; CC BY-NC 4.0): 16 singers of one choir, four per section, recorded
individually. To rebuild it, download `ChoralSingingDataset.zip` (1.1 GB) into
`datasets/csd/`, unzip it, and link each track into one folder per voice type
and singer:

```bash
for f in datasets/csd/ChoralSingingDataset/CSD_*_[1-4].wav; do
  b=$(basename "$f" .wav); sec=$(echo "$b" | cut -d_ -f3); n=$(echo "$b" | cut -d_ -f4)
  mkdir -p "datasets/voice/$sec/$n" && ln -sf "$PWD/$f" "datasets/voice/$sec/$n/"
done
python train.py --voice-data datasets/voice
python evaluate_voice.py datasets/voice      # comparison table, about 5 minutes
```

Any recordings work the same way, laid out as `<voice type>/<singer>/*.wav`.
Files are cut into 6-second excerpts and evaluation always holds out whole
singers, so the score is for voices the model has never heard. Synthetic scales
are added to the training side to cover full-range takes like the ones the app
asks for. `datasets/` is git-ignored.

On singers left out of training the voice model gets 89% of 6-second excerpts
and 99% of whole recordings right; the old synthetic-only model got 48%. Details
and the comparison with other feature sets are in `docs/model_results.md`.

## Limitations

- Analysis happens after recording, not live while you sing.
- Monophonic voice only; background music confuses the pitch tracker.
- Two identical notes in a row (e.g. the start of *Twinkle Twinkle*) cannot be
  told apart by pitch alone, so they are scored as one region.
- The voice model has only seen 16 singers from one choir, recorded with studio
  microphones; a laptop mic changes the timbre features. The stability model is
  trained on synthetic error contours only.
- Equal temperament with A4 = 440 Hz.

## Documentation

| Document | Contents |
|---|---|
| [docs/01_proposal.md](docs/01_proposal.md) | problem, objectives, scope, technology |
| [docs/02_requirements.md](docs/02_requirements.md) | functional / non-functional requirements, use cases |
| [docs/03_design.md](docs/03_design.md) | architecture, modules, data flow, algorithms, DB schema |
| [docs/04_testing.md](docs/04_testing.md) | test plan, test cases, results, coverage |
| [docs/05_project_plan.md](docs/05_project_plan.md) | schedule, COCOMO estimate, risks |
| [docs/06_final_report.md](docs/06_final_report.md) | summary of the finished project |
| [docs/model_results.md](docs/model_results.md) | classifier metrics |
| [docs/research_notes.md](docs/research_notes.md) | background on pYIN, DTW, MFCC, VocalSet |
| [docs/dev_log.md](docs/dev_log.md) | what was done in each increment |
