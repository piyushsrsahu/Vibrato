# Final Report (summary)

Condensed project summary. Each section points to the detailed document.

## 1. Introduction

Vibrato is a singing pitch trainer for music students. It scores how well a
student matches a target note or melody, tolerates tempo differences through
Dynamic Time Warping, estimates the student's voice type, and keeps a practice
history. (Details: `01_proposal.md`.)

## 2. Requirements

13 functional and 6 non-functional requirements, 4 use cases (practise a note,
practise a melody, find voice type, review progress). (Details:
`02_requirements.md`.)

## 3. Design

Layered architecture: Streamlit presentation layer over a UI-free `vibrato`
package (pitch, melodies, scoring, features, synthetic data, classify,
history), with SQLite and saved scikit-learn models as the data layer.
(Details: `03_design.md`.)

Key algorithms:
- pYIN pitch tracking (frame 2048, hop 512 at 22.05 kHz, C2-C6)
- DTW on a semitone cost matrix, made transposition-invariant by searching
  global key offsets; per-note median cents error with a +/-50 cent threshold
- RandomForest classifiers: voice type (29 features: pitch percentiles +
  MFCC statistics) and stability (9 features of the cents-error contour)

## 4. Implementation

| Item | Value |
|---|---|
| Language / runtime | Python 3.12 |
| Main libraries | librosa 1.0.1, numpy 2.5, scikit-learn 1.9.1, Streamlit 1.67, Plotly 7.1, pandas 3.1 |
| Source lines (non-blank, non-comment) | 838 (`app.py` 295, `train.py` 117, `vibrato/` 426) |
| Test lines | ~770 |
| Commits | pushed incrementally to GitHub, one batch per increment |

Increment history: `dev_log.md`.

## 5. Testing

93 automated tests (unit, integration, functional via Streamlit AppTest),
98% statement coverage, all passing. Five defects found and fixed during
development, two of them in the core scoring algorithm. (Details:
`04_testing.md`.)

## 6. Results

| Objective | Outcome |
|---|---|
| Pitch accuracy on clean tones (NFR2) | Within 5 cents for 110-880 Hz tones |
| Tempo robustness | 100% notes in tune for takes at 0.5x-2x speed and uneven tempo |
| Wrong pitch detected | Semitone-sharp take: 0% (was 12.5% before the DTW fix) |
| Analysis time (NFR1, < 5 s for 10 s) | 0.56 s for an 11.3 s take on an Apple M1 (load 0.10, pYIN 0.34, DTW + score 0.09, classifier 0.03) |
| Voice-type model | 95.8% test / 94.2% 5-fold CV on synthetic voices |
| Stability model | 99.2% test / 98.8% 5-fold CV on synthetic contours |

Model figures measure separability of synthetic data, not accuracy on real
singers (`model_results.md`).

## 7. Project management actuals

Planned size was 1.2 KLOC; actual is 0.84 KLOC of source. Basic COCOMO
(organic) on the actual size:

- `E = 2.4 * 0.84^1.05 = 2.0 person-months`
- `D = 2.5 * 2.0^0.38 = 3.3 months`

The real effort was much lower because the heavy lifting (pYIN, DTW, MFCC,
RandomForest, the web UI) comes from mature libraries; COCOMO counts code
written, not functionality reused. All five planned increments were delivered
in order. (Plan: `05_project_plan.md`.)

## 8. Figures

All in `docs/figures/`. Screenshots were taken from the running app with
generated audio (a C major scale at 80 BPM with vibrato and A4 sung 70 cents
flat; a synthetic tenor scale) and a history database seeded with sample
sessions, so they illustrate the UI rather than real student data.

| File | Shows |
|---|---|
| `architecture.png` | layered architecture |
| `app_home.png` | Practice tab before recording |
| `practice_result.png` | score, coaching tip, pitch-vs-target chart, per-note chart |
| `voice_type.png` | voice type prediction and detected range |
| `history.png` | progress chart and session table |
| `dtw_key_fix.png` | defect D1: plain DTW vs key-offset search on a semitone-sharp take |
| `confusion.png` | held-out confusion matrices of both models |

## 9. Limitations

- Analysis after recording, not live.
- Bundled models trained on synthetic data.
- Repeated identical notes are indistinguishable by pitch alone.
- Monophonic input, equal temperament at A4 = 440 Hz.

## 10. Future work

1. Retrain the voice-type model on VocalSet or recordings from classmates
   (`train.py --voice-data`), and measure accuracy on real singers.
2. Live pitch display while singing using `streamlit-webrtc`.
3. Onset/energy features in the DTW cost so repeated notes can be separated.
4. Per-student profiles in the database for a teacher view.
5. Indian classical mode: just-intonation swaras relative to a chosen Sa.

## 11. References

1. M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using
   probabilistic threshold distributions," ICASSP 2014.
2. A. de Cheveigne and H. Kawahara, "YIN, a fundamental frequency estimator
   for speech and music," JASA 111(4), 2002.
3. H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for
   spoken word recognition," IEEE Trans. ASSP 26(1), 1978.
4. L. Breiman, "Random Forests," Machine Learning 45, 2001.
5. J. Wilkins, P. Seetharaman, A. Wahl, B. Pardo, "VocalSet: A singing voice
   dataset," ISMIR 2018.
6. B. McFee et al., "librosa: Audio and music signal analysis in Python,"
   SciPy 2015.
7. G. E. Peterson and H. L. Barney, "Control methods used in a study of the
   vowels," JASA 24(2), 1952.
8. B. W. Boehm, *Software Engineering Economics*, Prentice Hall, 1981 (COCOMO).
