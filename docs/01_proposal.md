# Project Proposal: Vibrato

**Course:** Software Engineering Lab (B.Tech CSE, AI/ML), 3rd year
**Project type:** Mini project, single developer

## 1. Problem

Music students practise singing alone most of the time. Without a teacher in
the room they cannot tell whether a note is slightly flat or sharp, and small
pitch errors become habits. Existing tuner apps show the current note but do
not compare a whole phrase against a reference, and they break down when the
student sings slower or faster than the reference.

## 2. Proposed solution

Vibrato is a web app that:

1. lets the student pick a target note or a short reference melody,
2. records the student singing through the browser microphone (or accepts an
   uploaded file),
3. tracks the sung pitch frame by frame with the pYIN algorithm,
4. aligns the take to the reference with Dynamic Time Warping (DTW) so tempo
   differences do not count as mistakes,
5. plots the sung pitch curve against the target and reports a score
   (% of notes within +/-50 cents and the average cents error),
6. estimates the singer's voice type (soprano / alto / tenor / bass) and rates
   the take as steady / wobbly / off-key using small machine-learning models,
7. stores every practice session in SQLite and shows progress over time.

## 3. Objectives

- Working end-to-end prototype runnable on a student laptop.
- Pitch accuracy within a few cents on clean tones (verified by unit tests).
- Scoring that is robust to tempo changes (verified by tests with stretched takes).
- Automated test suite covering unit, integration and functional levels.

## 4. Scope

In scope: monophonic singing, equal temperament (A4 = 440 Hz), a built-in
library of short public-domain melodies, single-user local history.

Out of scope: polyphonic audio, real-time pitch display while recording,
lyrics, user accounts, cloud deployment.

## 5. Technology

| Area | Choice | Reason |
|---|---|---|
| Language | Python 3.12 | Course language, strong audio/ML ecosystem |
| Audio analysis | librosa (pYIN, DTW, MFCC) | Well-tested reference implementations |
| ML | scikit-learn RandomForest | Works on small tabular feature sets, no GPU |
| UI | Streamlit (`st.audio_input`) | Browser recording with no JavaScript |
| Charts | Plotly | Interactive pitch curves |
| Storage | SQLite | Zero-config, ships with Python |
| Testing | pytest + Streamlit AppTest | Unit, integration and headless UI tests |
| VCS | Git + GitHub | Incremental, traceable history |

## 6. Expected outcome

A demo-ready app, a test suite, and SDLC documents (requirements, design,
test report, project plan, final report).
