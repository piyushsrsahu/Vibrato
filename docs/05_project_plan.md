# Project Management Plan

## 1. Process model

Incremental model. Each increment delivers a working, tested slice and is
pushed to GitHub before the next one starts. Requirements and design were
fixed up front (small, well-understood scope); code is built in five
increments.

## 2. Work breakdown and schedule

| # | Increment | Deliverables | Planned |
|---|---|---|---|
| 0 | Planning & analysis | Proposal, requirements, use cases, design | Week 1 |
| 1 | Pitch tracking | Project skeleton, `pitch.py`, unit tests | Week 2 |
| 2 | Reference + scoring | `melodies.py`, `scoring.py` (DTW), unit + integration tests | Week 3-4 |
| 3 | ML models | `features.py`, `synthetic.py`, `classify.py`, training script, saved models | Week 5 |
| 4 | UI + storage | `app.py` (Streamlit), `history.py` (SQLite) | Week 6 |
| 5 | Functional tests & release | AppTest functional tests, README, test report, final report | Week 7-8 |

```
Week        1    2    3    4    5    6    7    8
Analysis  ####
Pitch          ####
Scoring             #########
ML                            ####
UI/DB                              ####
Testing        ......................  #########
Docs      ####                              ####
```

## 3. Resource estimation

**Planning estimate (basic COCOMO, organic mode)** with an expected size of
1.2 KLOC:

- Effort `E = 2.4 * KLOC^1.05 = 2.4 * 1.2^1.05 = 2.9 person-months`
- Duration `D = 2.5 * E^0.38 = 2.5 * 2.9^0.38 = 3.7 months`
- Staff `E / D = 0.8 persons`

COCOMO is calibrated on industrial projects, so this overestimates a lab
project built with high-level libraries; it is used here as a sanity check
that one developer is enough. See section 7 for actual size.

**Hardware / software resources**

| Resource | Detail | Cost |
|---|---|---|
| Laptop | Any 64-bit CPU, 8 GB RAM, microphone | Existing |
| Python 3.12 + libraries | librosa, numpy, scikit-learn, streamlit, plotly, pandas | Free (open source) |
| GitHub | Private repository | Free |
| Dataset (optional) | VocalSet (CC BY 4.0) for retraining on real voices | Free |

## 4. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| pYIN octave errors on breathy voices | Medium | Medium | Restrict search range C2-C6; median per note; "ignore octave" option |
| Browser blocks mic | Low | High | File upload fallback |
| Real labelled voice data not available in time | High | Medium | Synthetic training data + retraining script for real data |
| Repeated notes merge in DTW | Medium | Low | Per-note median, documented limitation |
| Library API changes (librosa 1.x) | Low | Medium | Pinned versions in `requirements.txt` |

## 5. Configuration management

- Git, single `main` branch, one or more commits per increment, pushed after each increment.
- Dependencies pinned in `requirements.txt`.
- Trained models versioned in `models/` with their metrics.

## 6. Quality assurance

- pytest unit tests per module, integration tests for the audio -> score pipeline,
  Streamlit AppTest functional tests for the UI flows.
- All tests must pass before an increment is pushed.

## 7. Actuals

| Item | Planned | Actual |
|---|---|---|
| Increments delivered | 5 | 5, in planned order |
| Source size | 1.2 KLOC | 0.84 KLOC (+ ~0.77 KLOC tests) |
| COCOMO effort | 2.9 PM | 2.0 PM on actual size |
| Automated tests | unit + integration + functional | 93 tests, 98% coverage |
| Risk "no real labelled data" | mitigated with synthetic data | happened; synthetic data + retraining script used |
| Risk "repeated notes merge" | per-note median | happened; documented as a limitation |
| Unplanned work | - | DTW key-offset search after tests exposed a scoring defect |

See `06_final_report.md` for the full summary.
