# Testing

## 1. Strategy

| Level | Tool | Scope |
|---|---|---|
| Unit | pytest | One module at a time with synthetic inputs (pure tones, hand-built f0 tracks, temp SQLite files) |
| Integration | pytest | Synthesised audio through `load_audio -> track -> score`, plus the classifiers on scoring output |
| Functional | Streamlit `AppTest` | The real `app.py` run headlessly; widgets set and recordings injected exactly as a user would |
| Manual / exploratory | Browser | Layout, charts, upload flow with a generated "human" take |

Principles:
- No test depends on a microphone or on files outside the repo; audio is
  synthesised inside the tests, so results are deterministic.
- Every test that touches the database uses a temporary file (`tmp_path` or the
  `VIBRATO_DB` environment variable).
- Random generators are seeded; the classifier tests use seeds that were not
  used for training.
- Accuracy on real singers needs the 1 GB Choral Singing Dataset, which is not
  in the repo, so it is measured separately (`evaluate_voice.py`, results in
  `model_results.md`). The unit tests check the evaluation logic itself:
  whole singers held out, synthetic clips used for training only.

## 2. Traceability (requirements -> tests)

| Req | Tests |
|---|---|
| FR1 single note | `test_single_note`, `test_single_note_reference`, `test_practise_single_note` |
| FR2 melody, transpose, tempo | `test_transpose*`, `test_seconds_follow_tempo`, `test_transpose_moves_the_targets` |
| FR3 reference audio | `test_synth_*` |
| FR4 record / upload | `test_practise_melody_and_save`, `test_upload_instead_of_recording`, `test_load_audio_resamples`, `test_uploaded_file_round_trip` |
| FR5 pitch, notes, cents | `test_note_name*`, `test_cents_*`, `test_track_*` |
| FR6 DTW tempo tolerance | `test_tempo_changes_do_not_cost_points`, `test_uneven_tempo`, `test_slower_take_still_aligns`, `test_slower_take_still_scores` |
| FR7 chart | `test_practise_melody_and_save` (chart keys present) |
| FR8 scores | `test_perfect_take`, `test_small_error_still_in_tune`, `test_semitone_sharp_is_out_of_tune`, `test_single_wrong_note_is_caught` |
| FR9 ignore octave | `test_octave_down_needs_octave_free`, `test_octave_lower_with_octave_free`, `test_ignore_octave` |
| FR10 voice type | `test_voice_model_on_unseen_clips`, `test_bass_and_soprano_are_never_confused`, `test_voice_type`, `test_fit_holds_out_whole_singers`, `test_fit_extra_data_is_training_only`, `test_train_cli_with_real_folder` |
| FR11 stability | `test_quality_on_scored_takes`, `test_quality_on_synthesised_audio`, `test_wrong_key_is_flagged` |
| FR12 save | `test_add_and_fetch_round_trip`, `test_practise_melody_and_save` (saved exactly once) |
| FR13 history, clear | `test_fetch_*`, `test_clear`, `test_history_and_clear` |
| NFR2 accuracy < 5 cents | `test_track_pure_tone` (110-880 Hz) |
| NFR5 UI-independent core | all unit tests import `vibrato` without Streamlit |
| NFR6 bad input | `test_silent_take_raises`, `test_silent_take_shows_warning`, `test_voice_features_need_voiced_audio` |

## 3. Selected test cases

| ID | Test | Input | Expected | Result |
|---|---|---|---|---|
| TC01 | `test_track_pure_tone[440]` | 1.5 s sine at 440 Hz | median f0 within 5 cents, >80% voiced | Pass |
| TC02 | `test_track_silence_is_unvoiced` | 1 s of zeros | every frame NaN | Pass |
| TC03 | `test_perfect_take` | f0 track identical to C major scale | 100% notes, 0 cents | Pass |
| TC04 | `test_tempo_changes_do_not_cost_points[0.5]` | same take at double speed | 100% notes | Pass |
| TC05 | `test_semitone_sharp_is_out_of_tune` | scale +100 cents | 0% notes, mean 100 cents | Pass (failed before the key-offset fix) |
| TC06 | `test_single_wrong_note_is_caught` | F4 sung +150 cents | only note 4 out, 87.5% | Pass |
| TC07 | `test_uneven_tempo` | rushed start, long top note | 100% notes | Pass (failed with the first fix) |
| TC08 | `test_octave_down_needs_octave_free` | scale one octave down | 0% normally, 100% with ignore octave | Pass |
| TC09 | `test_noisy_take` | synthesised Ode to Joy + white noise | >= 90% notes | Pass |
| TC10 | `test_quality_on_scored_takes[wobbly]` | 2.5 Hz +/-90 cent wobble | "wobbly" | Pass |
| TC11 | `test_quality_on_scored_takes[steady-1]` | 6 Hz +/-40 cent vibrato | "steady" | Pass |
| TC12 | `test_quotes_in_values_are_safe` | exercise name with `'); DROP TABLE` | row stored, table intact | Pass |
| TC13 | `test_practise_melody_and_save` | recorded scale via AppTest | 100%, steady, 1 row, still 1 row after rerun | Pass |
| TC14 | `test_silent_take_shows_warning` | 3 s silent recording | warning, no metrics, nothing saved | Pass |
| TC15 | `test_voice_type` | synthetic bass scale | "Bass" | Pass |
| TC16 | `test_history_and_clear` | 3 stored sessions, then clear | "Sessions 3", then empty | Pass |
| TC17 | `test_fit_holds_out_whole_singers` | 2 classes x 3 singers x 4 clips | test fold = one whole singer per class, every clip predicted once in CV | Pass |
| TC18 | `test_train_cli_with_real_folder` | `<type>/<singer>/take.wav` folder + 16 synthetic clips | synthetic clips never in the test set, model predicts all 4 types | Pass |

## 4. Results

```
$ pytest --cov=vibrato --cov=app --cov=train
96 passed in ~37 s

Name                   Stmts   Miss  Cover
app.py                   165      1    99%
train.py                 117      2    98%
vibrato/classify.py       13      0   100%
vibrato/features.py       27      0   100%
vibrato/history.py        34      0   100%
vibrato/melodies.py       75      0   100%
vibrato/pitch.py          35      0   100%
vibrato/scoring.py        55      1    98%
vibrato/synthetic.py      73      0   100%
TOTAL                    595      4    99%
```

| File | Tests |
|---|---|
| test_pitch.py | 18 |
| test_melodies.py | 10 |
| test_scoring.py | 17 |
| test_integration.py | 7 |
| test_classify.py | 23 |
| test_history.py | 9 |
| test_app.py | 12 |
| **Total** | **96** |

## 5. Defects found by testing

| # | Found by | Defect | Fix |
|---|---|---|---|
| D1 | TC05 | A take one semitone sharp scored 12.5% notes in tune: DTW warped wrong notes onto other reference notes with the same pitch | Alignment searches global key offsets, scoring stays absolute |
| D2 | TC07 | First fix guessed the key offset from median pitch; a long-held note moved the median by 5 semitones and broke alignment | Search every offset in +/-12 semitones (0.2 s) |
| D3 | Manual | Per-note bar chart showed nothing for notes sung spot on (zero-height bars) | Dot chart with a +/-50 cent band |
| D4 | Manual | Exercise lines in the history chart had near-identical colours | Qualitative colour palette |
| D5 | Model evaluation | Voice model confused soprano/alto (83%) because training clips were random notes, unlike the scale the app asks for | Training clips are scales over 50-100% of the range (96%) |
| D6 | Evaluation on real singers | The synthetic-only voice model scored 47.8% on real choir singers (50% of whole recordings); altos were called soprano, tenors bass or soprano | Retrained on the Choral Singing Dataset plus synthetic scales: 90.4% of excerpts, 99.3% of whole recordings of unseen singers |
| D7 | Evaluation on real singers | A random 80/20 split reported 96.6% because excerpts of the same singer were in both train and test | Splits hold out whole singers (`StratifiedGroupKFold`); honest figure 90.2% for the same model |

## 6. Manual test log

| Step | Observation |
|---|---|
| Start app (`streamlit run app.py`) | Three tabs, sidebar defaults to C major scale at 100 BPM |
| Upload a generated take: scale at 80 BPM, 5.5 Hz vibrato, A4 70 cents flat | 88% notes, 87% time, 19 cents, Steady; tip names A4 (-70 cents); A4 dot red, others green |
| Voice tab: synthetic tenor scale | Tenor 84%, range D#3-A#4, tip to transpose (Tenor 89% after retraining on real singers) |
| History tab with 7 seeded sessions + the new take | 8 sessions, progress chart per exercise, labelled table |
