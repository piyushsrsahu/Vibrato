# Research Notes

Background reading summarised for the report's literature/theory chapter.

## Pitch and cents

- Equal temperament: `f = 440 * 2^((m - 69) / 12)` where `m` is the MIDI note
  number (A4 = 69).
- Cents measure small intervals: `1200 * log2(f1 / f2)`. 100 cents = 1 semitone.
  Trained listeners notice errors of roughly 5-25 cents depending on context;
  +/-50 cents is the point where a note is closer to the neighbouring
  semitone, so it is used as the pass/fail threshold.

## Pitch detection: YIN and pYIN

- **YIN** (de Cheveigne & Kawahara, 2002): autocorrelation-style method using
  a cumulative mean normalised difference function and a single threshold to
  pick the period. Fast but makes octave errors and has a hard voiced/unvoiced
  decision.
- **pYIN** (Mauch & Dixon, ICASSP 2014): runs YIN over a distribution of
  thresholds to get several pitch candidates per frame with probabilities,
  then decodes a smooth pitch track with an HMM. Fewer octave jumps and a
  per-frame voicing probability. Available as `librosa.pyin`.
- Settings used: frame 2048 samples (93 ms at 22.05 kHz), hop 512 (23 ms),
  search range C2-C6, which covers bass to soprano.

## Dynamic Time Warping

- Classic DTW (Sakoe & Chiba, 1978) aligns two sequences by finding a
  monotonic path through a pairwise cost matrix with minimum total cost,
  allowing one sequence to be locally stretched or compressed.
- Complexity O(N*M); for a 15 s take at 43 frames/s this is ~650 x 650, trivial.
- `librosa.sequence.dtw` accepts a precomputed cost matrix `C`, which lets us
  use semitone distance and an octave-folded variant.
- Known limitation: two identical consecutive notes have the same cost profile,
  so DTW cannot tell where one ends and the next begins. Per-note medians keep
  the score stable in that case.

## Timbre features: MFCC

- Mel-frequency cepstral coefficients summarise the spectral envelope (vocal
  tract shape / formants) independent of pitch to a good extent.
- Voice types differ in both range and timbre (formant positions, spectral
  tilt), so range percentiles + MFCC statistics form the feature vector.

## Voice types (approximate classical ranges)

| Type | Range | MIDI |
|---|---|---|
| Bass | E2-E4 | 40-64 |
| Tenor | C3-C5 | 48-72 |
| Alto | F3-F5 | 53-77 |
| Soprano | C4-C6 | 60-84 |

Ranges overlap heavily, so prediction is probabilistic and best from a take
that covers the singer's whole comfortable range.

## Random Forest

- Ensemble of decision trees on bootstrap samples with random feature
  subsets (Breiman, 2001). Handles mixed-scale features without
  normalisation, resists overfitting on small datasets, and exposes feature
  importances that are easy to explain in a report.

## VocalSet dataset

- Wilkins et al., ISMIR 2018. ~10 hours of 20 professional singers
  (9 female, 11 male) performing scales, arpeggios, long tones and excerpts
  with 17 techniques (straight, vibrato, breathy, vocal fry, ...). CC BY 4.0, on Zenodo.
- Voice-type labels are not part of the folder structure; singers must be
  mapped to types manually from the dataset documentation before training.
- Technique folders (`straight`, `vibrato`, ...) are a natural source of
  "steady" examples for the quality model; "wobbly" and "off-key" examples
  are not labelled in VocalSet and would need to be generated or annotated.

## Choral Singing Dataset (used for the voice model)

- Cuesta, Gomez, Martorell and Loaiciga, ICMPC 2018. 16 singers of the Anton
  Bruckner Choir (Barcelona), 4 per SATB section, each with an individual
  cardioid close mic, singing three a cappella pieces. 48 mono 44.1 kHz WAVs
  (~1.1 GB zipped) plus f0 and note annotations. CC BY-NC 4.0 on Zenodo.
- Chosen over VocalSet because the voice-type label comes with the data (the
  file name carries the choir section) and the four-per-section design allows
  a balanced leave-singers-out evaluation.
- A choir section is assigned by range, so section = voice type is a fair
  label. The excerpts are song phrases inside the part's comfortable range
  (mean p50: bass D3, tenor A3, alto D#4, soprano G4), not full-range scales.

## Evaluating on people, not clips (finding during increment 6)

- Excerpts of one recording share the singer's timbre and range. If they land
  on both sides of a random split, the classifier can win by recognising the
  person. A speaker-ID check made the risk concrete: MFCC features alone
  identified which of the 4 singers in a section was singing, in a piece the
  model had not seen, 63-100% of the time (chance 25%).
- Measured effect: random 80/20 split 96.6% vs 90.2% with whole singers held
  out (`StratifiedGroupKFold`). This is the same issue as speaker-independent
  evaluation in speech recognition.
- With so few singers, the 26 MFCC statistics also hurt slightly on short
  excerpts of new singers (90.2% vs 92.1% with pitch percentiles alone). Over
  a whole recording the per-person noise averages out and the full feature set
  is best (99.3%).
- A model trained only on synthetic voices reached 47.8% on these singers: the
  synthetic formant/timbre model does not match real recordings, and its voice
  ranges sit 2-5 semitones above where real choir parts sing.

## Transposition-invariant alignment (finding during increment 2)

- DTW minimises cost, so if the cost is absolute pitch difference it will
  happily misalign a wrongly-pitched take to make it look better: in a C major
  scale sung one semitone sharp, the sung E (really F) gets matched to the
  reference F and is reported as in tune.
- Query-by-humming systems face the same problem and normalise for key
  before matching. Normalising by mean/median pitch is fragile (a long-held
  note shifts the median by several semitones - this broke a test), so the
  project searches all global offsets in half-semitone steps (49 DTW runs,
  ~0.2 s for a 15 s take) and keeps the cheapest alignment. Scoring then
  uses absolute pitch along that alignment.
