# Model Results

Both models are scikit-learn 1.9.1 RandomForests (200 trees, min 2 samples per leaf), refit on all data after evaluation. Numbers come from `models/metrics.json`, written by

```bash
python train.py --voice-data datasets/voice
```

and the model comparison from `python evaluate_voice.py datasets/voice`.

## Voice type

### Data

Real recordings from the **Choral Singing Dataset** (Cuesta et al., 2018; CC BY-NC 4.0, Zenodo record 2649950): 16 singers of the Anton Bruckner Choir in Barcelona, 4 per section (soprano, alto, tenor, bass), each recorded with a close microphone singing three a cappella pieces (Locus Iste, Nino Dios d'Amor Herido, El Rossinyol). That is 48 tracks, about 7 minutes per singer.

- Tracks are linked into `datasets/voice/<section>/<singer>/` (see README) and cut into 6-second excerpts; excerpts that are less than half voiced (rests, breaths) are skipped. This leaves **1030 excerpts** (alto 261, bass 244, soprano 260, tenor 265).
- 600 synthetic scale clips (150 per type, `vibrato/synthetic.py`) are added to the **training side only**. The choir excerpts are song phrases in each part's comfortable range, while the app asks for a full-range scale; the synthetic clips cover that kind of take. They are never part of a test set.
- The dataset does not say outright that singer `k` of a section is the same person in all three pieces, so this was checked: a speaker-ID forest on MFCCs trained on two pieces picked the right singer in the third piece 63-100% of the time (chance 25%). Singer ids are therefore treated as people.

### Evaluation: whole singers held out

Every split keeps all excerpts of a singer on one side (`StratifiedGroupKFold`, 4 folds, one singer per section in each test fold). A plain random split puts other excerpts of the same voice in training and reports **96.6%**, against **90.2%** for the same model on unseen singers, so the forest would partly be recognising people, not voice types.

| | Value |
|---|---|
| Held-out fold (alto/4, bass/4, soprano/2, tenor/2) | **94.6%** of 259 excerpts |
| 4-fold CV, every singer tested once while unseen | **89.2%** (fold mean) |
| Whole recordings of unseen singers (48 tracks, 2-3 min each) | **99.3%** |
| Training rows in the held-out run | 771 real + 600 synthetic |

Held-out fold, per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| alto | 0.98 | 0.95 | 0.97 |
| bass | 0.97 | 0.90 | 0.93 |
| soprano | 1.00 | 0.96 | 0.98 |
| tenor | 0.85 | 0.97 | 0.91 |

Confusion matrix over all four folds, 1030 excerpts (rows = true, columns = predicted; `docs/figures/confusion.png`):

| | alto | bass | soprano | tenor |
|---|---|---|---|---|
| **alto** | 233 | 0 | 17 | 11 |
| **bass** | 0 | 228 | 0 | 16 |
| **soprano** | 19 | 0 | 238 | 3 |
| **tenor** | 25 | 19 | 1 | 220 |

Errors are between neighbouring voices (alto-soprano, tenor-alto, tenor-bass); bass and soprano are never confused. Tenor is the weakest class (83% recall); much of that is one singer (tenor/3), only 58% of whose excerpts were recognised, although a majority vote over that singer's excerpts still says tenor.

Most important features: `pitch_p50` (0.212), `pitch_p5` (0.156), `pitch_p95` (0.073), `mfcc9_mean` (0.067), `mfcc12_std` (0.043), `mfcc11_std` (0.040), `mfcc1_mean` (0.040), `mfcc7_std` (0.028).

### Model comparison

Accuracy on singers left out of training, averaged over three different fold assignments (`evaluate_voice.py`, `docs/figures/voice_models.png`):

| Training data | Features | 6 s excerpts | Whole tracks |
|---|---|---|---|
| synthetic only (previous bundled model) | 29 | 47.8% | 50.0% |
| real, random 80/20 split (leaky) | 29 | 96.6% | - |
| real | 3 (pitch only) | 92.1% | 97.9% |
| real | 29 | 90.2% | 97.2% |
| real + synthetic | 3 (pitch only) | 92.5% | 96.5% |
| **real + synthetic (shipped)** | **29** | **90.4%** | **99.3%** |

Findings:

1. **The synthetic-only model does not transfer.** On real singers it is barely above half right: altos are mostly called soprano and tenors are split between bass and soprano. Its 95.8% on synthetic data only showed that the synthetic classes were separable.
2. **MFCCs overfit to individual voices on short excerpts.** With 16 singers, the 26 timbre features let the forest memorise people; pitch percentiles alone are 2 points better on 6 s excerpts of new singers. On whole recordings the difference disappears and the full feature set is best.
3. **The shipped model** uses all 29 features, trained on real + synthetic data. It is the most accurate on whole recordings, which is what the app classifies (one 8-15 s take), and it keeps working on full-range scale takes (92.5% on unseen synthetic scales, where the real-only model gets 45%).
4. Six-second excerpts beat three-second ones (90.4% vs 87.2% for the shipped setup), which is why `train.py` now cuts 6 s chunks.

Caveats: 16 singers from one choir, one studio and one microphone type is a small sample. A laptop microphone changes MFCCs much more than pitch, so accuracy on app recordings is likely lower than the table, and pitch-only would be the safer fallback if that turns out to matter.

## Singing quality

- Data: synthetic, train 960 / test 240
- Evaluated on a stratified 80/20 split and with 5-fold cross-validation (synthetic data, so no grouping is needed)
- Test accuracy: **99.17%**, 5-fold CV accuracy: **98.75%**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| off-key | 1.00 | 0.99 | 0.99 |
| steady | 0.98 | 1.00 | 0.99 |
| wobbly | 1.00 | 0.99 | 0.99 |

Confusion matrix (rows = true, columns = predicted):

| | off-key | steady | wobbly |
|---|---|---|---|
| **off-key** | 79 | 1 | 0 |
| **steady** | 0 | 80 | 0 |
| **wobbly** | 0 | 1 | 79 |

Most important features:

- `abs_mean` (0.291)
- `median_abs` (0.174)
- `std` (0.155)
- `frac_in_tune` (0.142)
- `wobble_rate` (0.088)
- `mean` (0.059)
- `wobble_std` (0.036)
- `jitter` (0.029)
