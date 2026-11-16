"""Compare voice-type models on real singers that were left out of training.

python evaluate_voice.py datasets/voice     # same folder layout as train.py --voice-data

Prints a markdown table: accuracy on 6-second excerpts and on whole recordings.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import train
from vibrato import features, pitch, synthetic

PITCH, ALL = slice(0, 3), slice(None)


def whole_tracks(root):
    X, y, singers = [], [], []
    for f in sorted(Path(root).glob("*/*/*")):
        kind = f.parts[-3]
        if kind in synthetic.VOICE_TYPES and f.suffix.lower() in train.AUDIO_EXT:
            X.append(features.voice_features(pitch.load_audio(f)))
            y.append(kind)
            singers.append(f"{kind}/{f.parts[-2]}")
    return np.array(X), np.array(y), np.array(singers)


def held_out(real, whole, cols, extra=None, seeds=(0, 1, 2)):
    """Accuracy on excerpts and whole tracks of unseen singers, averaged over fold shuffles."""
    X, y, singers = real
    W, wy, ws = whole
    part, full = [], []
    for seed in seeds:
        hits, whole_hits = [], []
        for tr, te in StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(X, y, singers):
            Xa, ya = X[tr][:, cols], y[tr]
            if extra is not None:
                Xa, ya = np.vstack([Xa, extra[0][:, cols]]), np.concatenate([ya, extra[1]])
            clf = train.forest(0).fit(Xa, ya)
            hits += list(clf.predict(X[te][:, cols]) == y[te])
            m = np.isin(ws, singers[te])
            whole_hits += list(clf.predict(W[m][:, cols]) == wy[m])
        part.append(np.mean(hits))
        full.append(np.mean(whole_hits))
    return np.mean(part), np.mean(full)


def main(root):
    real = train.folder_voices(root)
    whole = whole_tracks(root)
    synth = train.synthetic_voices(150)
    X, y, _ = real
    print(f"{len(y)} excerpts and {len(whole[1])} whole tracks from {len(set(real[2]))} singers\n")

    rows = []
    clf = train.forest(0).fit(*synth)
    rows.append(("synthetic only (old model)", "29", clf.score(X, y), clf.score(*whole[:2])))

    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
    leaky = train.forest(0).fit(X[tr], y[tr]).score(X[te], y[te])
    rows.append(("real, random 80/20 split", "29", leaky, None))

    for data, extra in [("real", None), ("real + synthetic", synth)]:
        for name, cols in [("3 (pitch only)", PITCH), ("29", ALL)]:
            rows.append((data, name, *held_out(real, whole, cols, extra)))

    print("| Training data | Features | 6 s excerpts | Whole tracks |")
    print("|---|---|---|---|")
    for data, cols, part, full in rows:
        full = "-" if full is None else f"{full:.1%}"
        print(f"| {data} | {cols} | {part:.1%} | {full} |")


if __name__ == "__main__":
    main(sys.argv[1])
