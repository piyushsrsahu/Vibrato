"""Train the voice-type and singing-quality models and save them to models/.

python train.py                              # synthetic data only
python train.py --voice-data datasets/voice  # real takes in <type>/<singer>/*.wav
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from vibrato import features, pitch, synthetic
from vibrato.classify import MODEL_DIR

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg"}


def synthetic_voices(n, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for kind in synthetic.VOICE_TYPES:
        for _ in range(n):
            X.append(features.voice_features(synthetic.voice(kind, rng=rng)))
            y.append(kind)
    return np.array(X), np.array(y)


def folder_voices(root, chunk=6.0):
    """root/<voice type>/<singer>/*.wav (or root/<voice type>/<singer>.wav).

    Files are cut into `chunk`-second pieces; pieces that are mostly rests are skipped.
    Returns features, labels and the singer of each piece.
    """
    X, y, singers = [], [], []
    step = int(chunk * pitch.SR)
    for d in sorted(Path(root).iterdir()):
        if d.name not in synthetic.VOICE_TYPES:
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() not in AUDIO_EXT:
                continue
            rel = f.relative_to(d)
            singer = f"{d.name}/{rel.parts[0] if len(rel.parts) > 1 else f.stem}"
            audio = pitch.load_audio(f)
            for s in range(0, max(1, len(audio) - step + 1), step):
                piece = audio[s : s + step]
                _, f0, _ = pitch.track(piece)
                if np.isfinite(f0).mean() < 0.5:
                    continue
                X.append(features.voice_features(piece, f0=f0))
                y.append(d.name)
                singers.append(singer)
    if not X:
        raise SystemExit(f"No usable audio under {root}/<{'|'.join(synthetic.VOICE_TYPES)}>/")
    return np.array(X), np.array(y), np.array(singers)


def quality_set(n, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for kind in synthetic.QUALITY:
        for _ in range(n):
            X.append(features.stability_features(synthetic.error_contour(kind, rng=rng)))
            y.append(kind)
    return np.array(X), np.array(y)


def forest(seed):
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )


def fit(X, y, names, seed=0, groups=None, extra=None):
    """Evaluate on held-out data, then refit on everything.

    `groups` (one singer id per row) makes every split hold out whole singers. `extra` is an
    (X, y) pair that is only ever added to the training side, never scored.
    """
    if groups is None:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
        cv = StratifiedKFold(5)
    else:
        # A random split would put chunks of the same voice on both sides and mostly
        # measure how well the forest recognises a person (97% vs ~90% on the choir data).
        folds = min(5, min(len(set(groups[y == c])) for c in set(y)))
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        tr, te = next(cv.split(X, y, groups))

    def train_on(idx):
        Xa, ya = X[idx], y[idx]
        if extra is not None:
            Xa, ya = np.vstack([Xa, extra[0]]), np.concatenate([ya, extra[1]])
        return forest(seed).fit(Xa, ya)

    clf = train_on(tr)
    yte, pred = y[te], clf.predict(X[te])
    scores, cv_pred = [], np.empty_like(y)
    for a, b in cv.split(X, y, groups):
        cv_pred[b] = train_on(a).predict(X[b])
        scores.append(accuracy_score(y[b], cv_pred[b]))

    labels = [str(c) for c in clf.classes_]
    ranked = sorted(zip(names, clf.feature_importances_), key=lambda kv: -kv[1])
    report = {
        "train_size": len(tr) + (0 if extra is None else len(extra[1])),
        "test_size": len(te),
        "accuracy": round(accuracy_score(yte, pred), 4),
        "cv_folds": len(scores),
        "cv_accuracy": round(float(np.mean(scores)), 4),
        "labels": labels,
        "confusion": confusion_matrix(yte, pred, labels=labels).tolist(),
        "cv_confusion": confusion_matrix(y, cv_pred, labels=labels).tolist(),
        "per_class": classification_report(yte, pred, output_dict=True, zero_division=0),
        "top_features": [[n, round(float(v), 4)] for n, v in ranked[:8]],
    }
    if groups is not None:
        report["test_singers"] = sorted(str(g) for g in set(groups[te]))
    print(classification_report(yte, pred, zero_division=0))
    print("confusion (rows = true, cols = predicted):", labels)
    for lab, row in zip(labels, report["confusion"]):
        print(f"  {lab:>8} {row}")
    print(f"{report['cv_folds']}-fold CV accuracy:", report["cv_accuracy"])
    return train_on(np.arange(len(y))), report


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--voice-data", help="folder with bass/ tenor/ alto/ soprano/ subfolders of audio"
    )
    ap.add_argument("--n-voice", type=int, default=150, help="synthetic clips per voice type")
    ap.add_argument(
        "--n-quality", type=int, default=400, help="synthetic contours per quality label"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(MODEL_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"sklearn": sklearn.__version__}

    t = time.time()
    singers = extra = None
    if args.voice_data:
        X, y, singers = folder_voices(args.voice_data)
        source = f"folder:{args.voice_data}"
        # Real takes are song excerpts; the synthetic scales add the full-range kind of take
        # the app asks for. They only go into training, scores are on real singers alone.
        if args.n_voice:
            extra = synthetic_voices(args.n_voice, args.seed)
            source += f" + {len(extra[1])} synthetic (training only)"
    else:
        X, y = synthetic_voices(args.n_voice, args.seed)
        source = "synthetic"
    print(f"\n== voice type ({source}, {len(y)} clips, {time.time() - t:.0f}s to extract) ==")
    clf, report = fit(X, y, features.VOICE_FEATURES, args.seed, groups=singers, extra=extra)
    joblib.dump(clf, out / "voice_type.joblib", compress=3)
    metrics["voice_type"] = {"data": source, **report}

    X, y = quality_set(args.n_quality, args.seed)
    print(f"\n== quality (synthetic, {len(y)} contours) ==")
    clf, report = fit(X, y, features.STABILITY_FEATURES, args.seed)
    joblib.dump(clf, out / "quality.joblib", compress=3)
    metrics["quality"] = {"data": "synthetic", **report}

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nsaved models + metrics.json to {out}/")


if __name__ == "__main__":
    main()
