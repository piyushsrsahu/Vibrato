"""Train the voice-type and singing-quality models and save them to models/.

python train.py                            # synthetic data
python train.py --voice-data data/voice    # real takes in data/voice/<type>/*.wav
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
from sklearn.model_selection import cross_val_score, train_test_split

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


def folder_voices(root, chunk=3.0, per_file=5):
    """root/<voice type>/**/*.wav, long files cut into `chunk`-second pieces."""
    X, y = [], []
    step = int(chunk * pitch.SR)
    for d in sorted(Path(root).iterdir()):
        if d.name not in synthetic.VOICE_TYPES:
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() not in AUDIO_EXT:
                continue
            audio = pitch.load_audio(f)
            starts = range(0, max(1, len(audio) - step + 1), step)
            for s in list(starts)[:per_file]:
                try:
                    X.append(features.voice_features(audio[s : s + step]))
                except ValueError:  # silent chunk
                    continue
                y.append(d.name)
    if not X:
        raise SystemExit(f"No usable audio under {root}/<{'|'.join(synthetic.VOICE_TYPES)}>/")
    return np.array(X), np.array(y)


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


def fit(X, y, names, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    clf = forest(seed).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    labels = [str(c) for c in clf.classes_]
    ranked = sorted(zip(names, clf.feature_importances_), key=lambda kv: -kv[1])
    report = {
        "train_size": len(ytr),
        "test_size": len(yte),
        "accuracy": round(accuracy_score(yte, pred), 4),
        "cv5_accuracy": round(cross_val_score(forest(seed), X, y, cv=5).mean(), 4),
        "labels": labels,
        "confusion": confusion_matrix(yte, pred, labels=labels).tolist(),
        "per_class": classification_report(yte, pred, output_dict=True, zero_division=0),
        "top_features": [[n, round(float(v), 4)] for n, v in ranked[:8]],
    }
    print(classification_report(yte, pred, zero_division=0))
    print("confusion (rows = true, cols = predicted):", labels)
    for lab, row in zip(labels, report["confusion"]):
        print(f"  {lab:>8} {row}")
    print("5-fold CV accuracy:", report["cv5_accuracy"])
    # the shipped model is refit on all the data once it has been evaluated
    return clf.fit(X, y), report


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
    if args.voice_data:
        X, y = folder_voices(args.voice_data)
        source = f"folder:{args.voice_data}"
    else:
        X, y = synthetic_voices(args.n_voice, args.seed)
        source = "synthetic"
    print(f"\n== voice type ({source}, {len(y)} clips, {time.time() - t:.0f}s to extract) ==")
    clf, report = fit(X, y, features.VOICE_FEATURES, args.seed)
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
