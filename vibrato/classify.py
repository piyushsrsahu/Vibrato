from pathlib import Path

import joblib

from . import features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def load(name, folder=MODEL_DIR):
    return joblib.load(Path(folder) / f"{name}.joblib")


def voice_type(clf, y, sr, f0=None):
    """Class probabilities, most likely first."""
    x = features.voice_features(y, sr, f0)
    probs = clf.predict_proba([x])[0]
    pairs = [(str(c), float(p)) for c, p in zip(clf.classes_, probs)]
    return dict(sorted(pairs, key=lambda kv: -kv[1]))


def quality(clf, cents):
    return str(clf.predict([features.stability_features(cents)])[0])
