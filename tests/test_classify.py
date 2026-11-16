import json

import librosa
import numpy as np
import pytest
import soundfile as sf

import train
from vibrato import classify, features, melodies, pitch, scoring, synthetic

RATE = pitch.SR / pitch.HOP


@pytest.fixture(scope="module")
def voice_model():
    return classify.load("voice_type")


@pytest.fixture(scope="module")
def quality_model():
    return classify.load("quality")


@pytest.fixture(scope="module")
def clip():
    return synthetic.voice("tenor", rng=np.random.default_rng(7))


def test_voice_features_shape(clip):
    x = features.voice_features(clip)
    assert x.shape == (len(features.VOICE_FEATURES),) == (29,)
    assert np.all(np.isfinite(x))


def test_voice_features_ignore_volume(clip):
    a = features.voice_features(clip)
    b = features.voice_features(clip * 0.2)
    assert np.allclose(a, b, rtol=0.05, atol=0.5)


def test_voice_features_need_voiced_audio():
    with pytest.raises(ValueError):
        features.voice_features(np.zeros(pitch.SR, dtype=np.float32))


@pytest.mark.parametrize("kind", synthetic.VOICE_TYPES)
def test_synthetic_voice_stays_in_range(kind):
    y = synthetic.voice(kind, rng=np.random.default_rng(3))
    _, f0, _ = pitch.track(y)
    lo, mid, hi = pitch.note_range(f0)
    rlo, rhi = synthetic.RANGES[kind]
    assert rlo - 1 <= lo and hi <= rhi + 1


def test_stability_features_basic():
    t = np.arange(400) / RATE
    flat = features.stability_features(np.zeros(400))
    sharp = features.stability_features(np.full(400, 100.0))
    wobble = features.stability_features(80 * np.sin(2 * np.pi * 3 * t))
    names = features.STABILITY_FEATURES
    assert len(flat) == len(names)
    assert flat[names.index("frac_in_tune")] == 1
    assert sharp[names.index("abs_mean")] == pytest.approx(100)
    assert sharp[names.index("frac_in_tune")] == 0
    assert wobble[names.index("wobble_rate")] == pytest.approx(3, abs=0.3)
    assert wobble[names.index("wobble_std")] > 40


def test_error_contour_rejects_unknown_label():
    with pytest.raises(ValueError):
        synthetic.error_contour("great")


def test_voice_model_on_unseen_clips(voice_model):
    rng = np.random.default_rng(123)  # training used seed 0
    hits = total = 0
    for kind in synthetic.VOICE_TYPES:
        for _ in range(5):
            probs = classify.voice_type(voice_model, synthetic.voice(kind, rng=rng), pitch.SR)
            assert set(probs) == set(synthetic.VOICE_TYPES)
            assert sum(probs.values()) == pytest.approx(1)
            hits += next(iter(probs)) == kind
            total += 1
    assert hits / total >= 0.8


def test_bass_and_soprano_are_never_confused(voice_model):
    rng = np.random.default_rng(5)
    for kind, other in [("bass", "soprano"), ("soprano", "bass")]:
        for _ in range(3):
            probs = classify.voice_type(voice_model, synthetic.voice(kind, rng=rng), pitch.SR)
            assert probs[kind] > probs[other]


def scored(ref, midi):
    return scoring.score(ref, librosa.midi_to_hz(midi)).cents


@pytest.mark.parametrize(
    "label, change",
    [
        ("steady", lambda m, t: m),
        ("steady", lambda m, t: m + 0.4 * np.sin(2 * np.pi * 6 * t)),  # good vibrato
        ("off-key", lambda m, t: m + 0.8),
        ("off-key", lambda m, t: m - 0.6),
        ("wobbly", lambda m, t: m + 0.9 * np.sin(2 * np.pi * 2.5 * t)),
    ],
)
def test_quality_on_scored_takes(quality_model, label, change):
    ref = melodies.melody("Ode to Joy")
    midi, _ = melodies.contour(ref)
    t = np.arange(len(midi)) / RATE
    assert classify.quality(quality_model, scored(ref, change(midi, t))) == label


def test_quality_on_synthesised_audio(quality_model):
    ref = melodies.melody("Five-note warm-up")
    _, f0, _ = pitch.track(melodies.synth(ref))
    assert classify.quality(quality_model, scoring.score(ref, f0).cents) == "steady"


def test_fit_reports_metrics():
    X, y = train.quality_set(30, seed=1)
    clf, report = train.fit(X, y, features.STABILITY_FEATURES, seed=1)
    assert report["labels"] == sorted(synthetic.QUALITY)
    assert np.array(report["confusion"]).sum() == report["test_size"]
    assert 0 <= report["accuracy"] <= 1
    assert set(clf.predict(X[:5])) <= set(synthetic.QUALITY)


def test_folder_voices_reads_labelled_folders(tmp_path):
    rng = np.random.default_rng(9)
    (tmp_path / "bass" / "ann").mkdir(parents=True)
    (tmp_path / "soprano").mkdir()
    sf.write(tmp_path / "bass/ann/a.wav", synthetic.voice("bass", 6.5, rng=rng), pitch.SR)
    sf.write(tmp_path / "soprano/bea.wav", synthetic.voice("soprano", 6.5, rng=rng), pitch.SR)
    rest = np.concatenate([synthetic.voice("bass", 1.0, rng=rng), np.zeros(2 * pitch.SR)])
    sf.write(tmp_path / "bass/ann/b.wav", rest, pitch.SR)  # mostly silence, skipped
    (tmp_path / "notes.txt").write_text("ignored")
    X, y, singers = train.folder_voices(tmp_path, chunk=3.0)
    assert X.shape == (4, 29)  # two 3 s chunks per 6.5 s file
    assert list(y) == ["bass", "bass", "soprano", "soprano"]
    assert list(singers) == ["bass/ann", "bass/ann", "soprano/bea", "soprano/bea"]


def test_fit_holds_out_whole_singers():
    rng = np.random.default_rng(4)
    y = np.repeat(["bass", "soprano"], 12)
    groups = np.array([f"{k}/{i // 4}" for i, k in enumerate(y)])  # 3 singers per class
    X = rng.normal(size=(24, 3)) + (y == "soprano")[:, None] * 3
    _, report = train.fit(X, y, ["a", "b", "c"], groups=groups)
    assert report["cv_folds"] == 3
    test = set(report["test_singers"])
    assert len(test) == 2 and {s.split("/")[0] for s in test} == {"bass", "soprano"}
    assert report["test_size"] == 8
    assert np.array(report["cv_confusion"]).sum() == 24  # every row predicted once


def test_fit_extra_data_is_training_only():
    rng = np.random.default_rng(6)
    y = np.repeat(["bass", "soprano"], 12)
    groups = np.array([f"{k}/{i // 4}" for i, k in enumerate(y)])
    X = rng.normal(size=(24, 3)) + (y == "soprano")[:, None] * 3
    extra = rng.normal(size=(10, 3)), np.array(["tenor"] * 10)
    clf, report = train.fit(X, y, ["a", "b", "c"], groups=groups, extra=extra)
    assert "tenor" in clf.classes_ and "tenor" in report["labels"]
    assert report["test_size"] == 8 and report["train_size"] == 16 + 10
    assert np.array(report["cv_confusion"]).sum() == 24


def test_train_cli_writes_models(tmp_path, monkeypatch):
    out = tmp_path / "models"
    argv = ["train.py", "--n-voice", "8", "--n-quality", "20", "--seed", "2", "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    train.main()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["voice_type"]["data"] == "synthetic"
    assert metrics["quality"]["test_size"] == 12
    clf = classify.load("quality", folder=out)
    assert classify.quality(clf, np.zeros(200)) in synthetic.QUALITY


def test_train_cli_with_real_folder(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    for kind in ("bass", "soprano"):
        for singer in ("a", "b"):
            (tmp_path / "voice" / kind / singer).mkdir(parents=True)
            take = synthetic.voice(kind, 6.5, rng=rng)
            sf.write(tmp_path / "voice" / kind / singer / "take.wav", take, pitch.SR)
    out = tmp_path / "models"
    argv = ["train.py", "--voice-data", str(tmp_path / "voice"), "--n-voice", "4"]
    monkeypatch.setattr("sys.argv", argv + ["--n-quality", "20", "--out", str(out)])
    train.main()
    report = json.loads((out / "metrics.json").read_text())["voice_type"]
    assert report["data"].endswith("+ 16 synthetic (training only)")
    assert report["test_size"] == 2 and len(report["test_singers"]) == 2
    probs = classify.voice_type(classify.load("voice_type", out), take, pitch.SR)
    assert set(probs) == set(synthetic.VOICE_TYPES)
