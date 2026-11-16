"""Functional tests: drive the real Streamlit script headlessly, one test per user flow."""

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

from vibrato import history, melodies, pitch, synthetic

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def wav(y, sr=pitch.SR):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "history.db"
    monkeypatch.setenv("VIBRATO_DB", str(path))
    return path


@pytest.fixture
def app(db):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def record(at, y, key="practice_rec"):
    at.audio_input(key=key).set_value(("take.wav", wav(y), "audio/wav")).run()
    assert not at.exception
    return at


def saved(db):
    return history.fetch(history.connect(db))


def test_app_starts_with_three_tabs(app):
    assert [t.label for t in app.tabs] == ["Practice", "Voice type", "History"]
    assert app.sidebar.radio[0].value == "Melody"
    assert app.sidebar.selectbox[0].value == "C major scale"
    assert "`C4`" in app.markdown[0].value
    assert any("No sessions yet" in i.value for i in app.info)


def test_switch_to_single_note(app):
    app.sidebar.radio[0].set_value("Single note").run()
    assert app.sidebar.selectbox[0].label == "Target note"
    assert app.sidebar.selectbox[0].value == "A3"
    assert app.subheader[0].value == "Hold A3"


def test_transpose_moves_the_targets(app):
    app.sidebar.slider[0].set_value(-12).run()
    targets = app.markdown[0].value
    assert "`C3`" in targets and "`C4`" in targets and "`C5`" not in targets


def test_practise_melody_and_save(app, db):
    """UC2: listen, record, see score, session saved."""
    ref = melodies.melody("C major scale")
    record(app, melodies.synth(ref))
    m = metrics(app)
    assert m["Notes in tune"] == "100%"
    assert m["Stability"] == "Steady"
    charts = {c.key for c in app.get("plotly_chart")}
    assert {"pitch_chart", "notes_chart", "history_chart"} <= charts
    rows = saved(db)
    assert len(rows) == 1
    assert rows.loc[0, "exercise"] == "C major scale" and rows.loc[0, "note_acc"] == 100

    app.run()  # any rerun (e.g. moving a slider) must not save the same take twice
    assert len(saved(db)) == 1


def test_slower_take_still_scores(app):
    ref = melodies.melody("Twinkle Twinkle")
    app.sidebar.selectbox[0].set_value("Twinkle Twinkle").run()
    record(app, melodies.synth(ref.at_tempo(70)))
    assert metrics(app)["Notes in tune"] == "100%"


def test_wrong_key_is_flagged(app):
    ref = melodies.melody("C major scale")
    record(app, melodies.synth(ref.transpose(1)))
    m = metrics(app)
    assert m["Notes in tune"] == "0%"
    assert m["Stability"] == "Off-key"
    assert any("sharp" in i.value for i in app.info)


def test_ignore_octave(app):
    low = melodies.synth(melodies.melody("Major arpeggio", transpose=-12))
    app.sidebar.selectbox[0].set_value("Major arpeggio").run()
    record(app, low)
    assert metrics(app)["Notes in tune"] == "0%"
    app.sidebar.checkbox[0].check().run()
    assert metrics(app)["Notes in tune"] == "100%"


def test_practise_single_note(app, db):
    """UC1: hold one note."""
    app.sidebar.radio[0].set_value("Single note").run()
    app.sidebar.selectbox[0].set_value("E3").run()
    record(app, melodies.synth(melodies.single_note("E3", 3)))
    m = metrics(app)
    assert m["Sung note"] == "E3"
    assert int(m["Time in tune"].rstrip("%")) > 90
    assert saved(db).loc[0, "mode"] == "note"


def test_upload_instead_of_recording(app):
    y = melodies.synth(melodies.melody("C major scale"))
    app.get("file_uploader")[0].set_value(("take.wav", wav(y), "audio/wav"))
    app.run()
    assert not app.exception
    assert metrics(app)["Notes in tune"] == "100%"


def test_silent_take_shows_warning(app, db):
    record(app, np.zeros(3 * pitch.SR, dtype=np.float32))
    assert any("No clear singing" in w.value for w in app.warning)
    assert "Notes in tune" not in metrics(app)
    assert saved(db).empty


def test_voice_type(app):
    """UC3: find my voice type."""
    y = synthetic.voice("bass", seconds=6, rng=np.random.default_rng(1))
    record(app, y, key="voice_rec")
    m = metrics(app)
    assert m["Likely voice type"] == "Bass"
    assert " - " in m["Your range"]


def test_history_and_clear(db):
    """UC4: review progress, then clear it."""
    conn = history.connect(db)
    for acc in (40, 60, 80):
        history.add(
            conn,
            mode="melody",
            exercise="Ode to Joy",
            note_acc=acc,
            time_acc=acc,
            mean_cents=100 - acc,
            quality="steady",
            duration=8,
        )
    conn.close()
    at = AppTest.from_file(APP, default_timeout=60).run()
    m = metrics(at)
    assert m["Sessions"] == "3"
    assert m["Best time in tune"] == "80%"
    assert len(at.dataframe) == 2  # history table + typical voice ranges

    at.checkbox(key="confirm_clear").check().run()
    at.button(key="clear").click().run()
    assert not at.exception
    assert saved(db).empty
    assert any("No sessions yet" in i.value for i in at.info)
