from datetime import datetime, timedelta

import pytest

from vibrato import history


@pytest.fixture
def conn(tmp_path):
    c = history.connect(tmp_path / "sub" / "h.db")
    yield c
    c.close()


def row(**kw):
    base = dict(
        mode="melody",
        exercise="Ode to Joy",
        transpose=0,
        note_acc=80.0,
        time_acc=75.0,
        mean_cents=22.5,
        quality="steady",
        duration=8.2,
    )
    return {**base, **kw}


def test_connect_creates_folder_and_table(tmp_path):
    path = tmp_path / "new" / "dir" / "h.db"
    history.connect(path).close()
    assert path.exists()
    assert history.fetch(history.connect(path)).empty


def test_add_and_fetch_round_trip(conn):
    rid = history.add(conn, **row())
    df = history.fetch(conn)
    assert len(df) == 1 and df.loc[0, "id"] == rid
    rec = df.iloc[0]
    assert rec.exercise == "Ode to Joy"
    assert rec.note_acc == 80.0 and rec.quality == "steady"


def test_fetch_is_chronological(conn):
    t0 = datetime(2026, 1, 1, 10)
    history.add(conn, created=t0 + timedelta(days=2), **row(note_acc=90))
    history.add(conn, created=t0, **row(note_acc=50))
    history.add(conn, created=t0 + timedelta(days=1), **row(note_acc=70))
    assert list(history.fetch(conn).note_acc) == [50, 70, 90]


def test_fetch_by_exercise(conn):
    history.add(conn, **row())
    history.add(conn, **row(mode="note", exercise="A3", note_acc=100))
    df = history.fetch(conn, exercise="A3")
    assert list(df.exercise) == ["A3"]


def test_unknown_column_rejected(conn):
    with pytest.raises(ValueError):
        history.add(conn, **row(), score=1)


def test_quotes_in_values_are_safe(conn):
    history.add(conn, **row(exercise="Robert'); DROP TABLE sessions;--"))
    assert len(history.fetch(conn)) == 1


def test_clear(conn):
    history.add(conn, **row())
    history.add(conn, **row())
    history.clear(conn)
    assert history.fetch(conn).empty


def test_data_survives_reconnect(tmp_path):
    path = tmp_path / "h.db"
    c = history.connect(path)
    history.add(c, **row())
    c.close()
    assert len(history.fetch(history.connect(path))) == 1


def test_env_var_overrides_path(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBRATO_DB", str(tmp_path / "env.db"))
    assert history.db_path() == tmp_path / "env.db"
