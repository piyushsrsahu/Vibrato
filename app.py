import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from vibrato import classify, history, melodies, pitch, scoring, synthetic

st.set_page_config(page_title="Vibrato - singing pitch trainer", layout="wide")

GREEN, RED, BLUE = "#2ea043", "#d1242f", "#1f6feb"
AUDIO_TYPES = ["wav", "mp3", "ogg", "flac", "m4a"]
TIPS = {
    "steady": "Nice and steady - the pitch holds well.",
    "wobbly": "The pitch wavers slowly around the note. "
    "Keep the breath supported and hold the note still.",
    "off-key": "Steady, but consistently away from the target. "
    "Listen to the reference again and match it before singing.",
}


@st.cache_resource
def models():
    return classify.load("voice_type"), classify.load("quality")


@st.cache_data(show_spinner=False)
def analyse(audio):
    y = pitch.load_audio(io.BytesIO(audio))
    times, f0, _ = pitch.track(y)
    return y, times, f0


@st.cache_data(show_spinner=False)
def reference_audio(ref):
    return melodies.synth(ref)


def note_axis(fig, lo, hi):
    lo, hi = int(np.floor(lo)) - 1, int(np.ceil(hi)) + 1
    step = 1 if hi - lo <= 16 else 2
    ticks = list(range(lo, hi + 1, step))
    fig.update_yaxes(
        title="Note", tickvals=ticks, ticktext=[pitch.midi_name(m) for m in ticks], range=[lo, hi]
    )


def pitch_chart(times, f0, res):
    user = pitch.to_midi(f0)
    t = times[res.frames]
    fig = go.Figure()
    fig.add_scatter(x=t, y=res.target + 0.5, line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(
        x=t,
        y=res.target - 0.5,
        fill="tonexty",
        fillcolor="rgba(46,160,67,0.15)",
        line=dict(width=0),
        hoverinfo="skip",
        name="+/-50 cents",
    )
    fig.add_scatter(x=t, y=res.target, name="Target", line=dict(color=GREEN, width=2, shape="hv"))
    fig.add_scatter(x=times, y=user, name="You", line=dict(color=BLUE, width=2))
    note_axis(fig, min(np.nanmin(user), res.target.min()), max(np.nanmax(user), res.target.max()))
    fig.update_xaxes(title="Time (s)")
    fig.update_layout(
        height=400, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08)
    )
    return fig


def notes_chart(notes):
    labels = [f"{i + 1}. {n['note']}" for i, n in enumerate(notes)]
    cents = [n["cents"] for n in notes]
    # dots, not bars: a spot-on note would be an invisible zero-height bar
    fig = go.Figure(
        go.Scatter(
            x=labels,
            y=cents,
            mode="markers",
            marker=dict(size=14, color=[GREEN if n["in_tune"] else RED for n in notes]),
            hovertemplate="%{x}: %{y:+.0f} cents<extra></extra>",
        )
    )
    fig.add_hrect(y0=-50, y1=50, fillcolor="rgba(46,160,67,0.12)", line_width=0)
    fig.add_hline(y=0, line_color="gray", line_width=1)
    lim = max(100, max(abs(c) for c in cents) + 20)
    fig.update_yaxes(title="Cents (+ sharp / - flat)", range=[-lim, lim])
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def take_input(label, key):
    rec = st.audio_input(label, key=f"{key}_rec")
    up = st.file_uploader("...or upload a recording", type=AUDIO_TYPES, key=f"{key}_file")
    return rec or up


voice_model, quality_model = models()
conn = history.connect()

with st.sidebar:
    st.title("Vibrato")
    st.caption("Singing pitch trainer")
    mode = st.radio("Practise", ["Melody", "Single note"], horizontal=True)
    if mode == "Melody":
        name = st.selectbox("Melody", list(melodies.MELODIES))
        base = melodies.MELODIES[name]
        transpose = st.slider(
            "Transpose (semitones)",
            -12,
            12,
            0,
            help="The melodies sit around middle C. Deeper voices: try -12 (one octave down).",
        )
        bpm = st.slider("Tempo (BPM)", 50, 160, int(base.bpm))
        ref = melodies.melody(name, transpose, bpm)
        exercise = name
    else:
        note = st.selectbox(
            "Target note", melodies.NOTE_CHOICES, index=melodies.NOTE_CHOICES.index("A3")
        )
        secs = st.slider("Hold for (seconds)", 2, 10, 4)
        ref = melodies.single_note(note, secs)
        transpose, exercise = 0, note
    octave_free = st.checkbox(
        "Ignore octave", help="Score a take sung an octave above or below the reference."
    )

practice, voice, past = st.tabs(["Practice", "Voice type", "History"])

with practice:
    st.subheader(exercise if mode == "Melody" else f"Hold {exercise}")
    st.markdown("Target: " + "  ".join(f"`{n}`" for n, _ in ref.sung))
    st.caption(f"{ref.seconds:.1f} s" + (f" at {ref.bpm:.0f} BPM" if mode == "Melody" else ""))
    st.write("1. Listen to the reference")
    st.audio(reference_audio(ref), sample_rate=pitch.SR)
    st.write("2. Sing it back")
    take = take_input("Record your take", "practice")

    if take:
        with st.spinner("Tracking pitch..."):
            y, times, f0 = analyse(take.getvalue())
        try:
            res = scoring.score(ref, f0, octave_free=octave_free)
        except ValueError as e:
            st.warning(str(e))
            res = None

        if res:
            quality = classify.quality(quality_model, res.cents)
            cols = st.columns(4)
            if mode == "Melody":
                cols[0].metric(
                    "Notes in tune",
                    f"{res.note_acc:.0f}%",
                    help="Notes whose median error is within +/-50 cents",
                )
            else:
                cols[0].metric("Sung note", pitch.note_name(np.nanmedian(f0)))
            cols[1].metric(
                "Time in tune",
                f"{res.time_acc:.0f}%",
                help="Share of sung frames within +/-50 cents",
            )
            cols[2].metric("Average error", f"{res.mean_cents:.0f} cents")
            cols[3].metric("Stability", quality.capitalize())

            tip = TIPS[quality]
            off = res.mean_offset
            if abs(off) >= 15:
                tip += f" On average you are {abs(off):.0f} cents {'sharp' if off > 0 else 'flat'}."
            missed = [n for n in res.notes if not n["in_tune"]]
            if mode == "Melody" and missed:
                worst = max(missed, key=lambda n: abs(n["cents"]))
                tip += f" Furthest off: {worst['note']} ({worst['cents']:+.0f} cents)."
            st.info(tip)

            st.plotly_chart(pitch_chart(times, f0, res), key="pitch_chart")
            if mode == "Melody":
                st.markdown("**Per note**")
                st.plotly_chart(notes_chart(res.notes), key="notes_chart")

            # Streamlit reruns the script on every widget change; save each take once.
            saved = st.session_state.setdefault("saved", set())
            key = (take.file_id, exercise, transpose, octave_free)
            if key not in saved:
                history.add(
                    conn,
                    mode="melody" if mode == "Melody" else "note",
                    exercise=exercise,
                    transpose=transpose,
                    note_acc=res.note_acc,
                    time_acc=res.time_acc,
                    mean_cents=res.mean_cents,
                    quality=quality,
                    duration=len(y) / pitch.SR,
                )
                saved.add(key)
                st.toast("Saved to history")

    with st.expander("How is this scored?"):
        st.markdown(
            "- Your pitch is tracked every 23 ms with **pYIN** and converted to notes and cents "
            "(100 cents = 1 semitone).\n"
            "- **Dynamic Time Warping** lines your take up with the reference, so singing slower "
            "or faster is not a mistake.\n"
            "- A note is **in tune** when its median error is within **+/-50 cents**.\n"
            "- A RandomForest model looks at how your error moves over time and rates the take "
            "**steady**, **wobbly** or **off-key**."
        )

with voice:
    st.subheader("Find your voice type")
    st.write(
        "Sing a slow scale (or a smooth glide) from your **lowest** comfortable note up to your "
        "**highest** and back down, on an open vowel like *aah*. 8-15 seconds is plenty."
    )
    vtake = take_input("Record your range", "voice")
    if vtake:
        with st.spinner("Listening..."):
            y, times, f0 = analyse(vtake.getvalue())
        span = pitch.note_range(f0)
        if span is None or np.isfinite(f0).sum() < 10:
            st.warning("No clear singing found - try again closer to the mic.")
        else:
            lo, mid, hi = span
            probs = classify.voice_type(voice_model, y, pitch.SR, f0)
            best = next(iter(probs))
            c1, c2 = st.columns(2)
            c1.metric(
                "Likely voice type",
                best.capitalize(),
                f"{probs[best]:.0%} confidence",
                delta_color="off",
                delta_arrow="off",
            )
            c2.metric("Your range", f"{pitch.midi_name(lo)} - {pitch.midi_name(hi)}")
            fig = go.Figure(
                go.Bar(
                    x=[probs[k] for k in synthetic.VOICE_TYPES],
                    y=[k.capitalize() for k in synthetic.VOICE_TYPES],
                    orientation="h",
                    marker_color=[
                        BLUE if k == best else "lightgray" for k in synthetic.VOICE_TYPES
                    ],
                )
            )
            fig.update_xaxes(range=[0, 1], tickformat=".0%")
            fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, key="voice_chart")
            # the built-in melodies are centred around G4 (MIDI 67)
            shift = int(np.clip(round(mid - 67), -12, 12))
            if abs(shift) >= 3:
                st.caption(
                    f"Tip: set Transpose to about {shift:+d} so the melodies sit "
                    "in the middle of your range."
                )
    st.markdown("**Typical ranges**")
    st.dataframe(
        pd.DataFrame(
            [
                (k.capitalize(), pitch.midi_name(a), pitch.midi_name(b))
                for k, (a, b) in synthetic.RANGES.items()
            ],
            columns=["Voice type", "Low", "High"],
        ),
        hide_index=True,
        width="content",
    )
    st.caption("Ranges overlap, so the prediction is a guide rather than a verdict.")

with past:
    df = history.fetch(conn)
    if df.empty:
        st.info("No sessions yet - record a take in the Practice tab and it will show up here.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Sessions", len(df))
        c2.metric("Best time in tune", f"{df.time_acc.max():.0f}%")
        c3.metric("Last 5 (time in tune)", f"{df.time_acc.tail(5).mean():.0f}%")

        pick = st.selectbox("Exercise", ["All"] + sorted(df.exercise.unique()), key="hist_ex")
        view = df if pick == "All" else df[df.exercise == pick]
        metric = st.radio(
            "Show",
            ["time_acc", "note_acc", "mean_cents"],
            horizontal=True,
            key="hist_metric",
            format_func={
                "time_acc": "Time in tune %",
                "note_acc": "Notes in tune %",
                "mean_cents": "Average error (cents)",
            }.get,
        )
        fig = px.line(
            view,
            x="created",
            y=metric,
            color="exercise",
            markers=True,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(
            height=350, margin=dict(l=10, r=10, t=10, b=10), xaxis_title=None, yaxis_title=None
        )
        st.plotly_chart(fig, key="history_chart")

        st.dataframe(
            view.sort_values("created", ascending=False).drop(columns=["id"]),
            hide_index=True,
            column_config={
                "created": st.column_config.DatetimeColumn("When", format="D MMM YYYY, HH:mm"),
                "mode": "Mode",
                "exercise": "Exercise",
                "transpose": "Transpose",
                "quality": "Stability",
                "note_acc": st.column_config.NumberColumn("Notes in tune %", format="%.0f"),
                "time_acc": st.column_config.NumberColumn("Time in tune %", format="%.0f"),
                "mean_cents": st.column_config.NumberColumn("Avg error (cents)", format="%.0f"),
                "duration": st.column_config.NumberColumn("Length (s)", format="%.1f"),
            },
        )
        with st.expander("Clear history"):
            sure = st.checkbox("Yes, delete every saved session", key="confirm_clear")
            if st.button("Delete all", disabled=not sure, key="clear"):
                history.clear(conn)
                st.session_state.pop("saved", None)
                st.rerun()
