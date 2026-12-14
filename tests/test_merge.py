"""Alignment check for merge.py: tempo change 90 -> 140 BPM must not drift."""
import json
import tempfile
from pathlib import Path

import mido
import numpy as np

from merge import DRUM_CHANNEL, TPQ, build_knots, end_before_repeat, group_tracks, main, meter_changes, write_midi


def synth_beats() -> tuple[list[float], list[float]]:
    """32 beats at 90 BPM then 64 at 140 BPM, starting at 0.37 s, with a 4/4 downbeat grid."""
    gaps = [60 / 90] * 32 + [60 / 140] * 64
    beats = list(0.37 + np.concatenate([[0], np.cumsum(gaps)]))
    return beats, beats[::4]


def note_on_seconds(path: Path) -> tuple[list[float], list[int]]:
    """Read note_on times back in seconds (mido integrates tempo events) and in ticks."""
    secs, now = [], 0.0
    for msg in mido.MidiFile(path):
        now += msg.time
        if msg.type == "note_on":
            secs.append(now)
    ticks, tick = [], 0
    for msg in mido.MidiFile(path).tracks[1]:
        tick += msg.time
        if msg.type == "note_on":
            ticks.append(tick)
    return secs, ticks


def test_tempo_change_alignment() -> None:
    """Notes on every beat plus off-beat notes come back within 1 ms, downbeats on bar lines."""
    beats, downbeats = synth_beats()
    starts = sorted(beats + [b + 0.123 for b in beats] + [beats[-1] + 3.0])  # off-beat + past last beat
    notes = [{"pitch": 60, "start": t, "end": t + 0.05, "instrument": "acoustic_piano"} for t in starts]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.mid"
        write_midi(path, {"piano": notes}, beats, [(0, 4, 4)])
        secs, ticks = note_on_seconds(path)
    err = np.abs(np.array(secs) - np.array(starts)).max()
    assert err < 0.001, f"max drift {err * 1000:.2f} ms"
    downbeat_ticks = [ticks[starts.index(d)] for d in downbeats]
    assert all(t % (4 * TPQ) == 0 for t in downbeat_ticks), "downbeats off the bar grid"
    print(f"ok: max drift {err * 1000:.3f} ms over {len(starts)} notes")


def test_changing_meters_start_on_bar_lines() -> None:
    """A pickup beat, two 5/4 bars, a 6/8 bar and a 4/4 bar: each signature sits where its bar starts, in quarter notes."""
    beats = list(0.5 * np.arange(12)) + list(6.0 + 0.25 * np.arange(6)) + list(7.0 + 0.5 * np.arange(1, 6))
    starts = [(1, 5, 4), (6, 5, 4), (11, 6, 8), (17, 4, 4)]
    meters = meter_changes(beats, [{"start": beats[i], "beats": n, "unit": u} for i, n, u in starts])
    assert meters == [(1, 5, 4), (11, 6, 8), (17, 4, 4)]
    times, ticks, changes = build_knots(beats, meters)
    assert times[0] == 0 and np.all(np.diff(times) > 0) and np.all(np.diff(ticks) > 0)
    first = ticks[list(times).index(0.5)]
    assert first % (5 * TPQ) == 0
    assert [c - first for c in changes[1:]] == [10 * TPQ, 13 * TPQ]


def test_songs_without_beats_get_a_default_tempo() -> None:
    """No beats and no bars: 4/4 at 120 BPM."""
    assert meter_changes([], []) == [(0, 4, 4)]
    times, ticks, changes = build_knots([], [(0, 4, 4)])
    assert times.tolist() == [0.0, 0.5] and ticks.tolist() == [0, TPQ] and changes == [0]


def test_main_writes_both_versions_without_adding_tracks() -> None:
    """Every track is in quantised/tracks.json, and the folder's own json files are still only the tracks."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        midi = work / "02_midi" / "v"
        (work / "00_prep").mkdir()
        midi.mkdir(parents=True)
        beats = [0.5 * i for i in range(1, 30)]
        (work / "00_prep" / "beats.json").write_text(json.dumps({"beats": beats, "bars": [{"start": 0.5, "beats": 4, "unit": 4}]}))
        for stem, late in (("bass", 0.02), ("lead_vocals", 0.05)):
            notes = [{"pitch": 40, "start": b + late, "end": b + 0.2, "instrument": "voice"} for b in beats[:8]]
            (midi / f"{stem}.json").write_text(json.dumps({"notes": notes}))
        main(work, "v")
        tracks = json.loads((midi / "quantised" / "tracks.json").read_text())
        assert sorted(tracks) == sorted(p.stem for p in midi.glob("*.json")) == ["bass", "lead_vocals"]
        assert abs(tracks["bass"][0]["start"] - 0.51) < 1e-6 and abs(tracks["lead_vocals"][0]["start"] - 0.55) < 1e-6
        assert (midi / "song.mid").exists() and (midi / "song_quantised.mid").exists()


def test_repeated_pitch_ends_the_earlier_note() -> None:
    """An overlap is cut at the repeat, a double onset becomes one note, other pitches and the input stay as they were."""
    notes = [{"pitch": 60, "start": 0.0, "end": 1.0}, {"pitch": 60, "start": 0.8, "end": 1.5}, {"pitch": 60, "start": 0.81, "end": 1.7},
             {"pitch": 64, "start": 0.5, "end": 2.0}]
    out = end_before_repeat(notes)
    assert [(n["pitch"], n["start"], n["end"]) for n in out] == [(60, 0.0, 0.8), (64, 0.5, 2.0), (60, 0.8, 1.7)], out
    assert notes[0]["end"] == 1.0


def test_many_tracks_keep_the_program_of_their_notes() -> None:
    """A note's own program beats its instrument's name, and more tracks than MIDI channels do not stop the song."""
    notes = [{"pitch": 60, "start": 0.0, "end": 1.0, "instrument": "flute", "program": 73}]
    tracks = group_tracks({f"other_{i}": notes for i in range(17)})
    assert len(tracks) == 17 and {program for *_, program in tracks} == {73}
    assert DRUM_CHANNEL not in {channel for _, _, channel, _ in tracks}
