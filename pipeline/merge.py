"""Stage 3b: turn 02_midi/<variant>/<stem>.json note lists into <stem>.mid and a multitrack song.mid, plus
song_quantised.mid with tighter timing (groove.py) and quantised/tracks.json, the same notes for the web UI.

Runs in envs/tools.  Usage: merge.py <work_dir> <stem_variant>
Tempo map: one set_tempo per tracked beat and one time signature per meter change (beats.py), so songs that change
tempo or meter stay aligned.
Note times are mapped seconds -> ticks by piecewise-linear interpolation over the beats,
which is exactly what a player integrates back when it reads those tempo events.
"""
import json
import sys
from collections import Counter
from itertools import cycle
from pathlib import Path

import mido
import numpy as np

from groove import tighten

TPQ = 960
VELOCITY = 100
DRUM_CHANNEL = 9
DEFAULT_BPM = 120.0
SAME_HIT_S = 0.03  # onsets of one pitch closer than this are one hit transcribed twice

# MuScriptor instrument name -> GM program (0-based).
GM_PROGRAM = {
    "acoustic_piano": 0, "electric_piano": 4, "chromatic_percussion": 11, "organ": 16,
    "acoustic_guitar": 25, "clean_electric_guitar": 27, "distorted_electric_guitar": 30,
    "acoustic_bass": 32, "electric_bass": 33, "violin": 40, "viola": 41, "cello": 42,
    "contrabass": 43, "orchestral_harp": 46, "timpani": 47, "string_ensemble": 48,
    "synth_strings": 50, "voice": 53, "orchestra_hit": 55, "trumpet": 56, "trombone": 57,
    "tuba": 58, "french_horn": 60, "brass_section": 61, "soprano_and_alto_sax": 65,
    "tenor_sax": 66, "baritone_sax": 67, "oboe": 68, "english_horn": 69, "bassoon": 70,
    "clarinet": 71, "flutes": 73, "synth_lead": 80, "synth_pad": 88,
}


def meter_changes(beats: list[float], bars: list[dict]) -> list[tuple[int, int, int]]:
    """(index of the beat it starts on, beats per bar, beat unit) wherever the time signature changes; 4/4 without bars."""
    out: list[tuple[int, int, int]] = []
    for bar in bars:
        if not out or out[-1][1:] != (bar["beats"], bar["unit"]):
            out.append((int(np.argmin(np.abs(np.array(beats) - bar["start"]))), bar["beats"], bar["unit"]))
    return out or [(0, 4, 4)]


def build_knots(beats: list[float], meters: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return matching (seconds, ticks) knots, t=0 -> tick 0 and then one per beat, plus the tick of every meter change.

    The pickup before the first beat is chosen near the real gap at that beat's tempo, then
    nudged so the first bar starts exactly on a bar line. A beat lasts 4/unit quarter notes.
    """
    if len(beats) < 2 or beats[-1] <= 1e-3:
        return np.array([0.0, 60 / DEFAULT_BPM]), np.array([0, TPQ]), [0]
    seconds, units = np.array(beats), np.zeros(len(beats), int)
    units[:] = meters[0][2]
    for i, _, unit in meters:
        units[i:] = unit
    steps = 4 * TPQ // units
    ticks = np.concatenate([[0], np.cumsum(steps[:-1])])
    first = int(np.argmax(seconds > 1e-3))  # a beat at 0 s cannot follow the knot at 0 s
    gap = seconds[min(first + 1, len(beats) - 1)] - seconds[first]
    lead = int(steps[first]) * (max(1, round(seconds[first] / gap)) if gap > 0 else 1)
    start, per_bar, unit = meters[0]
    lead += int(-(lead + ticks[start] - ticks[first]) % (per_bar * 4 * TPQ // unit))
    ticks += lead - ticks[first]
    changes = [0] + [int(ticks[i]) for i, _, _ in meters[1:]]
    return np.concatenate([[0.0], seconds[first:]]), np.concatenate([[0], ticks[first:]]), changes


def sec_to_tick(t: float, times: np.ndarray, ticks: np.ndarray) -> int:
    """Map seconds to ticks; past the last knot, continue at the last segment's tempo."""
    if t <= times[-1]:
        return int(round(np.interp(t, times, ticks)))
    slope = (ticks[-1] - ticks[-2]) / (times[-1] - times[-2])
    return int(round(ticks[-1] + (t - times[-1]) * slope))


def tempo_track(times: np.ndarray, ticks: np.ndarray, meters: list[tuple[int, int, int]], changes: list[int]) -> mido.MidiTrack:
    """Track 0: every time signature at its tick plus one set_tempo at every knot."""
    events = [(tick, mido.MetaMessage("time_signature", numerator=count, denominator=unit))
              for tick, (_, count, unit) in zip(changes, meters, strict=False)]
    for i in range(len(times) - 1):
        beats = (ticks[i + 1] - ticks[i]) / TPQ
        us = int(round((times[i + 1] - times[i]) / beats * 1e6))
        events.append((int(ticks[i]), mido.MetaMessage("set_tempo", tempo=us)))
    return to_track(sorted(events, key=lambda e: e[0]), "tempo")


def to_track(events: list[tuple[int, mido.Message]], name: str) -> mido.MidiTrack:
    """Convert (absolute_tick, message) pairs into a delta-timed MidiTrack."""
    track = mido.MidiTrack([mido.MetaMessage("track_name", name=name)])
    last = 0
    for tick, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    return track


def note_track(name: str, notes: list[dict], channel: int, program: int,
               times: np.ndarray, ticks: np.ndarray) -> mido.MidiTrack:
    """Build one instrument track; note-offs sort before note-ons on the same tick."""
    events = [(0, 0, mido.Message("program_change", channel=channel, program=program))]
    for n in notes:
        on = sec_to_tick(n["start"], times, ticks)
        off = max(on + 1, sec_to_tick(n["end"], times, ticks))
        events.append((on, 1, mido.Message("note_on", channel=channel, note=n["pitch"], velocity=VELOCITY)))
        events.append((off, 0, mido.Message("note_off", channel=channel, note=n["pitch"], velocity=0)))
    events.sort(key=lambda e: (e[0], e[1]))
    return to_track([(t, m) for t, _, m in events], name)


def drop_zero_length(notes: list[dict]) -> list[dict]:
    """Remove 0-length notes: MuScriptor sometimes repeats one pitch token many times on the same
    tick (demo piano: 2387 of 4284 notes), each repeat closing the previous note instantly."""
    return [n for n in notes if n["end"] - n["start"] > 1e-3]


def end_before_repeat(notes: list[dict]) -> list[dict]:
    """End a note where its pitch starts again, and join onsets within SAME_HIT_S. MIDI has one note-off per pitch, so the
    earlier note's would cut the later note short (Dettato holds ring over: demo guitar, 362 notes cut to ~60 ms)."""
    out, last = [], {}
    for n in sorted(notes, key=lambda n: (n["start"], n["pitch"])):
        prev = last.get(n["pitch"])
        if prev and n["start"] - prev["start"] < SAME_HIT_S:
            prev["end"] = max(prev["end"], n["end"])
            continue
        if prev:
            prev["end"] = min(prev["end"], n["start"])
        last[n["pitch"]] = n = dict(n)
        out.append(n)
    return out


def main_instrument(notes: list[dict]) -> str:
    """Most frequent instrument label among a stem's notes."""
    return Counter(n["instrument"] for n in notes).most_common(1)[0][0]


def group_tracks(stem_notes: dict[str, list[dict]]) -> list[tuple[str, list[dict], int, int]]:
    """One (name, notes, channel, program) per stem; the program is the one the notes carry, else their main instrument's."""
    # ponytail: the 16th melodic track shares a channel, and so a sound, with the first; write a second MIDI port if songs get there
    melodic = cycle(c for c in range(16) if c != DRUM_CHANNEL)
    out = []
    for stem, notes in stem_notes.items():
        if not notes:
            continue
        inst = main_instrument(notes)
        if inst == "drums":
            out.append((stem, notes, DRUM_CHANNEL, 0))
        else:
            out.append((stem, notes, next(melodic), notes[0].get("program", GM_PROGRAM.get(inst, 0))))
    return out


def write_midi(path: Path, stem_notes: dict[str, list[dict]],
               beats: list[float], meters: list[tuple[int, int, int]]) -> None:
    """Write a type-1 MIDI with the beat-derived tempo map, its time signatures and one track per instrument."""
    times, ticks, changes = build_knots(beats, meters)
    mid = mido.MidiFile(type=1, ticks_per_beat=TPQ)
    mid.tracks.append(tempo_track(times, ticks, meters, changes))
    for name, notes, channel, program in group_tracks(stem_notes):
        mid.tracks.append(note_track(name, notes, channel, program, times, ticks))
    mid.save(path)


def save_quantised(midi_dir: Path, tracks: dict[str, list[dict]]) -> None:
    """Write quantised/tracks.json ({track: notes}); in a subfolder because every json next to song.mid counts as a track."""
    out = midi_dir / "quantised"
    out.mkdir(exist_ok=True)
    (out / "tracks.json").write_text(json.dumps(tracks))


def main(work: Path, variant: str) -> None:
    """Write <stem>.mid for each transcribed stem of 02_midi/<variant>/, song.mid and the quantised version."""
    grid = json.loads((work / "00_prep" / "beats.json").read_text())
    beats, meters = grid["beats"], meter_changes(grid["beats"], grid["bars"])
    midi_dir = work / "02_midi" / variant
    stem_notes = {p.stem: end_before_repeat(drop_zero_length(json.loads(p.read_text())["notes"]))
                  for p in sorted(midi_dir.glob("*.json"))}
    for stem, notes in stem_notes.items():
        write_midi(midi_dir / f"{stem}.mid", {stem: notes}, beats, meters)
    write_midi(midi_dir / "song.mid", stem_notes, beats, meters)
    tight, pulse = tighten(stem_notes, beats)
    tight = {stem: end_before_repeat(notes) for stem, notes in tight.items()}
    write_midi(midi_dir / "song_quantised.mid", tight, pulse, meters)
    save_quantised(midi_dir, tight)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
