"""Tighten the timing of transcribed tracks: notes move part of the way to a beat grid.  Pure functions, used by merge.py.

This is a listening aid, not a correction: on Slakh the moved notes are no closer to the true onsets.
- grid: each tracked beat (beats.py) is split in 4, or in 3 where the notes clearly play triplets
- reference: the grid is centred on the song's own drums, because the beat tracker's bias differs per song
- align: a whole track is shifted so that it sits on that grid on average, which keeps the player's own rhythm
- quantise: each chord then moves STRENGTH of the remaining way; notes near the middle of two lines stay (fast runs)
"""
import numpy as np

STRENGTH = 0.5
CHORD_S = 0.03       # onsets this close move together
UNSURE = 0.7         # notes further than this share of the half spacing from a line are left alone
MAX_ALIGN_S = 0.03   # a bigger track offset is syncopation or a wrong grid, not a feel
MIN_NOTES = 30       # fewer notes give no reliable offset
MAX_MOVE_S = 0.06    # a note further than this from its line is not on the grid
TRIPLET_GAIN = 0.5   # a beat is a triplet when its notes are this much closer to thirds than to quarters


def subdivisions(onsets: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """3 or 4 lines per beat, judged from the onsets within two beats of it."""
    pos = np.interp(onsets, beats, np.arange(len(beats)))
    off4, off3 = (np.abs(pos * k - np.round(pos * k)) / k for k in (4, 3))
    out = np.full(len(beats) - 1, 4)
    for b in range(len(out)):
        near = (pos >= b - 2) & (pos < b + 3)
        if near.sum() >= 6 and off3[near].mean() < TRIPLET_GAIN * off4[near].mean():
            out[b] = 3
    return out


def grid_lines(beats: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Seconds of every grid line, parts[i] lines in beat i."""
    inner = [b0 + (b1 - b0) * np.arange(k) / k for b0, b1, k in zip(beats[:-1], beats[1:], parts, strict=True)]
    return np.concatenate([*inner, beats[-1:]])


def distances(times: np.ndarray, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(signed seconds from the nearest line to each time, half the spacing of the lines around it)."""
    i = np.clip(np.searchsorted(lines, times), 1, len(lines) - 1)
    before, after = times - lines[i - 1], times - lines[i]
    return np.where(before < -after, before, after), (lines[i] - lines[i - 1]) / 2


def track_offset(notes: list[dict], lines: np.ndarray) -> float:
    """Median signed distance of a track's onsets to the grid (+ = late); 0 when there are too few notes to tell."""
    if len(notes) < MIN_NOTES:
        return 0.0
    return float(np.median(distances(np.array([n["start"] for n in notes]), lines)[0]))


def moved(note: dict, by: float) -> dict:
    """The note shifted by `by` seconds with its length kept."""
    start = max(0.0, note["start"] + by)
    return {**note, "start": start, "end": start + note["end"] - note["start"]}


def chords(notes: list[dict]) -> list[list[dict]]:
    """Notes grouped by onsets within CHORD_S of the group's first."""
    out: list[list[dict]] = []
    for n in sorted(notes, key=lambda n: (n["start"], n["pitch"])):
        if out and n["start"] - out[-1][0]["start"] < CHORD_S:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def quantise(notes: list[dict], lines: np.ndarray, strength: float = STRENGTH) -> list[dict]:
    """Each chord moved `strength` of the way to its nearest line, unless it is outside the grid or between two lines."""
    out = []
    for group in chords(notes):
        t = float(np.median([n["start"] for n in group]))
        (d,), (half,) = distances(np.array([t]), lines)
        sure = lines[0] <= t <= lines[-1] and abs(d) <= min(UNSURE * half, MAX_MOVE_S)
        out += [moved(n, -strength * d if sure else 0.0) for n in group]
    return out


def tighten(tracks: dict[str, list[dict]], beats: list[float], align: bool = True, strength: float = STRENGTH,
            ) -> tuple[dict[str, list[dict]], list[float]]:
    """(all tracks aligned to the drums and quantised, the beats they now follow); vocals keep their own timing."""
    band = {s: n for s, n in tracks.items() if "vocals" not in s and n}
    if len(beats) < 4 or not band:
        return tracks, beats
    pulse = np.array(beats, float)
    every = [n for notes in band.values() for n in notes]
    lines = grid_lines(pulse, subdivisions(np.array([n["start"] for n in every]), pulse))
    drums = band.get("drums", [])
    centre = track_offset(drums if len(drums) >= MIN_NOTES else every, lines)
    lines = lines + centre
    out = dict(tracks)
    for s, notes in band.items():
        off = track_offset(notes, lines) if align else 0.0
        shift = -off if abs(off) <= MAX_ALIGN_S else 0.0
        out[s] = quantise([moved(n, shift) for n in notes], lines, strength)
    return out, (pulse + centre).tolist()
