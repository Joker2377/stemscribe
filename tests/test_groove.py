"""Tests for groove.py: triplets, alignment and partial quantisation."""
import numpy as np

from groove import chords, quantise, subdivisions, tighten


def note(start: float, pitch: int = 60) -> dict:
    """A 0.2 s note."""
    return {"pitch": pitch, "start": start, "end": start + 0.2}


def test_triplets_are_found() -> None:
    """Straight beats get four lines, triplet beats three."""
    beats = np.arange(21) * 0.5
    onsets = np.concatenate([np.arange(0, 5, 0.125), np.arange(30) / 6 + 5])
    parts = subdivisions(onsets, beats)
    assert set(parts[:7]) == {4} and set(parts[13:]) == {3}, parts


def test_quantise_moves_chords_together_and_leaves_runs() -> None:
    """A chord moves half-way as one, lengths kept; a note between two lines stays."""
    lines = np.arange(0, 4, 0.1)
    out = quantise([note(1.02, 60), note(1.03, 64), note(2.05)], lines, 0.5)
    assert np.allclose([n["start"] for n in out], [1.0075, 1.0175, 2.05]), out
    assert all(abs(n["end"] - n["start"] - 0.2) < 1e-9 for n in out)
    assert [len(c) for c in chords([note(1.0), note(1.02), note(1.04)])] == [2, 1]


def test_tighten_follows_the_drums_not_the_tracker() -> None:
    """With the beats 15 ms off, drums stay, an early guitar lands on them, vocals are untouched."""
    beats = list(np.arange(40) * 0.5)
    hits = np.arange(4, 70) * 0.25 + 0.015
    tracks = {"drums": [note(t) for t in hits], "guitar_1": [note(t - 0.02) for t in hits], "lead_vocals": [note(1.23)]}
    out, pulse = tighten(tracks, beats)
    assert np.allclose([n["start"] for n in out["drums"]], hits, atol=1e-6)
    assert np.allclose([n["start"] for n in out["guitar_1"]], hits, atol=1e-6)
    assert out["lead_vocals"] == tracks["lead_vocals"]
    assert np.allclose(pulse, np.array(beats) + 0.015, atol=1e-6)
