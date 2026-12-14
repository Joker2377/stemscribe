"""Tests for the notes taken from the full mix."""
from types import SimpleNamespace

import numpy as np

from mix_support import NoteRecorder, lost_notes, nearest


def notes(*starts, pitch=60):
    """One 0.5 s note per start."""
    return [{"pitch": pitch, "start": float(s), "end": s + 0.5} for s in starts]


def test_nearest_needs_pitch_and_time():
    starts = {60: np.array([1.0, 2.0])}
    assert nearest({"pitch": 60, "start": 1.96}, starts) == 1
    assert nearest({"pitch": 60, "start": 1.5}, starts) is None and nearest({"pitch": 61, "start": 1.0}, starts) is None


def test_a_good_stem_is_trusted_and_a_failed_one_is_filled():
    """The same 10 unconfirmed notes are refused when the stem has the other 90, and taken when it has almost nothing."""
    mix, prior = notes(*range(100)), np.array([0.8] * 90 + [0.55] * 10)
    found, share = lost_notes(notes(*range(90)), mix, prior)
    assert found == [] and share > 0.85
    found, share = lost_notes(notes(0, 1), mix, prior)
    assert len(found) == 98 and share < 0.1


def test_unlikely_notes_are_never_added():
    assert lost_notes([], notes(1, 2, 3), np.array([0.1, 0.2, 0.3]))[0] == []
    assert lost_notes(notes(1), [], np.zeros(0)) == ([], 1.0)


def test_recorder_reads_the_grouper():
    """Only tracks of the family are candidates; the prior is confidence times the family's share."""
    on, off, pitch, conf = np.array([1.0, 0.5, 2.0]), np.array([1.5, 0.4, 3.0]), np.array([60, 62, 40]), np.array([0.5, 1.0, 1.0])
    groups = [(0, [0, 1]), (1, [2])]  # programs: 0 -> 27 (guitar), 1 -> 33 (bass), 2 -> 24 (guitar)
    grouper = SimpleNamespace(predict=lambda song: {"probs": np.array([[.6, .2, .2], [.5, .5, 0], [0, 1, 0]])}, _tracks=lambda *a: "tracks")
    rec = NoteRecorder(grouper)
    grouper.predict("song")
    assert grouper._tracks(on, off, pitch, conf, groups) == "tracks"
    got, prior = rec.candidates(np.array([27, 33, 24]), 3)
    assert [n["pitch"] for n in got] == [62, 60] and got[0]["end"] == 0.52
    assert np.allclose(prior, [0.5, 0.4])
