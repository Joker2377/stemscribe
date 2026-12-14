"""Test for refine_notes' audibility rule."""
import numpy as np

from refine_notes import audible, kept_notes


def test_only_notes_over_silence_go() -> None:
    """A note starting in near silence is inaudible; a quiet one, and one that rings into silence, stay."""
    level = np.concatenate([np.full(100, 0.0), np.full(100, -70.0), np.full(100, -50.0)])  # 10 frames per second
    notes = [{"start": 9.0, "end": 15.0}, {"start": 12.0, "end": 13.0}, {"start": 22.0, "end": 22.05}, {"start": 40.0, "end": 41.0}]
    assert [audible(n, level, 10.0) for n in notes] == [True, False, True, True]


def test_notes_from_the_mix_are_not_judged_by_the_stem() -> None:
    """The stem is silent where it lost an instrument, so it must not delete the notes brought back."""
    quiet, lost = {"start": 2.0, "end": 3.0}, {"start": 2.0, "end": 3.0, "from_mix": True}
    assert kept_notes([quiet, lost], np.array([0.0] * 10 + [-90.0] * 90), 10.0) == [lost]
