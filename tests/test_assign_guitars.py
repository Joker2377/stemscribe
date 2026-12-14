"""Test for how assign_guitars picks a guitar."""
from assign_guitars import assign


def test_each_note_goes_to_one_guitar() -> None:
    """The louder side gets the note, however close it is; no note is on both or lost."""
    assert assign(["a", "b", "c"], [-0.9, 0.01, 0.0]) == (["a", "c"], ["b"])
