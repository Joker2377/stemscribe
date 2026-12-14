"""Tests for how assign_guitars picks a guitar and splits the other stem."""
import json

from assign_guitars import assign, split_other


def test_each_note_goes_to_one_guitar() -> None:
    """The louder side gets the note, however close it is; no note is on both or lost."""
    assert assign(["a", "b", "c"], [-0.9, 0.01, 0.0]) == (["a", "c"], ["b"])


def test_other_gets_one_track_per_instrument(tmp_path) -> None:
    """Each instrument has its own file, and tracks of an earlier run do not stay."""
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    dst.mkdir()
    (dst / "other.json").write_text("{}")
    notes = [{"instrument": name, "start": t} for t, name in enumerate(("flute", "violin", "flute"))]
    (src / "other.json").write_text(json.dumps({"notes": notes}))
    split_other(src, dst)
    assert sorted(p.name for p in dst.iterdir()) == ["other_flute.json", "other_violin.json"]
    assert [n["start"] for n in json.loads((dst / "other_flute.json").read_text())["notes"]] == [0, 2]
