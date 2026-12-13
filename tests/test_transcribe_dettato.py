"""Tests for the Dettato stage's pure functions and for how run.py wires it."""
import json
from pathlib import Path
from types import SimpleNamespace

from run import DETTATO_STEMS, final_variant, stages

from beats import to_json
from refine_notes import DROP_DB, LAG_S, by_model, settings
from transcribe_dettato import copy_other_stems, drum_hits, stem_notes


def make_track(program, *starts, is_drum=False):
    """A stand-in for Dettato's Track with one 1 s note per start."""
    return SimpleNamespace(program=program, is_drum=is_drum, notes=[(s, s + 1, 60, 90) for s in starts])


def test_stem_decides_the_instrument():
    """Pitched notes are kept and sorted; a foreign label becomes the stem's main one; drum hits go."""
    notes = stem_notes([make_track(30, 3.0, 2.0), make_track(40, 1.0), make_track(0, 0.5, is_drum=True)], "guitar")
    assert [n["start"] for n in notes] == [1.0, 2.0, 3.0]
    assert {n["instrument"] for n in notes} == {"distorted_electric_guitar"}


def test_fallback_without_own_label():
    assert stem_notes([make_track(40, 1.0)], "piano")[0]["instrument"] == "acoustic_piano"
    assert stem_notes([], "guitar") == []


def test_copy_leaves_out_dettato_stems(tmp_path):
    """Old MuScriptor guitar notes in the cache must not leak into the joined folder."""
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    dst.mkdir()
    for s in ("bass", "guitar"):
        (src / f"{s}.json").write_text(json.dumps({"notes": [s]}))
    assert copy_other_stems(src, dst, ["guitar", "piano"]) == ["bass"]
    assert [p.name for p in dst.iterdir()] == ["bass.json"]


def test_refine_settings_follow_the_model():
    """Dettato notes get their own lag and no tail trim; MuScriptor's stay as tuned."""
    assert settings("guitar", "muscriptor-medium-window") == (LAG_S["guitar"], DROP_DB["guitar"])
    lag, drop = settings("guitar", "dettato")
    assert 0 < lag < LAG_S["guitar"] and drop is None


def test_toms_come_from_the_other_model():
    """Dettato's kick stays, its tom goes, MuScriptor's tom comes in and keeps its own model for the lag."""
    track = SimpleNamespace(program=0, is_drum=True, notes=[(2.0, 2.1, 36, 90), (1.0, 1.1, 45, 90)])
    others = [{"pitch": p, "start": 0.5, "end": 0.6, "instrument": "drums"} for p in (36, 47)]
    notes = drum_hits([track, make_track(30, 3.0)], others, "muscriptor")
    assert [(n["pitch"], n["start"]) for n in notes] == [(47, 0.5), (36, 2.0)]
    groups = by_model({"model": "dettato", "notes": notes})
    assert {m: [n["pitch"] for n in ns] for m, ns in groups.items()} == {"dettato": [36], "muscriptor": [47]}
    assert settings("drums", "dettato")[0] == 0.0 and settings("drums", "muscriptor")[0] == LAG_S["drums"]


def test_beats_json_keeps_the_bars():
    out = to_json({"audio": "x", "beats": [1, 2], "downbeats": [1], "bars": [{"start": 1, "beats": 5, "unit": 4, "meter": "5/4"}]})
    assert out == {"beats": [1.0, 2.0], "downbeats": [1.0], "bars": [{"start": 1.0, "beats": 5, "unit": 4}]}


def test_stages_split_the_stems_between_models():
    """MuScriptor skips what Dettato transcribes, and the last stage writes the final variant."""
    rows = {stage: (args, marker) for stage, _, _, args, marker in stages(Path("a.mp3"), Path("w"), "bs_roformer_sw")}
    assert f"--skip={DETTATO_STEMS}" in rows["transcribe"][0] and rows["transcribe_dettato"][0][-1] == f"{DETTATO_STEMS},drums"
    assert rows["merge"][1] == f"02_midi/{final_variant('bs_roformer_sw')}/quantised/tracks.json"
