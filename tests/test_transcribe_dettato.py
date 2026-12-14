"""Tests for the Dettato stage's pure functions and for how run.py wires it."""
import json
from pathlib import Path
from types import SimpleNamespace

from run import DETTATO_STEMS, final_variant, stages

from beats import to_json
from transcribe_dettato import copy_other_stems, drum_hits, other_notes, stem_notes, with_ends, with_lost_notes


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


def test_other_keeps_each_instrument():
    """Unlike the named stems, other holds many instruments; every note keeps its own, and drum hits go."""
    notes = other_notes([make_track(73, 2.0), make_track(48, 1.0), make_track(0, 0.5, is_drum=True)], {73: "flute", 48: "string_ensemble"})
    assert [(n["start"], n["instrument"], n["program"]) for n in notes] == [(1.0, "string_ensemble", 48), (2.0, "flute", 73)]


def test_vocals_are_always_voice():
    assert stem_notes([make_track(73, 1.0)], "lead_vocals")[0]["instrument"] == "voice"


def test_copy_leaves_out_dettato_stems(tmp_path):
    """Old MuScriptor guitar notes in the cache must not leak into the joined folder."""
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    dst.mkdir()
    for s in ("bass", "guitar"):
        (src / f"{s}.json").write_text(json.dumps({"notes": [s]}))
    assert copy_other_stems(src, dst, ["guitar", "piano"]) == ["bass"]
    assert [p.name for p in dst.iterdir()] == ["bass.json"]


def test_toms_come_from_the_other_model():
    """Dettato's kick stays, its tom goes; MuScriptor's tom comes in, earlier by as much as its kicks are late."""
    track = SimpleNamespace(program=0, is_drum=True, notes=[(2.0, 2.1, 36, 90), (1.0, 1.1, 45, 90)])
    others = [{"pitch": p, "start": s, "end": s + 0.1, "instrument": "drums"} for p, s in ((36, 2.02), (47, 0.5))]
    notes = drum_hits([track, make_track(30, 3.0)], others)
    assert [(n["pitch"], round(n["start"], 3)) for n in notes] == [(47, 0.48), (36, 2.0)]


def test_bass_takes_the_other_models_ends():
    """A shared note ends where the other model says; one it lacks, or ends before our start, keeps its own end."""
    bass = [{"pitch": 40, "start": s, "end": s + 5} for s in (1.0, 8.0, 20.0)]
    other = [{"pitch": 40, "start": 1.02, "end": 1.5}, {"pitch": 41, "start": 8.0, "end": 8.5}, {"pitch": 40, "start": 19.96, "end": 19.98}]
    assert [n["end"] for n in with_ends(bass, other)] == [1.5, 13.0, 25.0]


def test_found_notes_join_the_stem():
    """They get the stem's most common instrument, or the default one when the stem is empty."""
    own = [{"pitch": 60, "start": 2.0, "end": 3.0, "instrument": "acoustic_guitar"}]
    found = [{"pitch": 62, "start": 1.0, "end": 1.5}]
    assert [(n["pitch"], n["instrument"]) for n in with_lost_notes(own, found, "guitar")] == [(62, "acoustic_guitar"), (60, "acoustic_guitar")]
    assert [n.get("from_mix", False) for n in with_lost_notes(own, found, "guitar")] == [True, False]
    assert with_lost_notes([], found, "piano")[0]["instrument"] == "acoustic_piano"


def test_beats_json_keeps_the_bars():
    out = to_json({"audio": "x", "beats": [1, 2], "downbeats": [1], "bars": [{"start": 1, "beats": 5, "unit": 4, "meter": "5/4"}]})
    assert out == {"beats": [1.0, 2.0], "downbeats": [1.0], "bars": [{"start": 1.0, "beats": 5, "unit": 4}]}


def test_stages_split_the_stems_between_models():
    """MuScriptor skips what Dettato transcribes, and the last stage writes the final variant."""
    rows = {stage: (args, marker) for stage, _, _, args, marker in stages(Path("a.mp3"), Path("w"), "bs_roformer_sw")}
    assert f"--skip={DETTATO_STEMS}" in rows["transcribe"][0] and rows["transcribe_dettato"][0][-1] == f"{DETTATO_STEMS},drums"
    assert rows["merge"][1] == f"02_midi/{final_variant('bs_roformer_sw')}/quantised/tracks.json"
