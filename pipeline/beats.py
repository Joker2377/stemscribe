"""Stage 1b: beats, bar lines and time signatures of the full mix with SheetSage2-Refined (weights CC BY-NC 4.0).

Runs in envs/sheetsage.  Usage: beats.py <work_dir>
Writes 00_prep/beats.json: beats and downbeats in seconds, and one {start, beats, unit} per bar, so songs that change
meter keep their bar lines. Slakh, 100 songs: downbeat F1 .823 (beat_this) -> .875.
"""
import json
import sys
from pathlib import Path

REVISION = "5e9c494941b8c0bb322d9f17f365a6f886d5e562"  # of the weights on Hugging Face


def to_json(result: dict) -> dict:
    """The parts of SheetSage2-Refined's result that later stages use, as plain JSON types."""
    return {
        "beats": [float(b) for b in result["beats"]],
        "downbeats": [float(d) for d in result["downbeats"]],
        "bars": [{"start": float(b["start"]), "beats": int(b["beats"]), "unit": int(b["unit"])} for b in result["bars"]],
    }


def main(work: Path) -> None:
    """Track 00_prep/master.wav and write beats.json."""
    from sheetsage2_refined.beats import HeadBeats  # lazy: to_json is tested in a venv without it

    prep = work / "00_prep"
    result = to_json(HeadBeats.load(revision=REVISION).track(str(prep / "master.wav")))
    (prep / "beats.json").write_text(json.dumps(result))
    print(f"{len(result['beats'])} beats, {len(result['bars'])} bars", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
