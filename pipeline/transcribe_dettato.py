"""Stage 3a': transcribe the stems Dettato hears better than MuScriptor (guitar, piano, drums) and join them with the rest.

Runs in envs/dettato.  Usage: transcribe_dettato.py <work_dir> <stem_variant> <midi_variant> <out_variant> <stem,stem>
Every other stem's note list is copied from 02_midi/<midi_variant>/ (transcribe.py), so 02_midi/<out_variant>/ is complete.
The separated stem decides what the notes are: every pitched note is kept even when Dettato names another instrument,
and drum hits are dropped; from the drum stem only drum hits are kept. Dettato rarely hears toms (Slakh F1 .22 against
MuScriptor's .48), so the toms stay MuScriptor's. Dettato's velocity for pitched notes is only its confidence, so it is not passed on.
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

SILENCE_DBFS = -50.0  # as in transcribe.py, which needs the muscriptor venv to import
TOMS = (41, 43, 45, 47, 48, 50)  # General MIDI drum keys
# Instrument names merge.py knows, by General MIDI program (0-based); the first one is the stem's fallback.
PROGRAM_NAMES = {
    "guitar": {"clean_electric_guitar": range(26, 29), "acoustic_guitar": range(24, 26), "distorted_electric_guitar": range(29, 32)},
    "piano": {"acoustic_piano": range(0, 4), "electric_piano": range(4, 6)},
}


def is_silent(wav: Path) -> bool:
    """True if the stem's RMS is below SILENCE_DBFS (avoids hallucinated notes on empty stems)."""
    audio, _ = sf.read(wav, dtype="float32")
    return 20 * np.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-12)) < SILENCE_DBFS


def instrument_name(stem: str, program: int) -> str | None:
    """merge.py's name for a GM program if it belongs to this stem, else None."""
    return next((name for name, programs in PROGRAM_NAMES[stem].items() if program in programs), None)


def stem_notes(tracks: list, stem: str) -> list[dict]:
    """All pitched notes of Dettato's tracks as our note dicts, sorted; notes it gave to a foreign instrument get the
    stem's most common own one."""
    named = [(instrument_name(stem, int(t.program)), row) for t in tracks if not t.is_drum for row in t.notes]
    own = Counter(name for name, _ in named if name)
    fallback = own.most_common(1)[0][0] if own else next(iter(PROGRAM_NAMES[stem]))
    notes = [{"pitch": int(pitch), "start": float(on), "end": float(off), "instrument": name or fallback}
             for name, (on, off, pitch, _) in named]
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def drum_hits(tracks: list, others: list[dict], other_model: str) -> list[dict]:
    """Dettato's drum hits with its toms replaced by those in `others`; these are marked with their own model, whose onset
    lag refine_notes.py removes."""
    hits = [{"pitch": int(pitch), "start": float(on), "end": float(off), "instrument": "drums"}
            for t in tracks if t.is_drum for on, off, pitch, _ in t.notes if int(pitch) not in TOMS]
    toms = [{**n, "model": other_model} for n in others if n["pitch"] in TOMS]
    return sorted(hits + toms, key=lambda n: (n["start"], n["pitch"]))


def read_notes(path: Path) -> tuple[list[dict], str]:
    """(notes, model) of a note file; nothing when the other transcriber skipped the stem."""
    data = json.loads(path.read_text()) if path.exists() else {"notes": []}
    return data["notes"], data.get("model", "")


def copy_other_stems(src: Path, dst: Path, stems: list[str]) -> list[str]:
    """Copy every note list except `stems` from src to dst; returns the copied stem names."""
    others = [p for p in sorted(src.glob("*.json")) if p.stem not in stems]
    for p in others:
        shutil.copyfile(p, dst / p.name)
    return [p.stem for p in others]


def main(work: Path, variant: str, midi_variant: str, out_variant: str, stems: list[str]) -> None:
    """Write 02_midi/<out_variant>/ and its .done.json."""
    from dettato.pipeline import Dettato  # lazy: the functions above are tested in a venv without dettato

    midi = work / "02_midi"
    out = midi / out_variant
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": "dettato", "copied": copy_other_stems(midi / midi_variant, out, stems), "notes": {}}
    model = Dettato.from_pretrained()
    for stem in stems:
        wav = work / "01_stems" / variant / f"{stem}.wav"
        if not wav.exists() or is_silent(wav):
            print(f"skip {stem}", flush=True)
            continue
        tracks = model.transcribe(str(wav)).tracks
        notes = drum_hits(tracks, *read_notes(midi / midi_variant / "drums.json")) if stem == "drums" else stem_notes(tracks, stem)
        (out / f"{stem}.json").write_text(json.dumps({"model": "dettato", "notes": notes}))
        summary["notes"][stem] = len(notes)
        print(f"{stem}: {len(notes)} notes", flush=True)
    (midi / f"{out_variant}.done.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(","))
