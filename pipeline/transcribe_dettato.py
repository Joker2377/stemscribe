"""Stage 3a': transcribe the stems Dettato hears better than MuScriptor (all but the bass) and join them with the rest.

Runs in envs/dettato.  Usage: transcribe_dettato.py <work_dir> <stem_variant> <midi_variant> <out_variant> <stem,stem>
Every other stem's note list is copied from 02_midi/<midi_variant>/ (transcribe.py), so 02_midi/<out_variant>/ is complete.
- guitar, piano: the separated stem decides what the notes are: every pitched note is kept even when Dettato names another
  instrument, and drum hits are dropped. Notes the stem lost are taken from the full mix (mix_support.py)
- lead and backing vocals: every pitched note is a sung one. On three real songs 5-8% of Dettato's lead notes disagree with a
  pitch tracker, 11-19% of MuScriptor's
- other: each note keeps the instrument Dettato names (Slakh onset F1 .20 -> .55); assign_guitars.py gives each one a track
- drums: Dettato's hits, but MuScriptor's toms, which Dettato rarely hears (Slakh F1 .22 against .48). MuScriptor's drums are
  late by 0-20 ms depending on the song, measured on the hits both models have
- bass: MuScriptor's notes, which are held too long, with the ends Dettato hears (Slakh onset+offset F1 .54 -> .87)
Dettato's velocity for pitched notes is only its confidence, so it is not passed on.
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from mix_support import NoteRecorder, by_pitch, lost_notes, nearest

SILENCE_DBFS = -50.0  # as in transcribe.py, which needs the muscriptor venv to import
TOMS = (41, 43, 45, 47, 48, 50)  # General MIDI drum keys
MIX_STEMS = {"guitar": 3, "piano": 0}  # supported by the full mix: General MIDI family (program // 8)
ENDS_STEM = "bass"  # MuScriptor's notes, Dettato's note ends
# Instrument names merge.py knows, by General MIDI program (0-based); the first one is the stem's fallback.
PROGRAM_NAMES = {
    "guitar": {"clean_electric_guitar": range(26, 29), "acoustic_guitar": range(24, 26), "distorted_electric_guitar": range(29, 32)},
    "piano": {"acoustic_piano": range(0, 4), "electric_piano": range(4, 6)},
    "bass": {"electric_bass": range(33, 40), "acoustic_bass": range(32, 33)},
    "lead_vocals": {"voice": range(52, 55)},
    "backing_vocals": {"voice": range(52, 55)},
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


def other_notes(tracks: list, names: dict[int, str]) -> list[dict]:
    """All pitched notes of Dettato's tracks, sorted, each with its own instrument: names[program] and the program itself."""
    notes = [{"pitch": int(pitch), "start": float(on), "end": float(off), "instrument": names[int(t.program)], "program": int(t.program)}
             for t in tracks if not t.is_drum for on, off, pitch, _ in t.notes]
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def lateness(notes: list[dict], others: list[dict]) -> float:
    """Median seconds by which `notes` start after the same hits in `others`; 0 when they share none."""
    starts = by_pitch(others)
    gaps = [n["start"] - starts[n["pitch"]][i] for n in notes if (i := nearest(n, starts)) is not None]
    return float(np.median(gaps)) if gaps else 0.0


def drum_hits(tracks: list, others: list[dict]) -> list[dict]:
    """Dettato's drum hits with its toms replaced by those in `others`, moved by how late `others` is on the shared hits."""
    hits = [{"pitch": int(pitch), "start": float(on), "end": float(off), "instrument": "drums"}
            for t in tracks if t.is_drum for on, off, pitch, _ in t.notes if int(pitch) not in TOMS]
    late = lateness(others, hits)
    toms = [{**n, "start": max(0.0, n["start"] - late), "end": max(0.0, n["end"] - late)} for n in others if n["pitch"] in TOMS]
    return sorted(hits + toms, key=lambda n: (n["start"], n["pitch"]))


def with_ends(notes: list[dict], others: list[dict]) -> list[dict]:
    """Each note with the end of the same note in `others`; a note `others` lacks, or ends before it starts, keeps its own."""
    starts, ends = by_pitch(others), by_pitch(others, "end")
    out = []
    for n in notes:
        i = nearest(n, starts)
        end = ends[n["pitch"]][i] if i is not None else n["end"]
        out.append({**n, "end": float(end) if end > n["start"] else n["end"]})
    return out


def with_lost_notes(notes: list[dict], found: list[dict], stem: str) -> list[dict]:
    """The stem's notes plus the found ones, which get the stem's most common instrument and a mark for refine_notes.py."""
    names = Counter(n["instrument"] for n in notes)
    name = names.most_common(1)[0][0] if names else next(iter(PROGRAM_NAMES[stem]))
    return sorted(notes + [{**n, "instrument": name, "from_mix": True} for n in found], key=lambda n: (n["start"], n["pitch"]))


def read_notes(path: Path) -> list[dict]:
    """Notes of a note file; none when the other transcriber skipped the stem."""
    return json.loads(path.read_text())["notes"] if path.exists() else []


def copy_other_stems(src: Path, dst: Path, stems: list[str]) -> list[str]:
    """Copy every note list except `stems` from src to dst; returns the copied stem names."""
    others = [p for p in sorted(src.glob("*.json")) if p.stem not in stems]
    for p in others:
        shutil.copyfile(p, dst / p.name)
    return [p.stem for p in others]


def mix_candidates(model, mix: Path) -> dict[str, tuple[list[dict], np.ndarray]]:
    """{stem: (notes Dettato gives to that instrument in the full mix, their prior probabilities)}."""
    from dettato import audio  # lazy, like Dettato in main
    from dettato.grouper.instruments import PROGRAM

    recorder = NoteRecorder(model.grouper)
    model.pitched(audio.load(str(mix)).at(16000))
    return {stem: recorder.candidates(PROGRAM, family) for stem, family in MIX_STEMS.items()}


def main(work: Path, variant: str, midi_variant: str, out_variant: str, stems: list[str]) -> None:
    """Write 02_midi/<out_variant>/ and its .done.json."""
    from dettato.grouper.instruments import INSTRUMENTS, PROGRAM  # lazy: the functions above are tested in a venv without dettato
    from dettato.pipeline import Dettato

    midi, wavs = work / "02_midi", work / "01_stems" / variant
    out = midi / out_variant
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": "dettato", "copied": copy_other_stems(midi / midi_variant, out, stems), "notes": {}, "from_mix": {}}
    model = Dettato.from_pretrained()

    def save(stem: str, notes: list[dict], name: str = "dettato") -> None:
        """Write one stem's notes and count them."""
        (out / f"{stem}.json").write_text(json.dumps({"model": name, "notes": notes}))
        summary["notes"][stem] = len(notes)
        print(f"{stem}: {len(notes)} notes", flush=True)

    def hear(stem: str) -> list:
        """Dettato's tracks of a stem; none when it is missing or silent."""
        wav = wavs / f"{stem}.wav"
        return model.transcribe(str(wav)).tracks if wav.exists() and not is_silent(wav) else []

    if "drums" in stems and (tracks := hear("drums")):
        save("drums", drum_hits(tracks, read_notes(midi / midi_variant / "drums.json")))
    if bass := read_notes(midi / midi_variant / f"{ENDS_STEM}.json"):
        save(ENDS_STEM, with_ends(bass, stem_notes(hear(ENDS_STEM), ENDS_STEM)), "muscriptor, ends by dettato")
    if "other" in stems and (notes := other_notes(hear("other"), dict(zip(PROGRAM.tolist(), INSTRUMENTS, strict=True)))):
        save("other", notes)
    pitched = {s: stem_notes(hear(s), s) for s in stems if s not in ("drums", "other")}
    for stem, notes in pitched.items():
        if notes and stem not in MIX_STEMS:
            save(stem, notes)
    for stem, (mix, prior) in mix_candidates(model, work / "00_prep" / "master.wav").items():
        found, share = lost_notes(pitched[stem], mix, prior)
        summary["from_mix"][stem] = {"stem_has": round(share, 3), "added": len(found)}
        print(f"{stem}: the stem has {share:.0%} of the mix's notes, {len(found)} added", flush=True)
        save(stem, with_lost_notes(pitched[stem], found, stem))  # also when empty: the next stages read the file
    (midi / f"{out_variant}.done.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(","))
