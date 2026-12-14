"""Stage 3.2: drop notes nobody can hear.

Runs in envs/tools.  Usage: refine_notes.py <work_dir> <stem_variant> [midi_variant=stem_variant]
Reads 01_stems/<v>/<stem>.wav + 02_midi/<m>/<stem>.json, writes 02_midi/<m>_refined/<stem>.json.
A transcriber can write notes over leakage in a stem that is resting (demo: 13 backing vocal notes 65-78 dB below the mix).
Notes taken from the full mix stay: they were added because the stem lost them, so the stem cannot judge them.
Notes are not shifted: Dettato's onsets, and MuScriptor's of all but the drums, sit on the sound. The 3-23 ms subtracted before
were the delay from Slakh's MIDI to its own audio, so they put real songs ahead of the sound.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

from assign_guitars import HOP, NFFT

LISTEN_S = 0.3          # a note is judged by its first part; what follows may be other notes
INAUDIBLE_DB = 60.0     # a thousandth of the stem's loudest amplitude, the level at which reverb counts as gone (RT60)


def level_db(wav: Path) -> tuple[np.ndarray, float]:
    """(power of each frame in dB relative to the stem's loudest one, frames per second)."""
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    frame = (np.abs(stft(audio.mean(1), sr, nperseg=NFFT, noverlap=NFFT - HOP)[2]) ** 2).sum(0)
    return 10 * np.log10(frame / max(frame.max(), 1e-30) + 1e-30), sr / HOP


def audible(note: dict, level: np.ndarray, rate: float) -> bool:
    """Whether the mean power of the note's first LISTEN_S (or of all of it, if shorter) is above -INAUDIBLE_DB."""
    first = int(note["start"] * rate)
    last = max(first + 1, min(int(note["end"] * rate), first + int(np.ceil(LISTEN_S * rate))))
    seg = level[first:last]
    return len(seg) == 0 or 10 * np.log10(np.mean(10 ** (seg / 10))) >= -INAUDIBLE_DB


def kept_notes(notes: list[dict], level: np.ndarray, rate: float) -> list[dict]:
    """The notes that are audible in the stem or came from the full mix."""
    return [n for n in notes if n.get("from_mix") or audible(n, level, rate)]


def main(work: Path, variant: str, midi_variant: str) -> None:
    """Refine every stem json of 02_midi/<midi_variant>/ into 02_midi/<midi_variant>_refined/,
    measuring against the audio of 01_stems/<variant>/."""
    src, dst = work / "02_midi" / midi_variant, work / "02_midi" / f"{midi_variant}_refined"
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.json")):
        data = json.loads(path.read_text())
        level, rate = level_db(work / "01_stems" / variant / f"{path.stem}.wav")
        kept = kept_notes(data["notes"], level, rate)
        print(f"{path.stem}: {len(data['notes']) - len(kept)} of {len(data['notes'])} notes are inaudible", flush=True)
        (dst / path.name).write_text(json.dumps({**data, "notes": kept}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else sys.argv[2])
