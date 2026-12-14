"""Stage 3.5: give every player a track: split guitar MIDI into guitar_1 / guitar_2 by comparing each note's energy in two
signals, and other into one other_<instrument> per instrument the transcriber named.

Runs in envs/tools.  Usage: assign_guitars.py <work_dir> <stem_variant> <midi_variant> [pan|model]
- pan:   left vs right channel of 01_stems/<stem_variant>/guitar.wav -> 02_midi/<midi_variant>_noteassign/
- model: the trained splitter's 01_stems/<stem_variant>_gmodel/guitar_{1,2}.wav (higher / lower part)
         -> 02_midi/<midi_variant>_modelassign/  (Slakh balanced_acc 0.76 vs 0.50 for pan)
The full guitar is transcribed once (02_midi/<midi_variant>/guitar.json); only the assignment uses the two
signals, so bleed between them cannot add notes. Each note goes to the signal in which it is louder; putting near-even
notes on both tracks scored the same on Slakh for every width of "near-even". The remaining stems are hard-linked.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

NFFT = 4096
HOP = 1024
HARMONICS = 6
ATTACK_S = 0.3  # only look at the start of each note; long sustains collect bleed from later notes

OUT_SUFFIX = {"pan": "noteassign", "model": "modelassign"}


def power(x: np.ndarray, sr: int) -> np.ndarray:
    """Power spectrogram of a mono signal."""
    return np.abs(stft(x, sr, nperseg=NFFT, noverlap=NFFT - HOP)[2]) ** 2


def stereo_power(wav: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Power spectrograms of left and right channel, plus sample rate."""
    audio, sr = sf.read(wav, dtype="float32")
    return power(audio[:, 0], sr), power(audio[:, 1], sr), sr


def model_power(stems: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Power spectrograms of the model's guitar_1 / guitar_2 (channels averaged), plus sample rate."""
    (a, sr), (b, _) = (sf.read(stems / f"guitar_{k}.wav", dtype="float32") for k in (1, 2))
    return power(a.mean(1), sr), power(b.mean(1), sr), sr


def harmonic_bins(pitch: int, sr: int, n_bins: int) -> np.ndarray:
    """STFT bin indices (+-1 neighbour) of the first HARMONICS partials of a MIDI pitch."""
    f0 = 440.0 * 2 ** ((pitch - 69) / 12)
    centers = np.round(f0 * np.arange(1, HARMONICS + 1) * NFFT / sr).astype(int)
    bins = np.unique(np.concatenate([centers - 1, centers, centers + 1]))
    return bins[(bins >= 0) & (bins < n_bins)]


def note_pan(note: dict, pl: np.ndarray, pr: np.ndarray, sr: int) -> float:
    """(R - L) / (R + L) energy at the note's harmonics during its attack; -1 = hard left."""
    f0 = int(note["start"] * sr / HOP)
    f1 = max(f0 + 1, int(min(note["end"], note["start"] + ATTACK_S) * sr / HOP) + 1)
    bins = harmonic_bins(note["pitch"], sr, pl.shape[0])
    el, er = pl[bins, f0:f1].sum(), pr[bins, f0:f1].sum()
    return float((er - el) / (er + el + 1e-12))


def assign(notes: list[dict], pans: list[float]) -> tuple[list[dict], list[dict]]:
    """(guitar_1, guitar_2): every note goes to the side its balance leans to."""
    g1 = [n for n, p in zip(notes, pans, strict=True) if p <= 0]
    g2 = [n for n, p in zip(notes, pans, strict=True) if p > 0]
    return g1, g2


def link_other_stems(src: Path, dst: Path) -> None:
    """Hard-link every note json except guitar and other into the new variant folder."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.json"):
        if not f.stem.startswith(("guitar", "other")) and not (dst / f.name).exists():
            os.link(f, dst / f.name)


def by_instrument(notes: list[dict]) -> dict[str, list[dict]]:
    """{instrument: its notes}, in order of first appearance."""
    out: dict[str, list[dict]] = {}
    for n in notes:
        out.setdefault(n["instrument"], []).append(n)
    return out


def split_other(src: Path, dst: Path) -> None:
    """Write other.json as one other_<instrument>.json per instrument, replacing those of an earlier run."""
    for old in [*dst.glob("other*.json"), *dst.glob("other*.mid")]:
        old.unlink()
    path = src / "other.json"
    data = json.loads(path.read_text()) if path.exists() else {"notes": []}
    for name, notes in by_instrument(data["notes"]).items():
        (dst / f"other_{name}.json").write_text(json.dumps({**data, "notes": notes}))
        print(f"other: {name} {len(notes)}")


def main(work: Path, variant: str, midi_variant: str, mode: str) -> None:
    """Assign each guitar note to guitar_1 / guitar_2, split other, and write the new midi variant."""
    src = work / "02_midi" / midi_variant
    dst = work / "02_midi" / f"{midi_variant}_{OUT_SUFFIX[mode]}"
    link_other_stems(src, dst)
    split_other(src, dst)
    data = json.loads((src / "guitar.json").read_text())
    pl, pr, sr = (stereo_power(work / "01_stems" / variant / "guitar.wav") if mode == "pan"
                  else model_power(work / "01_stems" / f"{variant}_gmodel"))
    pans = [note_pan(n, pl, pr, sr) for n in data["notes"]]
    g1, g2 = assign(data["notes"], pans)
    for name, notes in (("guitar_1", g1), ("guitar_2", g2)):
        (dst / f"{name}.json").write_text(json.dumps({**data, "notes": notes, "split": mode}))
    hist = np.histogram(pans, bins=10, range=(-1, 1))[0]
    print(f"notes {len(pans)}  guitar_1 {len(g1)}  guitar_2 {len(g2)}")
    print("pan histogram L..R:", " ".join(str(h) for h in hist))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "pan")
