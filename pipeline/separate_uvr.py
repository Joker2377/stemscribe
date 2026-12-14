"""Stage 2 (audio-separator): run any UVR/Roformer model into 01_stems/<name>/.

Runs in envs/separator.  Usage: separate_uvr.py <work_dir> <model_file> <name>
e.g. separate_uvr.py work/abc BS-Roformer-SW.ckpt bs_roformer_sw
"""
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from audio_separator.separator import Separator

from stems_io import write_stems

MODEL_DIR = Path(__file__).resolve().parents[1] / "envs" / "models"


def stem_name(path: Path) -> str:
    """'master_(Guitar)_BS-Roformer-SW.wav' -> 'guitar'."""
    return re.search(r"_\(([^)]+)\)", path.name).group(1).lower()


def run_model(wav: Path, model_file: str) -> dict[str, tuple[np.ndarray, int]]:
    """Run one audio-separator model on a wav; return {output stem name: ((samples, 2) float32, sample rate)}."""
    with tempfile.TemporaryDirectory() as tmp:
        # threshold 1.0 = never rescale, keeps stems summable. Autocast (half precision) is nearly twice as fast and changes
        # the main stems by about -55 dB (worst on a demo song: backing vocals, -36 dB).
        # ponytail: reloads the model per call (a few calls, a few s each); cache if stems grow
        sep = Separator(model_file_dir=str(MODEL_DIR), output_dir=tmp, normalization_threshold=1.0, use_autocast=True)
        sep.load_model(model_file)
        files = [Path(tmp) / Path(f).name for f in sep.separate(str(wav))]
        return {stem_name(f): sf.read(f, dtype="float32") for f in files}


def main(work: Path, model_file: str, name: str) -> None:
    """Separate master.wav and write stems under 01_stems/<name>/."""
    master = work / "00_prep" / "master.wav"
    audio, sr = sf.read(master, dtype="float32")
    stems = {stem: samples for stem, (samples, _) in run_model(master, model_file).items()}
    write_stems(work / "01_stems" / name, audio, stems, sr, {"model": model_file})


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
