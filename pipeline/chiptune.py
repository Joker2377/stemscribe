"""Stage 4: play the finished song without its singers as 8-bit music: 02_midi/<variant>/instrumental_8bit.wav.

Runs in envs/tools.  Usage: chiptune.py <work_dir> <midi_variant>
A plain conversion of quantised/tracks.json: every note sounds, on the waves of the NES sound chip (2A03). Instruments are pulse
waves, the bass is a triangle, snare and cymbals are noise, kick and toms are 1-bit samples. Pitches are rounded to the chip's
timer steps, volumes to its 16 levels, and everything changes 60 times a second. A real chip has five channels with one note
each; here every track gets as many as it needs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

SR = 44100
OVER = 4                 # waves are drawn at 4x the rate, then filtered down, so their edges do not alias
FPS = 60
CPU = 1789773.0          # clock of the chip, Hz
WEIGHTS = {"pulse": 0.00752, "triangle": 0.00851, "noise": 0.00494, "sample": 0.00335}  # nesdev.org's linear mixer
PULSE_VOLUME = 8         # of 15
REST = 69.0              # pitch of a silent wave; any will do
SUNG = ("vocals", "voice")  # in the names of the tracks to leave out: lead_vocals, backing_vocals, other_voice, other_synth_voice
KICKS, TOMS = (35, 36), (41, 43, 45, 47, 48, 50)  # General MIDI drum keys
NOISE_PERIODS = (4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068)
# drum key -> (noise period index, first volume, volume lost per frame, priority); the others sound like a closed hat
SNARE, CRASH, RIDE, CLOSED_HAT = (7, 15, 1.2, 3), (4, 12, 0.3, 2), (2, 6, 0.7, 1), (2, 6, 2.0, 0)
NOISE_DRUMS = {38: SNARE, 40: SNARE, 37: (4, 11, 2.5, 3), 39: (6, 13, 1.5, 3), 46: (2, 7, 0.5, 1),
               49: CRASH, 52: CRASH, 55: CRASH, 57: CRASH, 51: RIDE, 59: RIDE}


def frame(t: float) -> int:
    """The 60 Hz frame nearest to a time."""
    return int(round(t * FPS))


def timer_hz(pitch: np.ndarray, steps: int) -> np.ndarray:
    """Frequency the chip really plays for a MIDI pitch: its timer counts whole clock ticks (steps per wave: pulse 16, triangle 32)."""
    hz = 440.0 * 2 ** ((pitch - 69) / 12)
    return CPU / (steps * (np.clip(np.round(CPU / (steps * hz) - 1), 8, 2047) + 1))


def hold(frames: np.ndarray) -> np.ndarray:
    """Per-frame values repeated up to the drawing rate."""
    return np.repeat(frames, SR * OVER // FPS)


def down(x: np.ndarray) -> np.ndarray:
    """From the drawing rate to SR."""
    return resample_poly(x.astype(np.float32), 1, OVER)


def pulse(pitch: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Square wave from per-frame pitch and on/off."""
    phase = np.cumsum(hold(timer_hz(pitch, 16)) / (SR * OVER)) % 1
    return down(((phase < 0.5) - 0.5) * hold(on * PULSE_VOLUME))


def triangle(pitch: np.ndarray, on: np.ndarray) -> np.ndarray:
    """The 32-step triangle, which has no volume control: it plays or it does not."""
    step = np.floor(np.cumsum(hold(timer_hz(pitch, 32)) / (SR * OVER)) % 1 * 32)
    return down((np.where(step < 16, step, 31 - step) - 7.5) * hold(on))


def noise(period: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """The chip's shift-register noise from per-frame period index and volume (0-15)."""
    bits, state = np.zeros(32767, np.float32), 1
    for i in range(len(bits)):
        bits[i] = state & 1
        state = (state >> 1) | (((state ^ (state >> 1)) & 1) << 14)
    pos = np.cumsum(hold(CPU / np.array(NOISE_PERIODS)[period]) / (SR * OVER)).astype(np.int64) % len(bits)
    return down((bits[pos] - 0.5) * hold(np.round(volume)))


def one_bit(x: np.ndarray) -> np.ndarray:
    """A signal in 0-127 as the chip's samples store it: every step goes up or down by 2."""
    out, level = np.zeros(len(x)), 64
    for i, want in enumerate(x):
        level = min(level + 2, 127) if want > level else max(level - 2, 0)
        out[i] = level
    return out - 64


def drum_sample(high: float, low: float, seconds: float) -> np.ndarray:
    """A falling tone (kick or tom) as a one-bit sample."""
    t = np.arange(int(SR * seconds)) / SR
    hz = low + (high - low) * np.exp(-t * 35)
    return one_bit(64 + 34 * np.sin(2 * np.pi * np.cumsum(hz) / SR) * np.exp(-t * 4 / seconds))


def sample_track(hits: list[dict], frames: int) -> np.ndarray:
    """Kicks and toms; a new hit cuts the one before."""
    out = np.zeros(frames * SR // FPS)
    tones = {p: drum_sample(260 + 12 * (p - 45), 85 + 5 * (p - 45), 0.28) for p in TOMS} | dict.fromkeys(KICKS, drum_sample(190, 48, 0.22))
    for n in sorted(hits, key=lambda n: n["start"]):
        start, tone = int(n["start"] * SR), tones[n["pitch"]]
        out[start:] = 0
        out[start:start + len(tone)] = tone[:max(0, len(out) - start)]
    return out


def noise_track(hits: list[dict], frames: int) -> np.ndarray:
    """Snare and cymbals; a hit gives way only to a more important one that is still louder than it."""
    period, volume, rank = np.zeros(frames, int), np.zeros(frames), np.full(frames, -1)
    for n in sorted(hits, key=lambda n: n["start"]):
        index, first, loss, priority = NOISE_DRUMS.get(n["pitch"], CLOSED_HAT)
        start = frame(n["start"])
        if start >= frames or (rank[start] > priority and volume[start] > first):
            continue
        fade = first - loss * np.arange(min(int(first / loss), frames - start))
        end = start + len(fade)
        period[start:end], volume[start:end], rank[start:end] = index, fade, priority
        volume[end:], rank[end:] = 0, -1
    return noise(period, volume)


def voices(notes: list[dict]) -> list[list[dict]]:
    """Notes spread over as few one-note-at-a-time voices as possible."""
    out: list[list[dict]] = []
    for n in sorted(notes, key=lambda n: n["start"]):
        free = next((v for v in out if v[-1]["end"] <= n["start"]), None)
        if free is None:
            out.append([n])
        else:
            free.append(n)
    return out


def voice_frames(notes: list[dict], frames: int) -> tuple[np.ndarray, np.ndarray]:
    """(pitch, on) of one voice in each frame, off for the last frame of each note so that repeated notes are heard."""
    pitch, on = np.full(frames, REST), np.zeros(frames)
    for n in notes:
        a, b = frame(n["start"]), min(frame(n["end"]), frames)
        pitch[a:b], on[a:max(b - 1, a + 1)] = n["pitch"], 1
    return pitch, on


def instruments(tracks: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The tracks nobody sings."""
    return {name: notes for name, notes in tracks.items() if not any(word in name for word in SUNG)}


def play(tracks: dict[str, list[dict]]) -> np.ndarray:
    """Mono audio of all notes, weighted like the chip's mixer, rounded off like the console's output, peak 0.9."""
    frames = frame(max((n["end"] for notes in tracks.values() for n in notes), default=0) + 1)
    out = np.zeros(frames * SR // FPS)
    for name, notes in tracks.items():
        if name == "drums":
            sampled = [n for n in notes if n["pitch"] in KICKS + TOMS]
            out += WEIGHTS["sample"] * sample_track(sampled, frames)
            out += WEIGHTS["noise"] * noise_track([n for n in notes if n["pitch"] not in KICKS + TOMS], frames)
            continue
        kind, wave = ("triangle", triangle) if name == "bass" else ("pulse", pulse)
        for voice in voices(notes):
            out += WEIGHTS[kind] * wave(*voice_frames(voice, frames))
    out = sosfilt(butter(1, [60, 14000], "band", fs=SR, output="sos"), out)
    return 0.9 * out / max(np.abs(out).max(), 1e-9)


def main(work: Path, variant: str) -> None:
    """Write instrumental_8bit.wav next to song.mid."""
    midi_dir = work / "02_midi" / variant
    tracks = instruments(json.loads((midi_dir / "quantised" / "tracks.json").read_text()))
    sf.write(midi_dir / "instrumental_8bit.wav", play(tracks), SR)
    print("8-bit:", ", ".join(tracks), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
