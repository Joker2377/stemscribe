"""Notes the full mix has and a separated stem lost.  Pure functions and a recorder, used by transcribe_dettato.py.

Dettato hears the song twice: the separated stem and the full mix. Stems are the better source, unless separation put the
instrument elsewhere. How much a stem lost is estimated from the song itself, so there is no gate to tune:
- prior: Dettato's own probability that a mix note is there and is this instrument's (onset confidence x instrument probability)
- evidence: whether the stem has the note. Of the real notes a good stem has nearly all, so a note it lacks is probably wrong;
  a stem that lost the instrument has few, so its silence says little. EM finds that share together with each note's probability
- a note is added when it is more likely real than not
"""
import numpy as np

SAME_NOTE_S = 0.05  # one note heard twice: the usual onset tolerance in transcription research


class NoteRecorder:
    """Keeps the per-note arrays inside Dettato's grouper, which its public output leaves out."""

    def __init__(self, grouper) -> None:
        """Wrap the grouper's predict and _tracks so that they also store what they compute."""
        predict, tracks = grouper.predict, grouper._tracks

        def stored_predict(song):
            """predict(), remembering the instrument probabilities."""
            pred = predict(song)
            self.probs = pred["probs"]
            return pred

        def stored_tracks(*args):
            """_tracks(), remembering (onset, offset, pitch, confidence, groups)."""
            self.notes = args
            return tracks(*args)

        self.probs, self.notes = np.zeros((0, 1)), ((), (), (), (), [])
        grouper.predict, grouper._tracks = stored_predict, stored_tracks

    def candidates(self, programs: np.ndarray, family: int) -> tuple[list[dict], np.ndarray]:
        """(the last song's notes in tracks of a General MIDI family of 8 programs, each one's prior probability)."""
        on, off, pitch, conf, groups = self.notes
        members = np.asarray(programs) // 8 == family
        ids = sorted((i for k, track in groups if members[k] for i in track), key=lambda i: (on[i], pitch[i]))
        notes = [{"pitch": int(pitch[i]), "start": float(on[i]), "end": float(max(off[i], on[i] + 0.02))} for i in ids]
        return notes, np.array([conf[i] * self.probs[i, members].sum() for i in ids], dtype=float)


def nearest(note: dict, others: dict[int, np.ndarray]) -> int | None:
    """Index of the onset nearest to the note's in others[pitch], or None when none is within SAME_NOTE_S."""
    starts = others.get(note["pitch"])
    if starts is None:
        return None
    i = int(np.argmin(np.abs(starts - note["start"])))
    return i if abs(starts[i] - note["start"]) <= SAME_NOTE_S else None


def by_pitch(notes: list[dict], key: str = "start") -> dict[int, np.ndarray]:
    """{pitch: the notes' `key` values in list order}."""
    out: dict[int, list[float]] = {}
    for n in notes:
        out.setdefault(n["pitch"], []).append(n[key])
    return {p: np.array(v) for p, v in out.items()}


def real_notes(prior: np.ndarray, heard: np.ndarray, rounds: int = 200) -> tuple[float, np.ndarray]:
    """(share of the real notes the stem has, each note's probability of being real), by EM.
    The shares start from one imagined note of each outcome (Laplace's rule), so short songs stay away from 0 and 1."""
    post, has_real = prior, 0.5
    for _ in range(rounds):
        has_real, has_wrong = ((np.sum(w * heard) + 1) / (np.sum(w) + 2) for w in (post, 1 - post))
        real = prior * np.where(heard, has_real, 1 - has_real)
        wrong = (1 - prior) * np.where(heard, has_wrong, 1 - has_wrong)
        post = real / np.maximum(real + wrong, 1e-12)
    return float(has_real), post


def lost_notes(own: list[dict], mix: list[dict], prior: np.ndarray) -> tuple[list[dict], float]:
    """(mix notes the stem lacks that are more likely real than not, the share of real notes the stem has)."""
    if not mix:
        return [], 1.0
    starts = by_pitch(own)
    heard = np.array([nearest(n, starts) is not None for n in mix])
    share, post = real_notes(prior, heard)
    return [n for n, h, p in zip(mix, heard, post, strict=True) if not h and p > 0.5], share
