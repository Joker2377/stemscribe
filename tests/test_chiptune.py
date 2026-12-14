"""Tests for the 8-bit version of a song."""
import numpy as np

from chiptune import SR, instruments, play, voices


def note(pitch, start, end):
    """A note dict."""
    return {"pitch": pitch, "start": start, "end": end}


def loud(x, start, end):
    """RMS of x between two times."""
    return float(np.sqrt(np.mean(x[int(start * SR):int(end * SR)] ** 2)))


def test_singers_are_left_out():
    names = ["lead_vocals", "backing_vocals", "other_voice", "other_synth_lead", "bass"]
    assert list(instruments(dict.fromkeys(names, []))) == ["other_synth_lead", "bass"]


def test_a_chord_needs_one_voice_per_note():
    """Overlapping notes are spread over voices, and a voice is used again once it is free."""
    assert [len(v) for v in voices([note(60, 0, 1), note(64, 0, 2), note(62, 1, 2)])] == [2, 1]


def test_every_note_of_a_chord_sounds():
    """A one second chord shows both pitches, and the song is silent afterwards."""
    x = play({"piano": [note(69, 0, 1), note(76, 0, 1)]})
    power = np.abs(np.fft.rfft(x[:SR]))
    assert all(power[int(hz) - 3:int(hz) + 4].max() > 0.2 * power.max() for hz in (440, 659))
    assert loud(x, 1.2, 1.9) < 0.01 * loud(x, 0, 1)


def test_drums_sound_at_their_time():
    """A kick and a snare, and a song without notes does not fail."""
    x = play({"drums": [note(36, 0.5, 0.6), note(38, 1.5, 1.6)]})
    assert loud(x, 0, 0.45) < 0.01 * min(loud(x, 0.5, 0.6), loud(x, 1.5, 1.6))
    assert not play({"drums": [], "piano": []}).any()
