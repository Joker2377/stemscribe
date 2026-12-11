// Transport: schedules MIDI notes, the separated stems and the original audio on one AudioContext clock,
// so what you hear and the playhead in the roll come from the same time source.
import { playNote } from "./synth.js";

// Schedule notes this far ahead. Long on purpose: a main-thread stall (redraw, a 40-note pile-up, a background
// tab's 1 s timer throttling) shorter than this cannot make notes late. Mix changes act on live gains and
// seek/pause drop the whole bus, so nothing waits on the lookahead.
const LOOKAHEAD_S = 1.5;
const TICK_MS = 25;        // scheduler interval

export class Player {
  // tracks: [{notes (sorted by start), kind, volume, stem, stemVolume, mute, solo}]: one group = MIDI + its stem.
  constructor(ctx, tracks) {
    this.ctx = ctx;
    this.tracks = tracks;
    this.audio = null;    // decoded original song
    this.stems = {};      // stem name -> decoded audio, shared by every track with that t.stem
    this.master = false;  // whether the original song plays (the stems already add up to it)
    this.volume = 1;      // overall volume
    this.masterVolume = 1;  // original song level, set together with the stems by the overall balance
    this.offset = 0;       // song time when playback (re)started
    this.started = 0;      // ctx time at that moment
    this.playing = false;
    this.bus = null;
  }

  // Current song time in seconds, corrected for output latency so it matches what is heard.
  time() {
    if (!this.playing) return this.offset;
    const lat = this.ctx.outputLatency || this.ctx.baseLatency || 0;
    return Math.max(0, this.offset + this.ctx.currentTime - this.started - lat);
  }

  // Start playing from song time `at`.
  async play(at = this.offset) {
    await this.ctx.resume();
    this.stopBus();
    this.offset = at;
    this.started = this.ctx.currentTime + 0.05;
    this.playing = true;
    this.makeBus();
    for (const t of this.tracks) t.next = firstAtOrAfter(t.notes, at);
    if (this.audio) this.startAudio(this.audio, this.masterGain, at);
    for (const [name, buf] of Object.entries(this.stems)) this.startAudio(buf, this.stemGains[name], at);
    this.schedule();
    this.timer = setInterval(() => this.schedule(), TICK_MS);
  }

  // Play a decoded buffer into `out` from song time `at`, in sync with the notes.
  startAudio(buffer, out, at) {
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(out);
    src.start(this.started, at);
  }

  // Pause, remembering the position.
  pause() {
    if (!this.playing) return;
    this.offset = this.time();
    this.playing = false;
    this.stopBus();
  }

  // Jump to song time `at`, keeping the play/pause state.
  seek(at) {
    if (this.playing) this.play(at);
    else this.offset = at;
  }

  // Fresh output graph for this playback run: dropping it later silences everything already scheduled.
  makeBus() {
    this.bus = this.ctx.createGain();
    this.bus.connect(this.ctx.destination);
    this.masterGain = this.ctx.createGain();
    this.masterGain.connect(this.bus);
    this.stemGains = {};
    for (const name in this.stems) {
      this.stemGains[name] = this.ctx.createGain();
      this.stemGains[name].connect(this.bus);
    }
    for (const t of this.tracks) {
      t.gain = this.ctx.createGain();
      t.gain.connect(this.bus);
    }
    this.applyMix();
  }

  // Disconnect the current output graph and stop the scheduler.
  stopBus() {
    clearInterval(this.timer);
    if (this.bus) this.bus.disconnect();
    this.bus = null;
  }

  // Push volume / per-track levels / master switch / mute / solo into the live gains (only the overall volume
  // multiplies; the balance slider writes the per-track levels instead, see balanceLevels).
  applyMix() {
    if (!this.bus) return;
    const anySolo = this.tracks.some((t) => t.solo);
    for (const t of this.tracks) t.gain.gain.value = audible(t, anySolo) ? t.volume : 0;
    for (const name in this.stemGains) this.stemGains[name].gain.value = stemLevel(this.tracks, name, anySolo);
    this.masterGain.gain.value = this.master ? this.masterVolume : 0;
    this.bus.gain.value = this.volume;
  }

  // Schedule every note that starts before now + lookahead.
  schedule() {
    const horizon = this.offset + this.ctx.currentTime - this.started + LOOKAHEAD_S;
    for (const t of this.tracks) {
      while (t.next < t.notes.length && t.notes[t.next].start < horizon) {
        const n = t.notes[t.next++];
        playNote(this.ctx, t.gain, t.kind, n, this.started + n.start - this.offset, n.end - n.start);
      }
    }
  }
}

// Whether a track should sound given the solo state.
export function audible(t, anySolo) {
  return anySolo ? t.solo : !t.mute;
}

// Audio-vs-MIDI balance (0 = only audio, 1 = only MIDI) as levels: both full in the middle, the other side fades
// out towards either end.
export function balanceLevels(balance) {
  return { midi: Math.min(1, 2 * balance), audio: Math.min(1, 2 * (1 - balance)) };
}

// Volume of a shared stem: the loudest audible track using it (soloing guitar_1 still plays the whole guitar stem).
export function stemLevel(tracks, name, anySolo) {
  return Math.max(0, ...tracks.filter((t) => t.stem === name && audible(t, anySolo)).map((t) => t.stemVolume));
}

// Index of the first note starting at or after `time` (binary search).
export function firstAtOrAfter(notes, time) {
  let lo = 0, hi = notes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (notes[mid].start < time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
