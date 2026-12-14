// Page logic: song list + upload, progress view, result view (roll + MIDI / stem / original playback).
import { family } from "./synth.js";
import { Player, audible, balanceLevels } from "./player.js";
import { LANE_H, RULER_H, Roll, prepareLane } from "./roll.js";

const ORDER = ["lead_vocals", "backing_vocals", "guitar_1", "guitar_2", "piano", "bass", "drums", "other"];
const COLORS = ["#ff7a7a", "#ffb37a", "#ffe07a", "#b5f07a", "#7af0c8", "#7ac8ff", "#a88cff", "#ff8ce0"];
const STATUS = { done: "完成", running: "處理中", queued: "排隊中", failed: "失敗", incomplete: "未完成" };

const $ = (id) => document.getElementById(id);
let songs = [];
let current = null;   // {id, player, roll, tracks}
let selected = null;
let shown = null;     // song whose result view is shown or loading

// Fetch JSON or throw.
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// Refresh the song list (and the progress view of the selected song) from the server.
async function poll() {
  songs = await getJSON("/api/songs");
  $("songs").innerHTML = "";
  for (const s of songs) {
    const li = document.createElement("li");
    li.className = s.id === selected ? "sel" : "";
    const actions = document.createElement("span");
    actions.className = "acts";
    if (canRetry(s)) actions.append(iconButton("↻", "重試（從失敗的階段繼續）", () => retrySong(s)));
    actions.append(iconButton("✕", "從清單移除（刪除這首歌的處理結果）", () => removeSong(s)));
    li.innerHTML = `<span class="st">${STATUS[s.status]}</span>`;
    li.append(actions, s.name);
    li.onclick = () => select(s.id);
    $("songs").append(li);
  }
  if (selected && !songs.some((x) => x.id === selected)) clearSelection();  // removed (here or by another client)
  const s = songs.find((x) => x.id === selected);
  if (s && s.status !== "done") showProgress(s);
  if (s && s.status === "done" && shown !== s.id) showResult(s);
}

// Open a song: its result if finished, else its progress.
function select(id) {
  selected = id;
  const s = songs.find((x) => x.id === id);
  $("title").textContent = s.name;
  if (s.status === "done") showResult(s);
  else showProgress(s);
  poll();
}

// Stage checklist plus the tail of the log for a song that is not finished.
function showProgress(s) {
  closeResult();
  const items = s.stages.map((st) => {
    const mark = s.done.includes(st) ? "✔" : st === s.stage && s.status === "running" ? "⏳" : "·";
    return `<li>${mark} ${st}</li>`;
  }).join("");
  $("progress").innerHTML = `<b>${STATUS[s.status]}</b> `;
  if (canRetry(s)) $("progress").append(button("↻ 重試", () => retrySong(s)));
  $("progress").insertAdjacentHTML("beforeend", `<ul>${items}</ul>`
    + (s.log.length ? `<pre>${s.log.join("\n").replace(/</g, "&lt;")}</pre>` : ""));
  $("progress").hidden = false;
}

// A song can be queued again when its last run failed or stopped part-way (e.g. the server restarted).
function canRetry(s) {
  return s.status === "failed" || s.status === "incomplete";
}

// Re-queue a failed song; finished stages are skipped by run.py, so it resumes where it broke.
async function retrySong(s) {
  await fetch(`/api/songs/${encodeURIComponent(s.id)}/retry`, { method: "PUT" });
  await poll();
}

// Remove a song in any state (stops it if queued / running) and delete its results, after confirming.
async function removeSong(s) {
  const running = s.status === "running" || s.status === "queued";
  if (!confirm(`移除「${s.name}」並刪除它的處理結果？${running ? "\n（會先停止處理）" : ""}`)) return;
  await fetch(`/api/songs/${encodeURIComponent(s.id)}`, { method: "DELETE" });
  if (s.id === selected) clearSelection();
  await poll();
}

// Back to the empty "pick a song" state.
function clearSelection() {
  selected = null;
  closeResult();
  $("progress").hidden = true;
  $("title").textContent = "選一首歌";
}

// Tear down the playing result view.
function closeResult() {
  if (current) {
    current.player.pause();
    current.player.ctx.close();
  }
  current = shown = null;
  $("roll").hidden = true;
  $("play").disabled = true;
  for (const id of ["download", "download-quantised", "download-8bit"]) $(id).hidden = true;
}

// Most frequent instrument label among a track's notes.
function mainInstrument(notes) {
  const count = {};
  for (const n of notes) count[n.instrument] = (count[n.instrument] || 0) + 1;
  return Object.entries(count).sort((a, b) => b[1] - a[1])[0]?.[0] || "";
}

// Load the finished MIDI tracks (same JSON merge.py turns into song.mid) in display order.
async function loadTracks(s) {
  const base = `/files/${s.id}/02_midi/${s.variant}/`;
  const names = [...s.tracks].sort((a, b) => rank(a) - rank(b));
  const tracks = await Promise.all(names.map(async (name, i) => {
    const notes = playable((await getJSON(base + name + ".json")).notes);
    const instrument = mainInstrument(notes);
    const stem = s.stems[name]?.split("/").pop().replace(".wav", "");  // guitar_1 and guitar_2 share "guitar"
    return { name, notes, instrument, kind: family(instrument), color: COLORS[i % COLORS.length],
             volume: 1, stem, stemVolume: 1, mute: false, solo: false };
  }));
  return tracks.filter((t) => t.notes.length);
}

// Notes in the order the player needs, without zero-length ones (same as merge.drop_zero_length).
function playable(notes) {
  return notes.filter((n) => n.end - n.start > 1e-3).sort((a, b) => a.start - b.start);
}

// Give every track its two note lists: as transcribed and quantised. False for songs merged before there was a quantised one.
async function loadVersions(s, tracks) {
  const r = await fetch(`/files/${s.id}/02_midi/${s.variant}/quantised/tracks.json`);
  const quantised = r.ok ? await r.json() : null;
  for (const t of tracks) t.versions = { original: t.notes, quantised: quantised ? playable(quantised[t.name]) : t.notes };
  return quantised !== null;
}

// Show and play one version of every track's notes.
function useVersion(tracks, quantised) {
  for (const t of tracks) {
    t.notes = quantised ? t.versions.quantised : t.versions.original;
    prepareLane(t);
  }
}

// Position of a track name in ORDER (unknown names last).
function rank(name) {
  const i = ORDER.indexOf(name);
  return i < 0 ? ORDER.length : i;
}

// Point a download link at one of the song's result files and show it.
function offerDownload(id, s, file, suffix) {
  $(id).href = `/files/${s.id}/02_midi/${s.variant}/${file}`;
  $(id).download = s.name.replace(/\W+/g, "_") + suffix + file.slice(file.lastIndexOf("."));
  $(id).hidden = false;
}

// Build the result view: lanes, transport, and the stems + original audio (decoded in the background).
async function showResult(s) {
  closeResult();
  shown = s.id;
  $("progress").hidden = true;
  const analysis = await getJSON(`/files/${s.id}/00_prep/analysis.json`);
  const grid = await getJSON(`/files/${s.id}/00_prep/beats.json`);
  const tracks = await loadTracks(s);
  const hasQuantised = await loadVersions(s, tracks);
  if (shown !== s.id) return;
  useVersion(tracks, $("quantised").classList.contains("on"));
  $("quantised").disabled = !hasQuantised;
  const ctx = new AudioContext();
  const player = new Player(ctx, tracks);
  player.master = $("master").classList.contains("on");
  player.volume = Number($("volume").value);
  setLevels(tracks, player, Number($("balance").value));
  const roll = new Roll($("lanes"), tracks, grid.beats, grid.downbeats, analysis.duration_s,
                        (t) => player.seek(t));
  current = { id: s.id, player, roll, tracks, duration: analysis.duration_s };
  renderHeads(tracks, player);
  $("roll").hidden = false;
  $("play").disabled = false;
  offerDownload("download", s, "song.mid", "");
  if (hasQuantised) offerDownload("download-quantised", s, "song_quantised.mid", "_quantised");
  if (s.done.includes("chiptune")) offerDownload("download-8bit", s, "instrumental_8bit.wav", "_8bit");
  loadAudio(s, ctx, player);
}

// Decode 00_prep/master.wav (the file the notes were timed against) and every group's stem, as compressed
// Opus from /audio/, then hand them all to the player at once.
async function loadAudio(s, ctx, player) {
  $("audio").textContent = "音訊（載入中）";
  const decode = async (rel) => ctx.decodeAudioData(await (await fetch(`/audio/${s.id}/${rel}`)).arrayBuffer());
  const stems = Object.fromEntries(player.tracks.filter((t) => t.stem).map((t) => [t.stem, s.stems[t.name]]));
  const [audio, ...bufs] = await Promise.all([decode("00_prep/master.wav"), ...Object.values(stems).map(decode)]);
  if (current?.player !== player) return;
  player.audio = audio;
  player.stems = Object.fromEntries(Object.keys(stems).map((name, i) => [name, bufs[i]]));
  if (player.playing) player.play(player.time());  // pick up the audio mid-playback
  $("audio").textContent = "音訊";
}

// Track header column: name, instrument, group mute / solo, MIDI volume, stem volume.
function renderHeads(tracks, player) {
  const heads = $("heads");
  heads.innerHTML = `<div style="height:${RULER_H}px"></div>`;
  for (const t of tracks) {
    const div = document.createElement("div");
    div.className = "head";
    div.style.height = LANE_H + "px";  // header rows line up with the lanes on the canvas
    div.innerHTML = `<div class="name" style="color:${t.color}">${t.name}</div>`
      + `<div class="inst">${t.instrument} · ${t.notes.length} 音</div>`;
    const mute = button("M", () => { t.mute = !t.mute; mute.className = t.mute ? "on" : ""; updateMix(); });
    const solo = button("S", () => { t.solo = !t.solo; solo.className = t.solo ? "on" : ""; updateMix(); });
    const vol = t.volumeSlider = slider(0, 1.5, t.volume, (v) => { t.volume = v; player.applyMix(); });
    div.append(row(mute, solo), row(label("MIDI"), vol));
    if (t.stem) {
      const stemVol = t.stemSlider = slider(0, 1.5, t.stemVolume, (v) => { t.stemVolume = v; player.applyMix(); });
      stemVol.title = `${t.stem}.wav`;
      div.append(row(label("音軌"), stemVol));
    }
    heads.append(div);
  }
}

// Overall balance overwrites every track's MIDI / stem level (and the original song's), moving their sliders too;
// after that each track's sliders are the only thing setting its level.
function setLevels(tracks, player, balance) {
  const { midi, audio } = balanceLevels(balance);
  for (const t of tracks) {
    t.volume = midi;
    t.stemVolume = audio;
    if (t.volumeSlider) t.volumeSlider.value = midi;
    if (t.stemSlider) t.stemSlider.value = audio;
  }
  player.masterVolume = audio;
  player.applyMix();
}

// One fixed-height line of header controls.
function row(...children) {
  const d = document.createElement("div");
  d.className = "row";
  d.append(...children);
  return d;
}

// Fixed-width caption in front of a slider, so the sliders line up.
function label(text) {
  const s = document.createElement("span");
  s.className = "lbl";
  s.textContent = text;
  return s;
}

// Small button with a click handler.
function button(label, onclick) {
  const b = document.createElement("button");
  b.textContent = label;
  b.onclick = onclick;
  return b;
}

// Small list-row button that does its action without also selecting the row.
function iconButton(text, title, onclick) {
  const b = button(text, (e) => { e.stopPropagation(); onclick(); });
  b.className = "icon";
  b.title = title;
  return b;
}

// Range input calling onInput(value); double-click resets it to `initial`.
function slider(min, max, initial, onInput) {
  const s = document.createElement("input");
  Object.assign(s, { type: "range", min, max, step: 0.01, value: initial });
  s.oninput = () => onInput(Number(s.value));
  s.ondblclick = () => { s.value = initial; onInput(initial); };
  return s;
}

// Apply mute / solo to the audio and dim silent lanes.
function updateMix() {
  const anySolo = current.tracks.some((t) => t.solo);
  for (const t of current.tracks) t.dim = !audible(t, anySolo);
  current.player.applyMix();
}

// Toggle play / pause.
function togglePlay() {
  if (!current) return;
  const p = current.player;
  if (p.playing) p.pause();
  else p.play(p.time() >= current.duration ? 0 : p.time());
}

// m:ss.s
function fmt(t) {
  return `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
}

// Animation loop: redraw the roll at the player's clock.
function frame() {
  if (current) {
    const p = current.player, t = p.time();
    if (p.playing && t >= current.duration) p.pause();
    if (p.playing) current.roll.follow(t);
    current.roll.draw(t);
    $("clock").textContent = fmt(t);
    $("play").textContent = p.playing ? "⏸ 暫停" : "▶ 播放";
  }
  requestAnimationFrame(frame);
}

// Send the chosen file as the raw request body; the server queues it.
async function upload(file) {
  const r = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: "PUT", body: file });
  const { id } = await r.json();
  await poll();
  select(id);
}

$("play").onclick = togglePlay;
// Overall volume (multiplies everything) and audio-vs-MIDI balance (overwrites the per-track levels); both kept
// across songs.
const volume = $("volume"), balance = $("balance");
const setVolume = (v) => { volume.value = v; if (current) { current.player.volume = v; current.player.applyMix(); } };
const setBalance = (v) => { balance.value = v; if (current) setLevels(current.tracks, current.player, v); };
volume.oninput = () => setVolume(Number(volume.value));
volume.ondblclick = () => setVolume(1);
balance.oninput = () => setBalance(Number(balance.value));
balance.ondblclick = () => setBalance(0.5);
// Original song on / off (kept across songs); off by default since the stems already add up to it.
$("master").onclick = () => {
  const on = $("master").classList.toggle("on");
  if (current) { current.player.master = on; current.player.applyMix(); }
};
// Transcribed or quantised notes (kept across songs); seeking to the current time reschedules the notes.
$("quantised").onclick = () => {
  const on = $("quantised").classList.toggle("on");
  if (!current) return;
  useVersion(current.tracks, on);
  current.player.seek(current.player.time());
};
$("upload").onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && e.target.tagName !== "INPUT") { e.preventDefault(); e.target.blur(); togglePlay(); }
});
poll();
setInterval(poll, 2000);
requestAnimationFrame(frame);
