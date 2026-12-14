# stemscribe

Turn a song into multitrack MIDI (lead / backing vocals, bass, drums, piano, two guitars, and one track per other instrument) and play it back in the browser next to the original.

![Workflow](assets/workflow.svg)

Personal, non-commercial use: the MuScriptor, BS-Roformer-SW and [SheetSage2-Refined](https://github.com/anime-song/SheetSage2-Refined) (beats and bar lines) weights are CC BY-NC. [Dettato](https://github.com/kobimusic/dettato) (all notes but the bass and toms, and the bass note ends) is Apache-2.0.

## Setup

**With Claude Code:** clone the repo, open Claude Code in it, and paste:

```
Set up this repo by following the README Setup section: check python 3.11, uv, ffmpeg and an NVIDIA GPU are available (tell me what's missing), create every venv in envs/ from requirements/, download the guitar splitter weights, then run the tests and confirm the stemscribe MCP server connects.
```

**By hand:** you need Python 3.11, [uv](https://docs.astral.sh/uv/), `ffmpeg` on the PATH, and an NVIDIA GPU.

Each stage runs in its own venv under `envs/`. Create one per file in `requirements/`:

```
for name in sheetsage separator muscriptor dettato tools; do
  uv venv envs/$name --python 3.11
  uv pip install --python envs/$name/Scripts/python.exe -r requirements/$name.txt \
      --extra-index-url https://download.pytorch.org/whl/cu128
done
```

On Linux or macOS, use `envs/$name/bin/python`. On Windows, set `PYTHONIOENCODING=utf-8`.

Model weights download to `envs/models/` the first time they are used. The two-guitar splitter is the exception: it is trained locally (see below). Download the trained weights from the [weights-v1 release](https://github.com/Joker2377/stemscribe/releases/tag/weights-v1):

```
curl -L --create-dirs -o envs/models/guitar_split_run5_gap/best.pt https://github.com/Joker2377/stemscribe/releases/download/weights-v1/guitar_split_run5_gap.pt
```

## Use it

**Web UI** (recommended)

```
python server.py            # open http://localhost:8000
```

1. Click **上傳歌曲** and pick an audio file. Progress shows in the left list; a 4-minute song takes a few minutes.
2. Click the finished song. Each track gets its own lane.
3. **Space** plays or pauses. Click the roll to jump. Scroll to move, and Ctrl+scroll to zoom.
4. Use the sliders for overall volume, the balance between the original and the MIDI, and per-track volume. **M** mutes a track and **S** solos it.
5. **量化** switches what you see and hear between the notes as transcribed and the quantised version.
6. Download `song.mid`, or **量化版** (`song_quantised.mid`): the same notes moved halfway to the beat grid. **8-bit** (`instrumental_8bit.wav`) is the song without its singers, played with the sounds of an NES.

**Command line**

```
python run.py song.mp3
```

The result is `work/<song_id>/02_midi/bs_roformer_sw_dry_duo_refined_modelassign/song.mid`. Steps that already finished are skipped on re-runs. To redo some of them, pass `--force transcribe,merge`; the stages after them are not redone unless you name them too (the 8-bit version is `chiptune`).

**From Claude Code (MCP)**

`.mcp.json` registers `mcp_server.py` (tools venv). The MCP tools share `server.py`'s queue with the web UI and start `server.py` in the background if it isn't running (it keeps running after Claude Code exits; log in `work/server.log`). Claude can then `transcribe` a file, check `list_songs` / `song_status` (current stage, queue position), `cancel`, get a `summary`, and read notes with `get_notes` (one track, a time window).

## Layout

```
run.py, server.py   entry points: command line / web UI
mcp_server.py       MCP tools for Claude Code
pipeline/           one script per stage (run by run.py, each in its venv) + their self-checks
training/           two-guitar splitter training
web/                browser UI (plain JS modules, no build)
work/<song_id>/     all outputs (git-ignored)
```

## Development

- Tests live in `tests/`. Run `envs/tools/Scripts/python.exe -m pytest`; the training test needs torch, so run it with `envs/separator/Scripts/python.exe -m pytest` (it is skipped elsewhere).
- Lint: `envs/tools/Scripts/ruff.exe check .` (config in `pyproject.toml`). CI runs lint and tests on every push.
- Two-guitar splitter: `training/fetch_slakh_full.py` downloads Slakh2100 to `dataset/slakh_flac/`. Then train with `envs/separator/Scripts/python.exe training/train_guitar_split.py 10`.
