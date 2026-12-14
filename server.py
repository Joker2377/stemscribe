"""Web UI backend: upload a song, run the pipeline in one background worker, serve results.

Runs with the same plain Python as run.py (stdlib only).  Usage: python server.py [port]
Open http://localhost:8000 .  Uploads go to work/uploads/; progress = which stage outputs exist.
The same queue is driven by mcp_server.py over this HTTP API.
"""
import contextlib
import json
import mimetypes
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import run

ROOT = Path(__file__).parent
WEB = ROOT / "web"
UPLOADS = run.WORK / "uploads"
SEP = "bs_roformer_sw"
LOG_LINES = 30

# song_id -> {"status": queued|running|failed, "stage": str, "log": [str], "proc": Popen while running, "cancel": bool}
# insertion order = queue order (re-queued songs are popped and re-added at the end)
jobs: dict[str, dict] = {}
job_queue: queue.Queue = queue.Queue()


def worker() -> None:
    """Run queued songs through run.py one at a time (one GPU job at a time), tracking the current stage."""
    while True:
        sid, path = job_queue.get()
        job = jobs.get(sid)
        if job is None or job["status"] != "queued":  # cancelled while waiting, or a stale duplicate entry
            continue
        job["status"] = "running"
        proc = job["proc"] = subprocess.Popen([sys.executable, str(ROOT / "run.py"), str(path)], cwd=ROOT,
                                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, encoding="utf-8", errors="replace", start_new_session=True,
                                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        for line in proc.stdout:
            job["log"] = (job["log"] + [line.rstrip()])[-LOG_LINES:]
            if line.startswith("[") and line.rstrip().endswith("running"):
                job["stage"] = line[1:line.index("]")]
        if proc.wait() == 0 or job.get("cancel"):
            del jobs[sid]  # finished (or cancelled) songs are described by their files alone
        else:
            job["status"] = "failed"
        if job.get("remove"):
            delete_song_files(sid)  # removed while running: its files could only go once run.py let go of them


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill run.py and the stage script it started (that child is what holds the GPU)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        with contextlib.suppress(ProcessLookupError):  # it may have exited on its own just now
            os.killpg(proc.pid, signal.SIGTERM)  # worker starts run.py in its own session = process group


def cancel_job(sid: str) -> str:
    """Drop a queued song or kill a running one; returns what happened (not_queued / removed / killed)."""
    job = jobs.get(sid)
    if job is None or job["status"] not in ("queued", "running"):
        return "not_queued"
    if job["status"] == "queued":
        del jobs[sid]  # the worker skips its queue entry
        return "removed"
    job["cancel"] = True  # worker deletes the job once the process exits
    # ponytail: no lock; in the microseconds between "running" and Popen there is no proc yet and the kill is missed
    if proc := job.get("proc"):
        kill_tree(proc)
    return "killed"


def song_input(sid: str) -> Path | None:
    """Input audio path recorded in work/<id>/manifest.json, or None when there is no such song."""
    manifest = run.WORK / sid / "manifest.json"
    if not is_song_id(sid) or not manifest.exists():
        return None
    return Path(json.loads(manifest.read_text())["input"]["path"])


def is_song_id(sid: str) -> bool:
    """Whether sid names one folder directly under work/ (no separators or '..' from the client)."""
    return bool(sid) and sid not in (".", "..", "uploads") and Path(sid).name == sid and "\\" not in sid


def delete_song_files(sid: str) -> None:
    """Delete work/<id>/ and, if it was uploaded through the UI, its copy in work/uploads/ (other inputs are the user's)."""
    src = song_input(sid)
    if src is not None and src.is_relative_to(UPLOADS.resolve()):
        src.unlink(missing_ok=True)
    shutil.rmtree(run.WORK / sid, ignore_errors=True)
    jobs.pop(sid, None)


def remove_song(sid: str) -> str:
    """Take a song off the list in any state: stop it if queued / running, then delete its files.
    Returns removed, removing (files go once the killed process exits) or not_found."""
    if song_input(sid) is None:
        return "not_found"
    job = jobs.get(sid)
    if job is not None and job["status"] == "running":
        job["remove"] = True  # the worker deletes the files after run.py exits
        cancel_job(sid)
        return "removing"
    delete_song_files(sid)  # a queued job is dropped here too, and the worker skips its queue entry
    return "removed"


def retry_song(sid: str) -> str:
    """Queue a failed / unfinished song again; run.py skips the stages whose outputs already exist.
    Returns queued, busy (already queued or running), done (nothing to redo) or not_found."""
    src = song_input(sid)
    if src is None or not src.is_file():
        return "not_found"
    status = song_status(sid)
    if status in ("queued", "running"):
        return "busy"
    if status == "done":
        return "done"
    queue_song(sid, src)
    return "queued"


def queue_song(sid: str, path: Path) -> None:
    """Put a song at the end of the queue (a stale failed entry is dropped first, so order = queue order)."""
    jobs.pop(sid, None)
    jobs[sid] = {"status": "queued", "stage": "", "log": []}
    job_queue.put((sid, path))


def queue_position(sid: str) -> int | None:
    """1-based place among waiting songs (the running one not counted); None if not waiting."""
    waiting = [k for k, j in jobs.items() if j["status"] == "queued"]
    return waiting.index(sid) + 1 if sid in waiting else None


def song_status(sid: str) -> str:
    """queued / running / failed while the server tracks the song, else done (song.mid exists) or incomplete."""
    if job := jobs.get(sid):
        return job["status"]
    return "done" if (run.WORK / sid / "02_midi" / run.final_variant(SEP) / "song.mid").exists() else "incomplete"


def song_info(work: Path) -> dict:
    """Name, status, finished stages and track list of one work/<id>/ folder."""
    sid = work.name
    manifest = json.loads((work / "manifest.json").read_text())
    src = Path(manifest["input"]["path"])
    done = [stage for stage, *_, marker in run.stages(src, work, SEP) if (work / marker).exists()]
    midi_dir = work / "02_midi" / run.final_variant(SEP)
    job = jobs.get(sid)
    finished = (midi_dir / "song.mid").exists()
    tracks = sorted(p.stem for p in midi_dir.glob("*.json")) if finished else []
    return {
        "id": sid,
        "name": f"{src.parent.name}/{src.name}" if src.stem == "mix" else src.name,
        "status": song_status(sid),
        "stage": job["stage"] if job else "",
        "position": queue_position(sid),
        "log": job["log"] if job else [],
        "stages": [s[0] for s in run.stages(src, work, SEP)],
        "done": done,
        "variant": run.final_variant(SEP),
        "tracks": tracks,
        "stems": track_stems(work, tracks),
    }


def stem_name(track: str) -> str:
    """Separated stem a MIDI track was transcribed from (guitar_1 / guitar_2 share the guitar stem, every other_<instrument> the other stem)."""
    return next((s for s in ("guitar", "other") if track.startswith(s)), track)


def track_stems(work: Path, tracks: list[str]) -> dict[str, str]:
    """track -> stem wav path relative to work/<id>/, for tracks whose stem exists."""
    rels = {t: f"01_stems/{SEP}_dry/{stem_name(t)}.wav" for t in tracks}
    return {t: rel for t, rel in rels.items() if (work / rel).is_file()}


def web_audio(wav: Path) -> Path:
    """Opus copy of a wav next to it (a 90 MB float wav is ~4 MB), encoded on first request and cached."""
    out = wav.with_suffix(".web.ogg")
    if not out.exists() or out.stat().st_mtime < wav.stat().st_mtime:
        tmp = out.with_suffix(f".{threading.get_ident()}.tmp")  # per-thread name: concurrent requests don't clash
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "libopus", "-b:a", "128k", "-f", "ogg", str(tmp)],
                       check=True)
        os.replace(tmp, out)
    return out


def is_eval_song(work: Path) -> bool:
    """Whether a work folder is a Slakh evaluation cache (input under dataset/), not a user's song."""
    src = Path(json.loads((work / "manifest.json").read_text())["input"]["path"])
    return src.is_relative_to(ROOT / "dataset")


def list_songs() -> list[dict]:
    """Every user song folder under work/ (with a manifest, not an eval cache), newest first; [] before work/ exists."""
    if not run.WORK.is_dir():
        return []  # fresh clone: work/ is git-ignored and only made by the first upload
    dirs = [d for d in run.WORK.iterdir() if (d / "manifest.json").exists() and not is_eval_song(d)]
    dirs.sort(key=lambda d: (d / "manifest.json").stat().st_mtime, reverse=True)
    return [song_info(d) for d in dirs]


def enqueue_upload(name: str, data: bytes) -> str:
    """Save an uploaded file, queue it unless it is already queued/running; return its song id."""
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / Path(name).name  # basename only: no path tricks from the client
    path.write_bytes(data)
    sid = run.song_id(path)
    if jobs.get(sid, {}).get("status") not in ("queued", "running"):
        (run.WORK / sid).mkdir(parents=True, exist_ok=True)
        run.update_manifest(run.WORK / sid, "input", {"path": str(path.resolve()), "song_id": sid})
        queue_song(sid, path)
    return sid


def safe_path(base: Path, rel: str) -> Path | None:
    """base/rel if it stays inside base and is a file, else None."""
    p = (base / unquote(rel)).resolve()
    return p if p.is_relative_to(base.resolve()) and p.is_file() else None


class Handler(BaseHTTPRequestHandler):
    """Routes: / and /web/* static, /api/songs, PUT /api/upload?name=, DELETE /api/jobs/<id> (cancel),
    PUT /api/songs/<id>/retry, DELETE /api/songs/<id> (remove + delete files), /files/<id>/<path>,
    /audio/<id>/<path>.wav (same file as compressed Opus)."""

    def do_GET(self) -> None:
        """Serve the UI, the song list, or a file from work/."""
        path = urlparse(self.path).path
        if path == "/":
            self.send_file(WEB / "index.html")
        elif path.startswith("/web/"):
            self.send_file(safe_path(WEB, path[5:]))
        elif path == "/api/songs":
            self.send_json(list_songs())
        elif path.startswith("/files/"):
            self.send_file(safe_path(run.WORK, path[7:]))
        elif path.startswith("/audio/") and path.endswith(".wav"):
            wav = safe_path(run.WORK, path[7:])
            self.send_file(wav and web_audio(wav))
        else:
            self.send_error(404)

    def do_PUT(self) -> None:
        """Accept a raw file body as an upload (no multipart parsing needed), or re-queue a failed song."""
        url = urlparse(self.path)
        if url.path.startswith("/api/songs/") and url.path.endswith("/retry"):
            return self.send_json({"result": retry_song(unquote(url.path[len("/api/songs/"):-len("/retry")]))})
        name = parse_qs(url.query).get("name", [""])[0]
        if url.path != "/api/upload" or not name:
            return self.send_error(400)
        data = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_json({"id": enqueue_upload(name, data)})

    def do_DELETE(self) -> None:
        """Cancel a queued or running song, or remove a song entirely
        (DELETE, not POST: a cross-site page can't send it without CORS)."""
        path = urlparse(self.path).path
        if path.startswith("/api/jobs/"):
            return self.send_json({"result": cancel_job(path[len("/api/jobs/"):])})
        if path.startswith("/api/songs/"):
            return self.send_json({"result": remove_song(unquote(path[len("/api/songs/"):]))})
        self.send_error(404)

    def send_json(self, obj) -> None:
        """Write obj as a JSON response."""
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path | None) -> None:
        """Stream a file (404 when missing or outside the allowed folder)."""
        if path is None or not path.is_file():
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                self.wfile.write(chunk)

    def log_message(self, *args) -> None:
        """Silence per-request logging (the UI polls every 2 s)."""


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    threading.Thread(target=worker, daemon=True).start()
    print(f"http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
