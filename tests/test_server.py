import json
import tempfile
from pathlib import Path

import server


def test_queue_position_and_cancel_queued():
    server.jobs.clear()
    server.jobs.update({
        "run": {"status": "running", "stage": "prep", "log": []},
        "q1": {"status": "queued", "stage": "", "log": []},
        "q2": {"status": "queued", "stage": "", "log": []},
        "bad": {"status": "failed", "stage": "", "log": []},
    })
    assert [server.queue_position(s) for s in ("run", "q1", "q2", "bad")] == [None, 1, 2, None]
    assert server.cancel_job("q1") == "removed"
    assert server.queue_position("q2") == 1
    assert server.cancel_job("bad") == "not_queued" and server.cancel_job("nope") == "not_queued"
    server.jobs.clear()


def test_track_stems_maps_guitars_to_shared_stem():
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        stems = work / "01_stems" / f"{server.SEP}_dry"
        stems.mkdir(parents=True)
        for name in ("guitar", "bass", "other"):
            (stems / f"{name}.wav").touch()
        got = server.track_stems(work, ["guitar_1", "guitar_2", "bass", "piano", "other_flute"])
    shared = {"guitar_1": "guitar", "guitar_2": "guitar", "bass": "bass", "other_flute": "other"}
    assert got == {t: f"01_stems/{server.SEP}_dry/{s}.wav" for t, s in shared.items()}


def make_song(work_root: Path, sid: str, src: Path) -> Path:
    """A work/<sid>/ folder whose manifest points at src (src itself is created too)."""
    src.parent.mkdir(parents=True, exist_ok=True)
    src.touch()
    work = work_root / sid
    work.mkdir(parents=True)
    (work / "manifest.json").write_text(json.dumps({"input": {"path": str(src.resolve()), "song_id": sid}}))
    return work


def with_temp_work(test) -> None:
    """Run test(root) with run.WORK / server.UPLOADS pointed at a temp folder and an empty job table."""
    old = server.run.WORK, server.UPLOADS
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        server.run.WORK, server.UPLOADS = root, root / "uploads"
        server.jobs.clear()
        try:
            test(root)
        finally:
            server.run.WORK, server.UPLOADS = old
            server.jobs.clear()
            while not server.job_queue.empty():
                server.job_queue.get()


def test_remove_song_deletes_upload_but_not_outside_input():
    def check(root: Path) -> None:
        up = make_song(root, "up", root / "uploads" / "a.wav")
        mine = make_song(root, "mine", root / "elsewhere" / "b.wav")
        server.jobs["up"] = {"status": "failed", "stage": "", "log": []}
        assert server.remove_song("up") == "removed"
        assert not up.exists() and not (root / "uploads" / "a.wav").exists() and "up" not in server.jobs
        assert server.remove_song("mine") == "removed"
        assert not mine.exists() and (root / "elsewhere" / "b.wav").exists()  # the user's own file is kept
        assert server.remove_song("mine") == "not_found"
        assert server.remove_song("..") == "not_found" and server.remove_song("uploads") == "not_found"
    with_temp_work(check)


def test_retry_song_requeues_failed_only():
    def check(root: Path) -> None:
        make_song(root, "bad", root / "uploads" / "a.wav")
        server.jobs["bad"] = {"status": "failed", "stage": "x", "log": ["boom"]}
        assert server.retry_song("bad") == "queued"
        assert server.jobs["bad"]["status"] == "queued" and server.job_queue.get_nowait()[0] == "bad"
        assert server.retry_song("bad") == "busy"
        server.jobs.clear()  # e.g. the server restarted: no job, no song.mid -> incomplete, can retry
        assert server.retry_song("bad") == "queued"
        assert server.retry_song("nope") == "not_found"
    with_temp_work(check)


def test_list_songs_without_work_folder():
    old = server.run.WORK
    server.run.WORK = Path(tempfile.gettempdir()) / "music_decompose_no_such_work_dir"
    try:
        assert server.list_songs() == []
    finally:
        server.run.WORK = old
