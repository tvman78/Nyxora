"""Batch queue: ordered jobs, pause/resume, per-job cancel, progress + ETA events."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import pipeline
from .logs import get
from .separation.base import Cancelled, CancelToken
from .settings import JobSettings

log = get("jobs")

Listener = Callable[[dict], None]


@dataclass
class Job:
    source: str
    settings: JobSettings
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = "queued"   # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    eta: float | None = None
    started: float | None = None
    finished: float | None = None
    result: dict | None = None
    error: str | None = None
    error_code: str | None = None     # missing | unreadable | empty | memory | None (other)
    estimate: float | None = None     # seconds expected before the job started
    device: str | None = None         # cuda | mps | cpu
    paused_s: float = 0.0             # time spent paused while running (not counted in the ETA)
    paused_at: float | None = None
    cancel: CancelToken = field(default_factory=CancelToken, repr=False)

    @property
    def name(self) -> str:
        if self.settings.workflow == "mashup" and self.settings.mashup.beat:
            return f"{Path(self.source).name} × {Path(self.settings.mashup.beat).name}"
        return Path(self.source).name

    def to_dict(self) -> dict:
        return {
            "id": self.id, "source": self.source, "name": self.name, "state": self.state,
            "progress": round(self.progress, 4), "message": self.message,
            "paused": self.state == "running" and self.cancel.paused,
            "estimate": None if self.estimate is None else round(self.estimate, 1), "device": self.device,
            "error_code": self.error_code,
            "eta": None if self.eta is None else round(self.eta, 1),
            "elapsed": round((self.finished or time.time()) - self.started, 1) if self.started else 0.0,
            "settings": self.settings.to_dict(), "result": self.result, "error": self.error,
        }


class EtaEstimator:
    """Smoothed remaining-time estimate from progress fractions."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.rate: float | None = None
        self.last = (self.t0, 0.0)

    def update(self, frac: float) -> float | None:
        now = time.time()
        lt, lf = self.last
        if frac > lf and now > lt:
            inst = (frac - lf) / (now - lt)
            self.rate = inst if self.rate is None else 0.8 * self.rate + 0.2 * inst
            self.last = (now, frac)
        overall = frac / max(now - self.t0, 1e-6) if frac > 0 else None
        rate = min(r for r in (self.rate, overall) if r) if (self.rate or overall) else None
        if not rate or frac <= 0.01:
            return None
        return max(0.0, (1.0 - frac) / rate)


def _estimate(job: Job) -> tuple[float | None, str | None]:
    """Planned seconds and device for a job, or (None, None) if the file cannot be measured."""
    try:
        import soundfile as sf

        from .audio import probe
        from .estimate import estimate

        try:
            duration = sf.info(job.source).duration
        except Exception:
            duration = float(probe(Path(job.source)).get("duration") or 0)
        if duration <= 0:
            return None, None
        e = estimate(duration, job.settings)
        if job.settings.workflow == "mashup" and job.settings.mashup.beat:  # the second song is separated too
            other = float(probe(Path(job.settings.mashup.beat)).get("duration") or 0)
            if other > 0:
                e["seconds"] += estimate(other, job.settings)["seconds"]
        return e["seconds"], e["device"]
    except Exception:
        log.debug("estimate failed", exc_info=True)
        return None, None


class JobQueue:
    def __init__(self, runner: Callable = pipeline.run) -> None:
        self._jobs: list[Job] = []
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._paused = False
        self._listeners: list[Listener] = []
        self._runner = runner
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="nyxora-queue", daemon=True)
        self._thread.start()

    # ---- events -------------------------------------------------------
    def subscribe(self, fn: Listener) -> None:
        self._listeners.append(fn)

    def unsubscribe(self, fn: Listener) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _emit(self, kind: str, job: Job | None = None) -> None:
        event = {"type": kind, "paused": self._paused}
        if job:
            event["job"] = job.to_dict()
        for fn in list(self._listeners):
            try:
                fn(event)
            except Exception:
                log.debug("listener failed", exc_info=True)

    # ---- queue management --------------------------------------------
    def add(self, source: str, settings: JobSettings) -> Job:
        job = Job(source=str(source), settings=settings)
        with self._wake:
            self._jobs.append(job)
            self._wake.notify_all()
        self._emit("added", job)
        return job

    def list(self) -> list[dict]:
        with self._lock:
            return [j.to_dict() for j in self._jobs]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return next((j for j in self._jobs if j.id == job_id), None)

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.state not in ("queued", "running"):
            return False
        job.cancel.cancel()
        if job.state == "queued":
            job.state, job.message = "cancelled", "cancelled"
            self._emit("updated", job)
        return True

    def remove(self, job_id: str) -> bool:
        with self._lock:
            job = self.get(job_id)
            if not job or job.state == "running":
                return False
            self._jobs.remove(job)
        self._emit("removed", job)
        return True

    def clear_finished(self) -> int:
        with self._lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j.state in ("queued", "running")]
            n = before - len(self._jobs)
        self._emit("list")
        return n

    def reorder(self, order: list[str]) -> None:
        """Move the given job ids to the front in that order; others keep their relative order."""
        with self._lock:
            by_id = {j.id: j for j in self._jobs}
            front = [by_id[i] for i in order if i in by_id]
            rest = [j for j in self._jobs if j.id not in set(order)]
            self._jobs = front + rest
        self._emit("list")

    def move(self, job_id: str, delta: int) -> None:
        with self._lock:
            idx = next((i for i, j in enumerate(self._jobs) if j.id == job_id), None)
            if idx is None:
                return
            new = min(max(idx + delta, 0), len(self._jobs) - 1)
            self._jobs.insert(new, self._jobs.pop(idx))
        self._emit("list")

    def pause(self) -> None:
        """Pause the queue: no new job starts, and the running one holds at its next step boundary
        (between chunks / passes), keeping the work already done."""
        with self._lock:
            self._paused = True
            running = [j for j in self._jobs if j.state == "running"]
        for j in running:
            j.cancel.pause()
            j.paused_at = j.paused_at or time.time()
        self._emit("paused")
        for j in running:
            self._emit("updated", j)

    def resume(self) -> None:
        with self._wake:
            self._paused = False
            running = [j for j in self._jobs if j.state == "running"]
            for j in running:
                j.cancel.resume()
                if j.paused_at:
                    j.paused_s += time.time() - j.paused_at
                    j.paused_at = None
            self._wake.notify_all()
        self._emit("resumed")
        for j in running:
            self._emit("updated", j)

    @property
    def paused(self) -> bool:
        return self._paused

    def shutdown(self) -> None:
        with self._wake:
            self._stop = True
            for j in self._jobs:
                j.cancel.cancel()
            self._wake.notify_all()

    def wait_idle(self, timeout: float = 60.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if not any(j.state in ("queued", "running") for j in self._jobs):
                    return True
            time.sleep(0.05)
        return False

    # ---- worker ------------------------------------------------------
    def _next(self) -> Job | None:
        with self._wake:
            while not self._stop:
                if not self._paused:
                    job = next((j for j in self._jobs if j.state == "queued"), None)
                    if job:
                        job.state = "running"
                        return job
                self._wake.wait(timeout=0.5)
        return None

    def _loop(self) -> None:
        index = 0
        while True:
            job = self._next()
            if job is None:
                return
            index += 1
            job.started = time.time()
            job.estimate, job.device = _estimate(job)
            job.eta = job.estimate
            eta = EtaEstimator()
            last_emit = [0.0]

            def progress(frac: float, msg: str = "", job=job) -> None:
                job.progress = max(job.progress, min(frac, 1.0))
                job.message = msg or job.message
                measured = eta.update(job.progress)
                planned = None if job.estimate is None else max(job.estimate - (time.time() - job.started - job.paused_s), 0.0)
                if measured is None:
                    job.eta = planned
                elif planned is None:
                    job.eta = measured
                else:
                    # Trust the plan at the start, the measured rate as the job advances.
                    w = min(job.progress / 0.3, 1.0)
                    job.eta = w * measured + (1 - w) * planned
                now = time.time()
                if now - last_emit[0] > 0.2 or frac >= 1.0:
                    last_emit[0] = now
                    self._emit("updated", job)

            self._emit("updated", job)
            try:
                res = self._runner(job.source, job.settings, progress=progress, cancel=job.cancel, index=index)
                job.result = res.to_dict() if hasattr(res, "to_dict") else res
                job.state, job.progress, job.message, job.eta = "done", 1.0, "done", 0.0
            except Cancelled:
                job.state, job.message = "cancelled", "cancelled"
                log.info("job cancelled: %s", Path(job.source).name)
            except pipeline.JobError as exc:
                job.state, job.error, job.error_code, job.message = "failed", str(exc), exc.code, "failed"
                log.warning("job failed: %s: %s", job.source, exc)
            except MemoryError:
                job.state, job.error_code, job.message = "failed", "memory", "failed"
                job.error = "Not enough memory for this file. Close other programs or choose the Fast quality."
                log.error("job failed (memory): %s", job.source)
            except Exception as exc:
                job.state, job.error = "failed", f"{type(exc).__name__}: {exc}"
                job.message = "failed"
                log.error("job failed: %s\n%s", job.source, traceback.format_exc())
            finally:
                job.finished = time.time()
                self._emit("updated", job)
