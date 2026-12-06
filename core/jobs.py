"""Einfacher Hintergrund-Job-Runner.

Jeder lange Lauf (Import, Bewertung, Captioning, Export) läuft in einem
Daemon-Thread. Der Runner verwaltet pro Jobart einen aktiven Job,
bietet Abbrechen (Cooperative Cancellation) und Fortstandsabfrage.
Resume erfolgt fachlich über die DB (bereits verarbeitete Bilder werden
übersprungen), nicht durch diesen Runner.
"""

from __future__ import annotations

import logging
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .project import Project

log = logging.getLogger(__name__)


@dataclass
class JobInfo:
    kind: str
    thread: threading.Thread
    cancel: threading.Event
    db_job_id: int
    result: Any = None
    error: Optional[str] = None
    finished: threading.Event = field(default_factory=threading.Event)


class JobRunner:
    """Verwaltet Hintergrundjobs (max. einer pro ``kind`` gleichzeitig)."""

    def __init__(
        self,
        project_provider: Optional[Callable[[], Optional[Project]]] = None,
    ) -> None:
        # project_provider liefert das aktuell geladene Projekt (oder None);
        # alternativ kann set_project() direkt verwendet werden.
        self._project_provider = project_provider
        self._current_project: Optional[Project] = None
        self._jobs: dict[str, JobInfo] = {}
        self._lock = threading.Lock()

    def set_project(self, project: Optional[Project]) -> None:
        """Setzt das aktuell geladene Projekt (für Job-Statusabfragen)."""
        self._current_project = project

    def current_project(self) -> Optional[Project]:
        return self._current_project

    def _get_project(self) -> Optional[Project]:
        if self._project_provider is not None:
            return self._project_provider()
        return self._current_project

    def active(self, kind: str) -> bool:
        job = self._jobs.get(kind)
        return job is not None and not job.finished.is_set()

    def cancel(self, kind: str) -> bool:
        job = self._jobs.get(kind)
        if job and not job.finished.is_set():
            job.cancel.set()
            return True
        return False

    def status_text(self, kind: str) -> str:
        job = self._jobs.get(kind)
        if job is None:
            return "Kein Job aktiv."
        if job.finished.is_set():
            if job.error:
                return f"Fehler: {job.error}"
            return f"Fertig. {job.result or ''}"
        project = self._get_project()
        if project is not None:
            row = project.conn.execute(
                "SELECT done, total, message FROM jobs WHERE id = ?",
                (job.db_job_id,),
            ).fetchone()
            if row:
                return f"{row['done']}/{row['total']} – {row['message'] or 'läuft …'}"
        return "läuft …"

    def start(
        self,
        kind: str,
        fn: Callable[..., Any],
        *args: Any,
        total: int = 0,
        **kwargs: Any,
    ) -> tuple[bool, str]:
        """Startet ``fn`` im Hintergrund. Gibt (ok, meldung) zurück.

        ``fn`` erhält als erstes Argument das Projekt und als letztes
        ein ``cancel_flag``-Callable (``lambda: threading.Event().is_set()``).
        """
        with self._lock:
            if self.active(kind):
                return False, "Es läuft bereits ein Job dieser Art."
            project = self._get_project()
            db_job_id = (
                project.start_job(kind, total) if project else -1
            )
            cancel = threading.Event()

            def wrapper() -> None:
                job = self._jobs[kind]
                try:
                    job.result = fn(*args, cancel_flag=cancel.is_set, **kwargs)
                    if project is not None and db_job_id >= 0:
                        project.finish_job(
                            db_job_id, "done", str(job.result or "")
                        )
                except Exception as exc:  # noqa: BLE001
                    job.error = f"{type(exc).__name__}: {exc}"
                    log.error("Job %s fehlgeschlagen:\n%s", kind,
                              traceback.format_exc())
                    if project is not None and db_job_id >= 0:
                        project.finish_job(db_job_id, "error", job.error)
                finally:
                    job.finished.set()

            thread = threading.Thread(
                target=wrapper, name=f"job-{kind}", daemon=True
            )
            self._jobs[kind] = JobInfo(
                kind=kind, thread=thread, cancel=cancel,
                db_job_id=db_job_id,
            )
            thread.start()
            return True, f"Job '{kind}' gestartet."