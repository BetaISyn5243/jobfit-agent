"""One JSON line per event, per run. No CV or posting text is written to traces."""

import json
import logging
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger("jobfit")


class Tracer:
    def __init__(self, directory: Path):
        self.directory = directory

    def event(self, thread_id: str, kind: str, **fields) -> None:
        record = {"ts": datetime.now(UTC).isoformat(), "thread_id": thread_id, "event": kind}
        record.update(fields)
        line = json.dumps(record, default=str)
        log.info(line)
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"{thread_id}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    @contextmanager
    def span(self, thread_id: str, kind: str, **fields):
        start = time.perf_counter()
        extra: dict = {}
        try:
            yield extra
        except Exception as error:
            extra["error"] = type(error).__name__
            raise
        finally:
            elapsed = round((time.perf_counter() - start) * 1000)
            self.event(thread_id, kind, ms=elapsed, **fields, **extra)
