"""Start, inspect and approve runs. The CLI and the API are thin layers over this."""

import sqlite3
import threading
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import Settings
from .graph import build_graph
from .providers import chat_model, embedding_model
from .tracing import Tracer

MAX_CHARS = 30_000


class RunNotFound(Exception):
    pass


class RunConflict(Exception):
    pass


class RunFailed(Exception):
    def __init__(self, thread_id: str, cause: Exception):
        # Other errors can quote model input, which means CV text, so only name them.
        safe = isinstance(cause, ConnectionError) or type(cause).__name__ == "ResponseError"
        detail = f": {cause}" if safe else ""
        super().__init__(f"run {thread_id} failed: {type(cause).__name__}{detail}")
        self.thread_id = thread_id
        self.cause_name = type(cause).__name__


class Service:
    def __init__(self, settings: Settings | None = None, model=None, embeddings=None):
        settings = settings or Settings()
        settings.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        database = settings.data_dir / "checkpoints.db"
        connection = sqlite3.connect(database, check_same_thread=False)
        database.chmod(0o600)  # it holds full CV text
        self._connection = connection
        # Guard against two requests acting on one run (single process only).
        self._lock = threading.Lock()
        self._resuming: set[str] = set()
        self.tracer = Tracer(settings.data_dir / "traces")
        self.graph = build_graph(
            model or chat_model(settings),
            embeddings if model else embedding_model(settings),
            self.tracer,
            SqliteSaver(connection),
            use_judge=settings.llm_judge,
        )

    def close(self) -> None:
        self._connection.close()

    def start(self, job_text: str, cv_text: str) -> dict:
        for name, text in (("job posting", job_text), ("CV", cv_text)):
            if not text.strip():
                raise ValueError(f"{name} is empty")
            if len(text) > MAX_CHARS:
                raise ValueError(f"{name} is longer than {MAX_CHARS} characters")
        thread_id = uuid.uuid4().hex
        return self._advance(thread_id, {"job_text": job_text, "cv_text": cv_text})

    def resume(self, thread_id: str) -> dict:
        """Continue a run that failed part way, from its last checkpoint."""
        with self._lock:  # held only to claim the run, not during the model calls
            view = self.get(thread_id)
            if view["status"] != "incomplete" or thread_id in self._resuming:
                raise RunConflict(f"run is {view['status']}, nothing to resume")
            self._resuming.add(thread_id)
        try:
            return self._advance(thread_id, None)
        finally:
            self._resuming.discard(thread_id)

    def _advance(self, thread_id: str, graph_input) -> dict:
        try:
            self.graph.invoke(graph_input, _config(thread_id))
        except Exception as error:
            raise RunFailed(thread_id, error) from error
        return self.get(thread_id)

    def get(self, thread_id: str) -> dict:
        snapshot = self.graph.get_state(_config(thread_id))
        values = snapshot.values
        if not values:
            raise RunNotFound(thread_id)
        if "report" in values:
            status = "completed" if values["approved"] else "rejected"
        elif "approve" in snapshot.next:
            status = "awaiting_approval"
        else:
            status = "incomplete"
        keys = ("requirements", "matches", "suggestions", "rejected")
        view = {"thread_id": thread_id, "status": status}
        view.update({key: values.get(key, []) for key in keys})
        view["report"] = values.get("report", "")
        return view

    def decide(self, thread_id: str, approved: bool, accepted_ids: list[int]) -> dict:
        """The human step. The reviewer can pick suggestions but cannot inject text."""
        with self._lock:
            view = self.get(thread_id)
            if view["status"] != "awaiting_approval":
                raise RunConflict(f"run is {view['status']}, not awaiting approval")
            unknown = set(accepted_ids) - {s["id"] for s in view["suggestions"]}
            if unknown:
                raise ValueError(f"unknown suggestion ids: {sorted(unknown)}")
            answer = {"approved": approved, "accepted_ids": sorted(set(accepted_ids))}
            self.tracer.event(thread_id, "human_decision", **answer)
            return self._advance(thread_id, Command(resume=answer))


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}
