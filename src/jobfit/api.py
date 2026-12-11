"""Small HTTP API. No authentication: meant for localhost only."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .service import MAX_CHARS, RunConflict, RunFailed, RunNotFound, Service


class RunRequest(BaseModel):
    job_text: str = Field(min_length=1, max_length=MAX_CHARS)
    cv_text: str = Field(min_length=1, max_length=MAX_CHARS)


class Decision(BaseModel):
    approved: bool
    accepted_ids: list[int] = Field(default_factory=list)


def create_app(service: Service | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    service = service or Service()
    app = FastAPI(title="jobfit-agent")

    def error(status: int):
        def handler(_: Request, exc: Exception):
            return JSONResponse({"detail": str(exc)}, status_code=status)

        return handler

    app.add_exception_handler(RunConflict, error(409))
    app.add_exception_handler(ValueError, error(422))

    @app.exception_handler(RunNotFound)
    def not_found(_: Request, exc: RunNotFound):
        return JSONResponse({"detail": "run not found"}, status_code=404)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.exception_handler(RunFailed)
    def failed(_: Request, exc: RunFailed):
        logging.getLogger("jobfit").error("%s", exc)
        detail = f"model call failed ({exc.cause_name}); see server log, then resume the run"
        return JSONResponse({"detail": detail, "thread_id": exc.thread_id}, status_code=502)

    # Plain `def`: FastAPI runs these in a thread pool, so slow model calls do not block.
    @app.post("/runs", status_code=201)
    def start(request: RunRequest):
        return service.start(request.job_text, request.cv_text)

    @app.get("/runs/{thread_id}")
    def get(thread_id: str):
        return service.get(thread_id)

    @app.post("/runs/{thread_id}/resume")
    def resume(thread_id: str):
        return service.resume(thread_id)

    @app.post("/runs/{thread_id}/decision")
    def decide(thread_id: str, decision: Decision):
        return service.decide(thread_id, decision.approved, decision.accepted_ids)

    return app
