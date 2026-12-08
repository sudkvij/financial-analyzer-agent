"""
HTTP service.

    POST /analyses            {"ticker": "AAPL"}  -> 202 {"job_id", "status_url"}
    GET  /analyses/{job_id}                       -> job status and, when done, the report
    GET  /healthz                                 -> liveness (no auth)

An analysis takes 30s or more, so it runs as a background task and clients poll
for the result. Requests need an X-API-Key header matching one of API_KEYS
(auth is disabled only when API_KEYS is empty, which config forbids in prod).

Run locally:  uvicorn financial_analyzer.api:app --reload
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, field_validator

from . import DISCLAIMER, __version__
from .config import Settings, get_settings
from .jobs import InMemoryJobStore, JobStatus, JobStore
from .logging_setup import configure_logging, job_id_var
from .pipeline import AnalysisError, run_analysis
from .validation import InvalidTickerError, normalize_ticker

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()  # fails fast if required secrets are missing
    configure_logging(settings.log_level, json_output=settings.log_json)
    app.state.settings = settings
    app.state.store = InMemoryJobStore(ttl_s=settings.job_ttl_s)
    app.state.semaphore = asyncio.Semaphore(settings.max_concurrency)
    app.state.tasks = set()
    if not settings.api_key_set:
        log.warning("API_KEYS is empty: authentication is DISABLED (allowed outside prod only)")
    log.info(
        "Service started",
        extra={"version": __version__, "environment": settings.environment,
               "model": settings.llm_model, "evaluator": settings.enable_evaluator},
    )
    yield
    # Graceful shutdown: cancel in-flight analyses.
    tasks: set[asyncio.Task] = app.state.tasks
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    log.info("Service stopped", extra={"cancelled_jobs": len(tasks)})


app = FastAPI(title="Financial Health Analyzer", version=__version__, lifespan=lifespan)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> JobStore:
    return request.app.state.store


def require_api_key(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    allowed = settings.api_key_set
    if not allowed:
        return
    if not x_api_key or not any(secrets.compare_digest(x_api_key, k) for k in allowed):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class AnalysisRequest(BaseModel):
    ticker: str

    @field_validator("ticker")
    @classmethod
    def _valid_ticker(cls, value: str) -> str:
        try:
            return normalize_ticker(value)
        except InvalidTickerError as exc:
            raise ValueError(str(exc)) from exc


class JobAccepted(BaseModel):
    job_id: str
    status: str
    status_url: str


# ---------------------------------------------------------------------------
# Background execution
# ---------------------------------------------------------------------------


async def _execute_job(app: FastAPI, job_id: str, ticker: str) -> None:
    store: JobStore = app.state.store
    job_id_var.set(job_id)  # tasks copy the context, so this is per-job
    async with app.state.semaphore:
        await store.update(job_id, status=JobStatus.running)
        try:
            result = await run_analysis(ticker, settings=app.state.settings)
        except (InvalidTickerError, AnalysisError) as exc:
            await store.update(job_id, status=JobStatus.failed, error=str(exc))
        except asyncio.CancelledError:
            await store.update(job_id, status=JobStatus.failed, error="Service shutting down.")
            raise
        except Exception:
            log.exception("Unexpected job failure")
            await store.update(job_id, status=JobStatus.failed, error="Internal error.")
        else:
            await store.update(job_id, status=JobStatus.succeeded, result=result.to_dict())


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/healthz", include_in_schema=False)
async def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.post(
    "/analyses",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAccepted,
    dependencies=[Depends(require_api_key)],
)
async def create_analysis(
    body: AnalysisRequest,
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_app_settings)],
    store: Annotated[JobStore, Depends(get_store)],
) -> JobAccepted:
    if await store.count_active() >= settings.max_pending_jobs:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many analyses in progress; retry later.",
            headers={"Retry-After": "30"},
        )
    job = await store.create(body.ticker)
    task = asyncio.create_task(_execute_job(request.app, job.id, body.ticker))
    tasks: set = request.app.state.tasks
    tasks.add(task)  # keep a reference so the task isn't garbage-collected
    task.add_done_callback(tasks.discard)

    url = str(request.url_for("get_analysis", job_id=job.id))
    response.headers["Location"] = url
    log.info("Job queued", extra={"job_id": job.id, "ticker": body.ticker})
    return JobAccepted(job_id=job.id, status=job.status.value, status_url=url)


@app.get("/analyses/{job_id}", dependencies=[Depends(require_api_key)])
async def get_analysis(
    job_id: str, store: Annotated[JobStore, Depends(get_store)]
) -> dict:
    job = await store.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found (or expired).")
    return {**job.to_dict(), "disclaimer": DISCLAIMER}
