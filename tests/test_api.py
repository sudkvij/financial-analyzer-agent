import asyncio
import time
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from financial_analyzer import api, pipeline

AUTH = {"X-API-Key": "k1"}


async def _fake_run(ticker, settings=None, stream=False):
    await asyncio.sleep(0.02)
    if ticker == "BAD":
        raise pipeline.AnalysisError("No data for BAD.")
    return pipeline.AnalysisResult(ticker=ticker, report="Great company", elapsed_s=0.02)


@pytest.fixture
def client():
    with mock.patch.object(api, "run_analysis", side_effect=_fake_run), TestClient(api.app) as c:
        yield c


def _wait(client, job_id, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/analyses/{job_id}", headers=AUTH).json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def test_healthz_needs_no_auth(client):
    assert client.get("/healthz").json()["status"] == "ok"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_auth_required(client, headers):
    assert client.post("/analyses", json={"ticker": "AAPL"}, headers=headers).status_code == 401


def test_invalid_ticker_is_422(client):
    assert client.post("/analyses", json={"ticker": "drop table"}, headers=AUTH).status_code == 422


def test_job_succeeds(client):
    resp = client.post("/analyses", json={"ticker": "aapl"}, headers={"X-API-Key": "k2"})
    assert resp.status_code == 202
    body = resp.json()
    assert resp.headers["location"].endswith(body["job_id"])
    job = _wait(client, body["job_id"])
    assert job["status"] == "succeeded"
    assert job["result"]["ticker"] == "AAPL" and job["result"]["report"] == "Great company"
    assert "not investment advice" in job["disclaimer"]


def test_job_failure_is_reported(client):
    job_id = client.post("/analyses", json={"ticker": "BAD"}, headers=AUTH).json()["job_id"]
    job = _wait(client, job_id)
    assert job["status"] == "failed" and job["error"] == "No data for BAD."


def test_unknown_job_is_404(client):
    assert client.get("/analyses/nope", headers=AUTH).status_code == 404


def test_pending_job_cap_returns_429(client):
    client.app.state.settings = client.app.state.settings.model_copy(update={"max_pending_jobs": 1})
    with mock.patch.object(api.InMemoryJobStore, "count_active", return_value=1):
        resp = client.post("/analyses", json={"ticker": "AAPL"}, headers=AUTH)
    assert resp.status_code == 429 and resp.headers["retry-after"] == "30"
