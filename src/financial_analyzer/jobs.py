"""
Job store for asynchronous analyses.

InMemoryJobStore keeps jobs in process memory, which is correct only while the
service runs as a SINGLE instance. To scale out, implement the same interface
on Redis / Firestore / DynamoDB and swap it in api.lifespan().
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Protocol


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


ACTIVE_STATUSES = frozenset({JobStatus.queued, JobStatus.running})


@dataclass
class Job:
    ticker: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: JobStatus = JobStatus.queued
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


class JobStore(Protocol):
    async def create(self, ticker: str) -> Job: ...
    async def get(self, job_id: str) -> Job | None: ...
    async def update(self, job_id: str, **changes: Any) -> None: ...
    async def count_active(self) -> int: ...


class InMemoryJobStore:
    def __init__(self, ttl_s: int) -> None:
        self._ttl_s = ttl_s
        self._jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()

    async def create(self, ticker: str) -> Job:
        async with self._lock:
            self._purge_expired()
            job = Job(ticker=ticker)
            self._jobs[job.id] = job
            return job

    async def get(self, job_id: str) -> Job | None:
        async with self._lock:
            return self._jobs.get(job_id)

    async def update(self, job_id: str, **changes: Any) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in changes.items():
                setattr(job, key, value)
            job.updated_at = time.time()

    async def count_active(self) -> int:
        async with self._lock:
            return sum(j.status in ACTIVE_STATUSES for j in self._jobs.values())

    def _purge_expired(self) -> None:
        cutoff = time.time() - self._ttl_s
        expired = [
            jid for jid, j in self._jobs.items()
            if j.status not in ACTIVE_STATUSES and j.updated_at < cutoff
        ]
        for jid in expired:
            del self._jobs[jid]
