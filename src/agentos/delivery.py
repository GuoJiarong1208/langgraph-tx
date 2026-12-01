from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import time
from typing import Literal, Protocol
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from .models import State
from .store import SQLiteStore, _json, _row

RemoteStatus = Literal["missing", "pending", "succeeded", "rejected"]


class HTTPProvider(Protocol):
    async def lookup(self, key: str) -> RemoteStatus: ...
    async def send(self, key: str, payload: State) -> RemoteStatus: ...


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class HTTPService:
    """POST to the configured endpoint and GET <endpoint>/<idempotency-key>."""

    endpoint: str
    timeout: float = 5
    headers: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        url = urlsplit(self.endpoint)
        local = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        if not (url.hostname and (url.scheme == "https" or local)) or url.query or url.fragment:
            raise ValueError("HTTP delivery needs a fixed HTTPS endpoint or a loopback HTTP endpoint")
        if url.username or url.password or not 0 < self.timeout <= 5:
            raise ValueError("Invalid endpoint credentials or HTTP delivery timeout")

    async def lookup(self, key: str) -> RemoteStatus:
        return await asyncio.to_thread(self._request, key, None)

    async def send(self, key: str, payload: State) -> RemoteStatus:
        return await asyncio.to_thread(self._request, key, payload)

    def _request(self, key: str, payload: State | None) -> RemoteStatus:
        endpoint = self.endpoint.rstrip("/")
        headers = {**(self.headers or {}), "Idempotency-Key": key}
        if payload is None:
            request = Request(f"{endpoint}/{quote(key, safe='')}", headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            request = Request(endpoint, _json(payload).encode(), headers, method="POST")
        try:
            with build_opener(_NoRedirect()).open(request, timeout=self.timeout) as response:
                data = json.loads(response.read(65536))
        except HTTPError as exc:
            if exc.code == 404 and payload is None:
                return "missing"
            raise
        status = data.get("status") if isinstance(data, dict) else None
        if status not in ("missing", "pending", "succeeded", "rejected"):
            raise ValueError("Provider failed to return a valid delivery status")
        return status


@dataclass(frozen=True)
class Delivery:
    id: str
    kind: str
    target: str
    payload: State
    status: str
    attempts: int
    created: float
    detail: str | None


@dataclass(frozen=True)
class HTTPDestination:
    provider: HTTPProvider
    namespace: str
    idempotency_seconds: float
    release: Callable[[Delivery], Awaitable[None]] | None = None

    def __post_init__(self) -> None:
        if not self.namespace or not 10 < self.idempotency_seconds < float("inf"):
            raise ValueError("Specify a deployment namespace and the provider's idempotency window")


def _file_path(root: Path, target: str, revision: int, content: str) -> Path:
    name = sha256(target.encode()).hexdigest()[:16]
    digest = sha256(content.encode()).hexdigest()[:16]
    return root / name / f"{revision}-{digest}.py"


def _os_path(path: Path) -> str:
    """Return a path string that survives the 260-character MAX_PATH limit on Windows."""
    text = str(path)
    if os.name == "nt" and len(text) > 240 and not text.startswith("\\\\?\\"):
        return "\\\\?\\" + text
    return text


def _export(root: Path, target: str, revision: int, content: str) -> Path:
    path = _file_path(root, target, revision, content)
    data = content.encode()
    final = _os_path(path)
    if os.path.isfile(final) and open(final, "rb").read() == data:
        return path
    os.makedirs(_os_path(path.parent), exist_ok=True)
    # Keep the temporary name short: hashed final names already approach MAX_PATH.
    temporary = path.parent / f".{uuid4().hex}.tmp"
    temporary_os = _os_path(temporary)
    try:
        with open(temporary_os, "xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_os, final)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if os.path.exists(temporary_os):
            os.remove(temporary_os)
    return path


_SELECT = "effect_id, kind, target, payload, status, attempts, created, detail"
_CLAIM_SECONDS = 30
_MAX_ATTEMPTS = 3


def _delivery(row: tuple) -> Delivery:
    effect, kind, target, payload, status, attempts, created, detail = row
    return Delivery(effect, kind, target, json.loads(payload), status, attempts, created, detail)


class DeliveryWorker:
    def __init__(
        self, store: SQLiteStore, *,
        export_root: Path | None = None,
        destinations: Mapping[str, HTTPDestination] | None = None,
    ) -> None:
        self.store = store
        self.export_root = export_root
        self.destinations = dict(destinations or {})

    async def deliveries(self) -> list[Delivery]:
        async with self.store._connect() as db:
            async with db.execute(
                f"SELECT {_SELECT} FROM agentos_outbox WHERE scope = ? ORDER BY sequence",
                (self.store._scope,),
            ) as cursor:
                return [_delivery(row) for row in await cursor.fetchall()]

    async def status(self, effect_id: str) -> Delivery | None:
        async with self.store._connect() as db:
            row = await _row(
                db, f"SELECT {_SELECT} FROM agentos_outbox WHERE scope = ? AND effect_id = ?",
                (self.store._scope, effect_id),
            )
        return _delivery(row) if row else None

    async def resolve_file(self, field: str, target: str) -> Path | None:
        if self.export_root is None:
            return None
        snapshot = await self.store.snapshot()
        content = snapshot.state.get(field)
        if not isinstance(content, str):
            return None
        revision = snapshot.versions[field]
        path = _file_path(self.export_root, target, revision, content)
        expected = content.encode()
        candidate = _os_path(path)
        if os.path.isfile(candidate) and open(candidate, "rb").read() == expected:
            return path
        # Restore a lost export from the committed version, once that version was published.
        for job in await self.deliveries():
            if (
                job.kind == "file" and job.target == target and job.status == "delivered"
                and job.payload == {"content": content, "revision": revision}
            ):
                return await asyncio.to_thread(_export, self.export_root, target, revision, content)
        return None

    async def _claim(self, claim: str) -> Delivery | None:
        now = time()
        async with self.store.transaction() as db:
            row = await _row(
                db, f"SELECT {_SELECT} FROM agentos_outbox AS job WHERE scope = ? "
                "AND ((status = 'pending' AND available <= ?) OR (status = 'running' AND expires <= ?)) "
                "AND NOT EXISTS (SELECT 1 FROM agentos_outbox AS prior "
                "WHERE prior.scope = job.scope AND prior.kind = job.kind AND prior.target = job.target "
                "AND prior.sequence < job.sequence "
                "AND prior.status IN ('pending', 'running', 'needs_review')) ORDER BY sequence LIMIT 1",
                (self.store._scope, now, now),
            )
            if row is None:
                return None
            job = _delivery(row)
            await db.execute(
                "UPDATE agentos_outbox SET status = 'running', claim = ?, expires = ?, "
                "attempts = attempts + 1 WHERE scope = ? AND effect_id = ?",
                (claim, now + _CLAIM_SECONDS, self.store._scope, job.id),
            )
            return job

    async def _finish(self, job: Delivery, claim: str, status: str, detail: str | None) -> None:
        async with self.store.transaction() as db:
            await db.execute(
                "UPDATE agentos_outbox SET status = ?, detail = ?, available = ?, "
                "claim = NULL, expires = NULL WHERE scope = ? AND effect_id = ? AND claim = ?",
                (status, detail, time() + 2 ** job.attempts, self.store._scope, job.id, claim),
            )

    async def _http(self, job: Delivery) -> tuple[str, str | None]:
        destination = self.destinations.get(job.target)
        if destination is None:
            return "needs_review", "provider_not_configured"
        key = sha256(_json([destination.namespace, self.store._scope, job.id]).encode()).hexdigest()
        try:
            async with asyncio.timeout(10):
                status = await destination.provider.lookup(key)
                if (
                    status == "missing" and job.attempts < _MAX_ATTEMPTS
                    and time() + 5 < job.created + destination.idempotency_seconds
                ):
                    status = await destination.provider.send(key, job.payload)
        except (OSError, TimeoutError, ValueError):
            status = "pending"
        if status == "succeeded":
            return "delivered", None
        if status == "rejected":
            if destination.release is not None:
                await destination.release(job)
            return "failed", "provider_rejected"
        if job.attempts + 1 < _MAX_ATTEMPTS and time() + 5 < job.created + destination.idempotency_seconds:
            return "pending", "provider_result_unknown"
        return "needs_review", "provider_result_unknown"

    async def drain_once(self) -> bool:
        claim = uuid4().hex
        job = await self._claim(claim)
        if job is None:
            return False
        if job.kind == "http":
            status, detail = await self._http(job)
        elif job.kind == "file" and self.export_root is not None:
            content, revision = job.payload.get("content"), job.payload.get("revision")
            if not isinstance(content, str) or type(revision) is not int:
                status, detail = "failed", "invalid_file_payload"
            else:
                try:
                    await asyncio.to_thread(_export, self.export_root, job.target, revision, content)
                except OSError:
                    status = "pending" if job.attempts + 1 < _MAX_ATTEMPTS else "needs_review"
                    detail = "file_export_error"
                else:
                    status, detail = "delivered", None
        else:
            status, detail = "needs_review", "delivery_not_configured"
        await self._finish(job, claim, status, detail)
        return True

    async def confirm_http(self, effect_id: str, *, accepted: bool) -> None:
        """Record an externally verified outcome for a job awaiting reconciliation."""
        claim = uuid4().hex
        async with self.store.transaction() as db:
            row = await _row(
                db, f"SELECT {_SELECT} FROM agentos_outbox WHERE scope = ? AND effect_id = ? "
                "AND kind = 'http' AND status = 'needs_review' AND (claim IS NULL OR expires <= ?)",
                (self.store._scope, effect_id, time()),
            )
            if row is None:
                raise ValueError("The HTTP delivery is not available for reconciliation")
            job = _delivery(row)
            destination = self.destinations.get(job.target)
            if destination is None and not accepted:
                raise ValueError("Configure the destination before confirming a rejection")
            await db.execute(
                "UPDATE agentos_outbox SET claim = ?, expires = ? WHERE scope = ? AND effect_id = ?",
                (claim, time() + _CLAIM_SECONDS, self.store._scope, effect_id),
            )
        if not accepted and destination is not None and destination.release is not None:
            await destination.release(job)
        await self._finish(job, claim, "delivered" if accepted else "failed", "manually_confirmed")
