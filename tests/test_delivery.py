import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agentos import (
    CommitCoordinator, DeliveryWorker, HTTPDestination, HTTPService, Intent, PendingDelivery,
    RecoveryPolicy, RepairAnswer, SQLiteStore, concurrent_node, current_attempt,
)


@pytest.fixture
def destination():
    statuses = {}
    sends = []

    class Provider(BaseHTTPRequestHandler):
        def respond(self, status):
            body = json.dumps({"status": status}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            key = self.path.rsplit("/", 1)[-1]
            self.respond(statuses.get(key, "missing"))

        def do_POST(self):
            key = self.headers["Idempotency-Key"]
            order = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sends.append((key, order["id"]))
            if order["id"] == "lost":
                statuses[key] = "succeeded"
                self.close_connection = True
                return
            if order["id"] == "reject":
                statuses[key] = "rejected"
            else:
                statuses[key] = "pending"
            self.respond(statuses[key])

        def log_message(self, *args):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield HTTPService(f"http://127.0.0.1:{server.server_port}/orders"), sends
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.asyncio
async def test_http_recovers_lost_reply_releases_rejection_and_reconciles(tmp_path, destination):
    path = tmp_path / "delivery.db"
    store = await SQLiteStore.open(path, "orders", {"stock": 4})
    coordinator = CommitCoordinator(store, constraints=[
        lambda snapshot: "not enough stock" if snapshot["stock"] < 0 else None,
    ])

    async def stop(request):
        return RepairAnswer(None)

    policy = RecoveryPolicy(lambda state: Intent(state["id"], state), stop, stop)

    @concurrent_node(coordinator, recovery=policy)
    async def reserve(state):
        attempt = current_attempt()
        attempt.tracker.add("stock", -1)
        attempt.stage("remote", lambda before, after: PendingDelivery("http", "orders", state))

    @concurrent_node(coordinator, recovery=policy)
    async def release_reservation(state):
        current_attempt().tracker.add("stock", 1)

    async def release(job):
        result = await release_reservation({"id": job.id})
        assert result["commits"][0]["status"] == "committed"

    provider, sends = destination
    config = {"orders": HTTPDestination(provider, "test", 60, release)}
    worker = DeliveryWorker(store, destinations=config)
    restarted = DeliveryWorker(await SQLiteStore.open(path, "orders", {}), destinations=config)
    for key in ("lost", "reject", "unknown"):
        assert (await reserve({"id": key}))["commits"][0]["delivery"] == "pending"
    assert sends == []
    assert sorted(await asyncio.gather(worker.drain_once(), restarted.drain_once())) == [False, True]
    assert (await worker.deliveries())[0].status == "pending"

    async def advance():
        async with store.transaction() as connection:
            await connection.execute("UPDATE agentos_outbox SET available = 0")

    await advance()
    assert await restarted.drain_once()
    assert len(sends) == 1
    assert (await worker.deliveries())[0].status == "delivered"
    assert await restarted.drain_once()
    assert (await worker.deliveries())[1].status == "failed"
    assert (await store.snapshot()).state == {"stock": 2}
    reject = (await worker.deliveries())[1]
    await release(reject)
    assert (await store.snapshot()).state == {"stock": 2}
    for _ in range(3):
        await advance()
        assert await worker.drain_once()
    unknown = (await worker.deliveries())[2]
    assert unknown.status == "needs_review"
    assert [order for _, order in sends] == ["lost", "reject", "unknown"]
    assert (await store.snapshot()).state == {"stock": 2}
    await restarted.confirm_http(unknown.id, accepted=False)
    assert (await worker.deliveries())[2].status == "failed"
    assert (await store.snapshot()).state == {"stock": 3}
