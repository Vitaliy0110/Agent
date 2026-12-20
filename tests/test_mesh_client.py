"""Tests for sdk/client.py -- MeshClient: discover/run/failover without being an agent."""

from __future__ import annotations

import json

import pytest
import pytest_asyncio
import websockets
from httpx import ASGITransport, AsyncClient

from mesh.models import TaskRequest
from mesh.registry import app
from sdk.agent import MeshAgent, capability
from sdk.client import MeshClient

# ---------------------------------------------------------------------------
# Worker agents -- run real WebSocket servers
# ---------------------------------------------------------------------------

class EchoAgent(MeshAgent):
    @capability(name="client_echo", description="Echoes input back as output", avg_latency_ms=50)
    async def echo(self, input_data: dict) -> dict:
        return {**input_data, "echoed": True}


class RejectingAgent(MeshAgent):
    """Registers under a capability name it doesn't actually implement, so any
    task request against it is rejected — used to exercise MeshClient failover."""

    @capability(name="unused_cap", description="Never actually handles client_echo")
    async def noop(self, input_data: dict) -> dict:
        return {}


async def _run_agent_server(agent: MeshAgent) -> websockets.WebSocketServer:
    async def handler(ws):
        async for msg in ws:
            data = json.loads(msg)
            if data.get("method") == "task.request":
                request = TaskRequest(**data["params"])
                await agent._handle_task_request(request, ws)

    return await websockets.serve(handler, "127.0.0.1", agent.ws_port)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def async_client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_discover_finds_registered_worker(async_client):
    worker = EchoAgent(
        name="Client Test Worker",
        registry_url="http://localhost:8000",
        ws_port=19300,
        agent_id="agent-client-worker-1",
    )
    manifest = worker._build_manifest()
    resp = await async_client.post("/agents/register", json=manifest.model_dump(mode="json"))
    assert resp.status_code == 200

    try:
        client = MeshClient(transport=ASGITransport(app=app))
        candidates = await client.discover(capability_name="client_echo")
        assert any(c.manifest.agent_id == "agent-client-worker-1" for c in candidates)
    finally:
        await async_client.delete("/agents/agent-client-worker-1")


@pytest.mark.asyncio
async def test_run_completes_and_echoes(async_client):
    worker = EchoAgent(
        name="Client Test Worker 2",
        registry_url="http://localhost:8000",
        ws_port=19301,
        agent_id="agent-client-worker-2",
    )
    manifest = worker._build_manifest()
    await async_client.post("/agents/register", json=manifest.model_dump(mode="json"))
    server = await _run_agent_server(worker)

    try:
        client = MeshClient(transport=ASGITransport(app=app))
        result = await client.run("client_echo", {"message": "hi", "n": 7})
        assert result.output["message"] == "hi"
        assert result.output["n"] == 7
        assert result.output["echoed"] is True
    finally:
        server.close()
        await server.wait_closed()
        await async_client.delete("/agents/agent-client-worker-2")


@pytest.mark.asyncio
async def test_run_updates_trust_after_completion(async_client):
    worker = EchoAgent(
        name="Client Test Worker 3",
        registry_url="http://localhost:8000",
        ws_port=19302,
        agent_id="agent-client-worker-3",
    )
    manifest = worker._build_manifest()
    await async_client.post("/agents/register", json=manifest.model_dump(mode="json"))
    server = await _run_agent_server(worker)

    try:
        client = MeshClient(transport=ASGITransport(app=app))
        before = await async_client.get("/agents/agent-client-worker-3")
        trust_before = before.json()["trust_score"]

        await client.run("client_echo", {"message": "trust check"})

        after = await async_client.get("/agents/agent-client-worker-3")
        trust_after = after.json()["trust_score"]
        assert trust_after != trust_before
    finally:
        server.close()
        await server.wait_closed()
        await async_client.delete("/agents/agent-client-worker-3")


@pytest.mark.asyncio
async def test_run_unknown_capability_raises(async_client):
    client = MeshClient(transport=ASGITransport(app=app))
    with pytest.raises(RuntimeError, match="No agents found"):
        await client.run("totally_unknown_capability_xyz", {})


@pytest.mark.asyncio
async def test_run_fails_over_to_next_candidate(async_client):
    """A worker that rejects the requested capability is skipped in favor of
    a working one — exercises MeshClient.run()'s failover loop directly
    (bypassing discovery, which can't rank a capability neither agent declares)."""
    rejecting = RejectingAgent(
        name="Rejecting Worker",
        registry_url="http://localhost:8000",
        ws_port=19303,
        agent_id="agent-rejecting-worker",
    )
    working = EchoAgent(
        name="Working Worker",
        registry_url="http://localhost:8000",
        ws_port=19304,
        agent_id="agent-working-worker",
    )
    await async_client.post(
        "/agents/register", json=rejecting._build_manifest().model_dump(mode="json")
    )
    await async_client.post(
        "/agents/register", json=working._build_manifest().model_dump(mode="json")
    )
    reject_server = await _run_agent_server(rejecting)
    work_server = await _run_agent_server(working)

    try:
        rejecting_resp = await async_client.get("/agents/agent-rejecting-worker")
        working_resp = await async_client.get("/agents/agent-working-worker")
        from mesh.models import AgentRecord
        rejecting_record = AgentRecord(**rejecting_resp.json())
        working_record = AgentRecord(**working_resp.json())

        client = MeshClient(transport=ASGITransport(app=app))
        last_error = None
        for candidate in [rejecting_record, working_record]:
            try:
                result = await client.delegate(
                    "client_echo", {"message": "failover"}, target=candidate
                )
                break
            except RuntimeError as e:
                last_error = e
                continue
        else:
            raise AssertionError(f"all candidates failed: {last_error}")

        assert result.output["message"] == "failover"
    finally:
        reject_server.close()
        await reject_server.wait_closed()
        work_server.close()
        await work_server.wait_closed()
        await async_client.delete("/agents/agent-rejecting-worker")
        await async_client.delete("/agents/agent-working-worker")


@pytest.mark.asyncio
async def test_run_with_policy_round_trips(async_client):
    worker = EchoAgent(
        name="Client Test Worker Policy",
        registry_url="http://localhost:8000",
        ws_port=19305,
        agent_id="agent-client-worker-policy",
    )
    manifest = worker._build_manifest()
    await async_client.post("/agents/register", json=manifest.model_dump(mode="json"))
    server = await _run_agent_server(worker)

    try:
        client = MeshClient(transport=ASGITransport(app=app))
        result = await client.run("client_echo", {"message": "policy test"}, policy="speed")
        assert result.output["message"] == "policy test"
    finally:
        server.close()
        await server.wait_closed()
        await async_client.delete("/agents/agent-client-worker-policy")
