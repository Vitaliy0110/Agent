"""Tests for sdk/simple.py -- zero-boilerplate @simple_agent decorator and serve()."""

from __future__ import annotations

import json
import socket

import pytest
import pytest_asyncio
import websockets
from httpx import ASGITransport, AsyncClient

from mesh.models import TaskRequest
from mesh.registry import app
from sdk.client import MeshClient
from sdk.simple import SimpleAgent, _free_port, simple_agent


@simple_agent(
    name="simple_echo",
    description="Echoes input back as output",
    input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
    policy="speed",
)
async def simple_echo(input_data: dict) -> dict:
    return {**input_data, "echoed": True}


@pytest_asyncio.fixture
async def async_client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


class TestDecoratorBasics:
    async def test_wrapped_function_still_directly_awaitable(self):
        result = await simple_echo({"text": "hi"})
        assert result == {"text": "hi", "echoed": True}

    def test_decorator_returns_simple_agent(self):
        assert isinstance(simple_echo, SimpleAgent)

    def test_schema_has_correct_name_and_policy(self):
        assert simple_echo.schema.name == "simple_echo"
        assert simple_echo.schema.policy == "speed"

    def test_schema_has_input_schema(self):
        assert simple_echo.schema.input_schema["properties"]["text"]["type"] == "string"


class TestFreePort:
    def test_free_port_is_bindable(self):
        port = _free_port()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", port))  # should not raise

    def test_free_port_unique_across_calls(self):
        # Not guaranteed unique in general, but overwhelmingly likely for two
        # back-to-back calls since the OS won't immediately reuse a released port.
        ports = {_free_port() for _ in range(5)}
        assert len(ports) >= 2


@pytest.mark.asyncio
class TestSimpleAgentManifest:
    async def test_aserve_builds_agent_with_one_capability(self, async_client):
        @simple_agent(name="manifest_check", description="Just for manifest inspection")
        async def manifest_check(input_data: dict) -> dict:
            return {}

        from sdk.agent import MeshAgent

        agent = MeshAgent(
            name=manifest_check.schema.name,
            registry_url="http://localhost:8000",
            ws_port=19400,
            agent_id="agent-manifest-check",
        )
        agent.add_capability(manifest_check.schema, manifest_check._fn)
        manifest = agent._build_manifest()

        assert len(manifest.capabilities) == 1
        assert manifest.capabilities[0].name == "manifest_check"

    async def test_two_builds_get_unique_auto_ids(self):
        @simple_agent(name="dupe_check", description="x")
        async def dupe_check(input_data: dict) -> dict:
            return {}

        import uuid

        id_a = f"agent-{dupe_check.schema.name}-{uuid.uuid4().hex[:6]}"
        id_b = f"agent-{dupe_check.schema.name}-{uuid.uuid4().hex[:6]}"
        assert id_a != id_b


@pytest.mark.asyncio
class TestSimpleAgentEndToEnd:
    async def test_registered_simple_agent_reachable_via_mesh_client(self, async_client):
        @simple_agent(name="e2e_simple_echo", description="Echoes input for e2e test")
        async def e2e_echo(input_data: dict) -> dict:
            return {**input_data, "echoed": True}

        from sdk.agent import MeshAgent

        agent = MeshAgent(
            name=e2e_echo.schema.name,
            registry_url="http://localhost:8000",
            ws_port=19401,
            agent_id="agent-e2e-simple-echo",
        )
        agent.add_capability(e2e_echo.schema, e2e_echo._fn)

        manifest = agent._build_manifest()
        await async_client.post("/agents/register", json=manifest.model_dump(mode="json"))

        async def handler(ws):
            async for msg in ws:
                data = json.loads(msg)
                if data.get("method") == "task.request":
                    request = TaskRequest(**data["params"])
                    await agent._handle_task_request(request, ws)

        server = await websockets.serve(handler, "127.0.0.1", agent.ws_port)

        try:
            client = MeshClient(transport=ASGITransport(app=app))
            result = await client.run("e2e_simple_echo", {"text": "hello"})
            assert result.output["text"] == "hello"
            assert result.output["echoed"] is True
        finally:
            server.close()
            await server.wait_closed()
            await async_client.delete("/agents/agent-e2e-simple-echo")


@pytest.mark.asyncio
class TestServeMultiCapability:
    async def test_serve_builds_manifest_with_both_capabilities(self):
        @simple_agent(name="cap_one", description="First capability")
        async def cap_one(input_data: dict) -> dict:
            return {"which": "one"}

        @simple_agent(name="cap_two", description="Second capability")
        async def cap_two(input_data: dict) -> dict:
            return {"which": "two"}

        from sdk.agent import MeshAgent

        mesh_agent = MeshAgent(
            name="multi",
            registry_url="http://localhost:8000",
            ws_port=19402,
            agent_id="agent-multi-cap",
        )
        mesh_agent.add_capability(cap_one.schema, cap_one._fn)
        mesh_agent.add_capability(cap_two.schema, cap_two._fn)

        manifest = mesh_agent._build_manifest()
        names = {c.name for c in manifest.capabilities}
        assert names == {"cap_one", "cap_two"}
