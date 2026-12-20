"""AgentMesh SDK — import this to make any agent mesh-aware.

Usage:
    from sdk.agent import MeshAgent, capability

    class MyAgent(MeshAgent):
        @capability(
            name="analyze_csv",
            description="Statistical analysis of CSV datasets",
            input_schema={"type": "object", "properties": {"data_url": {"type": "string"}}},
            output_schema={"type": "object", "properties": {"report": {"type": "string"}}},
        )
        async def analyze(self, input_data: dict) -> dict:
            # ... your logic here ...
            return {"report": "..."}

    agent = MyAgent(name="Data Agent", registry_url="http://localhost:8000")
    await agent.start()
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime

import httpx
import websockets

from mesh.mcp_client import MCPToolClient
from mesh.memory import AgentMemory
from mesh.models import (
    AgentManifest,
    AgentRecord,
    CapabilitySchema,
    NegotiationResponse,
    RoutingPolicy,
    TaskRequest,
    TaskResult,
    TaskStatus,
)
from sdk.base import MeshCaller

logger = logging.getLogger("agentmesh.sdk")


# ---------------------------------------------------------------------------
# @capability decorator
# ---------------------------------------------------------------------------

def capability(
    name: str,
    description: str,
    input_schema: dict | None = None,
    output_schema: dict | None = None,
    avg_latency_ms: float | None = None,
    cost_per_call_usd: float | None = None,
    policy: str | RoutingPolicy | None = None,
):
    """Decorator to register a method as a mesh capability.

    `policy` sets the default routing policy for this capability (preset
    name like "quality"/"cost"/"speed"/"balanced", or a custom RoutingPolicy).
    Callers can override it per-call via discover()/delegate().
    """

    def decorator(func: Callable[..., Coroutine]):
        func._mesh_capability = CapabilitySchema(  # type: ignore[attr-defined]
            name=name,
            description=description,
            input_schema=input_schema or {},
            output_schema=output_schema or {},
            avg_latency_ms=avg_latency_ms,
            cost_per_call_usd=cost_per_call_usd,
            policy=policy,
        )
        return func

    return decorator


# ---------------------------------------------------------------------------
# MeshAgent base class
# ---------------------------------------------------------------------------

class MeshAgent(MeshCaller):
    """Base class for all mesh-aware agents.

    Subclass this, add @capability methods, and call start().
    The agent will:
    1. Register with the mesh registry
    2. Maintain a heartbeat
    3. Listen for incoming task requests
    4. Provide discover() and delegate() for outbound collaboration
    """

    def __init__(
        self,
        name: str,
        registry_url: str = "http://localhost:8000",
        ws_port: int = 9000,
        agent_id: str | None = None,
        tags: list[str] | None = None,
        mcp_servers: list[str] | None = None,
        max_concurrent_tasks: int = 3,
        secret: str | None = None,
    ):
        super().__init__(registry_url=registry_url, secret=secret)
        self.name = name
        self.ws_port = ws_port
        self.tags = tags or []
        self.mcp_servers = mcp_servers or []
        self._capabilities: dict[str, Callable] = {}
        self._agent_id = agent_id
        self._record: AgentRecord | None = None
        self._heartbeat_ws = None
        self._running = False
        self._max_concurrent_tasks = max_concurrent_tasks
        self._active_tasks: set[str] = set()
        self._memory: AgentMemory = AgentMemory()
        self._mcp_clients: dict[str, MCPToolClient] = {}

        # Auto-discover @capability decorated methods
        for attr_name in dir(self):
            attr = getattr(self, attr_name, None)
            if callable(attr) and hasattr(attr, "_mesh_capability"):
                cap: CapabilitySchema = attr._mesh_capability
                self._capabilities[cap.name] = attr

    @property
    def agent_id(self) -> str:
        return self._agent_id or (self._record.manifest.agent_id if self._record else "unregistered")

    def add_capability(self, schema: CapabilitySchema, handler: Callable[..., Coroutine]) -> None:
        """Register a capability at runtime (used by zero-boilerplate agents)."""
        handler._mesh_capability = schema  # type: ignore[attr-defined]
        self._capabilities[schema.name] = handler

    def _build_manifest(self) -> AgentManifest:
        caps = [fn._mesh_capability for fn in self._capabilities.values()]  # type: ignore[attr-defined]
        return AgentManifest(  # type: ignore[call-arg]
            agent_id=self._agent_id or f"agent-{self.name.lower().replace(' ', '-')}",
            name=self.name,
            capabilities=caps,
            mcp_servers=self.mcp_servers,
            endpoint=f"ws://localhost:{self.ws_port}",
            tags=self.tags,
            max_concurrent_tasks=self._max_concurrent_tasks,
        )

    # --- Lifecycle ---

    async def start(self):
        """Register with mesh and start listening."""
        manifest = self._build_manifest()
        self._agent_id = manifest.agent_id

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{self.registry_url}/agents/register",
                json=manifest.model_dump(mode="json"),
            )
            resp.raise_for_status()
            self._record = AgentRecord(**resp.json())

            # Obtain a JWT if a shared secret is configured
            if self._secret:
                try:
                    tok_resp = await client.post(
                        f"{self.registry_url}/auth/token",
                        json={"agent_id": self.agent_id, "secret": self._secret},
                    )
                    if tok_resp.status_code == 200:
                        self._token = tok_resp.json()["access_token"]
                        logger.debug(f"[{self.name}] Obtained auth token")
                except Exception as e:
                    logger.warning(f"[{self.name}] Could not obtain auth token: {e}")

        logger.info(f"[{self.name}] Registered as {self.agent_id}")

        self._running = True
        await asyncio.gather(
            self._heartbeat_loop(),
            self._listen_for_tasks(),
        )

    async def stop(self):
        """Deregister from the mesh."""
        self._running = False
        await self._close_mcp_clients()
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.delete(
                f"{self.registry_url}/agents/{self.agent_id}",
                headers=self._auth_headers(),
            )
        logger.info(f"[{self.name}] Deregistered")

    # --- Heartbeat ---

    async def _heartbeat_loop(self):
        """Send periodic heartbeats to the registry."""
        uri = f"{self.registry_url.replace('http', 'ws')}/ws/heartbeat/{self.agent_id}"
        try:
            async with websockets.connect(uri) as ws:
                self._heartbeat_ws = ws
                while self._running:
                    await ws.send(json.dumps({"type": "heartbeat"}))
                    resp = await ws.recv()
                    logger.debug(f"[{self.name}] Heartbeat ack: {resp}")
                    await asyncio.sleep(10)
        except Exception as e:
            logger.warning(f"[{self.name}] Heartbeat connection lost: {e}")

    # --- Incoming Task Handling ---

    async def _listen_for_tasks(self):
        """WebSocket server that receives task requests from other agents."""
        async def handler(websocket):
            async for message in websocket:
                data = json.loads(message)
                method = data.get("method")

                if method == "task.request":
                    request = TaskRequest(**data["params"])
                    await self._handle_task_request(request, websocket)

        async with websockets.serve(handler, "0.0.0.0", self.ws_port):
            logger.info(f"[{self.name}] Listening for tasks on port {self.ws_port}")
            while self._running:
                await asyncio.sleep(1)

    async def _handle_task_request(self, request: TaskRequest, ws) -> None:
        """Process an incoming task request: negotiate, execute, return result."""
        cap_name = request.capability
        handler = self._capabilities.get(cap_name)

        if not handler:
            # Reject — we don't have this capability
            neg = NegotiationResponse(
                task_id=request.task_id,
                responder_id=self.agent_id,
                status=TaskStatus.REJECTED,
                reason=f"Capability '{cap_name}' not available",
                counter_proposal=None,
            )
            await ws.send(json.dumps({"result": neg.model_dump(mode="json")}))
            return

        # Check if at capacity
        if len(self._active_tasks) >= self._max_concurrent_tasks:
            avg_ms = handler._mesh_capability.avg_latency_ms or 5000  # type: ignore[attr-defined]
            proposed_deadline = request.deadline_ms + int(avg_ms)
            neg = NegotiationResponse(  # type: ignore[call-arg]
                task_id=request.task_id,
                responder_id=self.agent_id,
                status=TaskStatus.COUNTERED,
                counter_proposal={
                    "deadline_ms": proposed_deadline,
                    "reason": "queue_full",
                    "queue_depth": len(self._active_tasks),
                },
            )
            await ws.send(json.dumps({"result": neg.model_dump(mode="json")}))
            return

        # Accept
        neg = NegotiationResponse(
            task_id=request.task_id,
            responder_id=self.agent_id,
            status=TaskStatus.ACCEPTED,
            estimated_latency_ms=int(
                handler._mesh_capability.avg_latency_ms or 5000  # type: ignore[attr-defined]
            ),
            counter_proposal=None,
            reason=None,
        )
        await ws.send(json.dumps({"result": neg.model_dump(mode="json")}))
        self._active_tasks.add(request.task_id)

        # Notify registry that a task is starting
        if self._heartbeat_ws:
            try:
                await self._heartbeat_ws.send(json.dumps({"type": "task_start", "task_id": request.task_id}))
            except Exception:
                pass  # heartbeat loss shouldn't fail task execution

        # Execute
        start = datetime.now(UTC)
        try:
            output = await handler(request.input_data)
            elapsed = int((datetime.now(UTC) - start).total_seconds() * 1000)

            result = TaskResult(
                task_id=request.task_id,
                executor_id=self.agent_id,
                status=TaskStatus.COMPLETED,
                output=output if isinstance(output, dict) else {"result": output},
                execution_time_ms=elapsed,
            )

            # Notify registry that the task has ended (include elapsed for latency tracking)
            if self._heartbeat_ws:
                try:
                    await self._heartbeat_ws.send(json.dumps({
                        "type": "task_end",
                        "task_id": request.task_id,
                        "elapsed_ms": elapsed,
                    }))
                except Exception:
                    pass
        except Exception as e:
            elapsed = int((datetime.now(UTC) - start).total_seconds() * 1000)
            result = TaskResult(
                task_id=request.task_id,
                executor_id=self.agent_id,
                status=TaskStatus.FAILED,
                error=str(e),
                execution_time_ms=elapsed,
            )

            # Notify registry that the task has ended (even on failure)
            if self._heartbeat_ws:
                try:
                    await self._heartbeat_ws.send(json.dumps({"type": "task_end", "task_id": request.task_id}))
                except Exception:
                    pass
        finally:
            self._active_tasks.discard(request.task_id)

        await ws.send(json.dumps({
            "method": "task.result",
            "params": result.model_dump(mode="json"),
        }))

    # --- MCP Tool Access ---

    async def get_mcp_tool(self, server_name: str) -> MCPToolClient:
        """Return a connected MCPToolClient for the named server.

        Lazily connects on first use. Falls back to mock mode if the server
        isn't configured in ~/.agentmesh/mcp_servers.json.
        """
        if server_name not in self._mcp_clients:
            client = MCPToolClient(server_name)
            await client.connect()
            self._mcp_clients[server_name] = client
        return self._mcp_clients[server_name]

    async def call_mcp_tool(
        self, server_name: str, tool_name: str, arguments: dict
    ) -> str:
        """Call a tool on an MCP server. Returns the text result.

        Convenience wrapper around get_mcp_tool().call_tool().
        """
        client = await self.get_mcp_tool(server_name)
        return await client.call_tool(tool_name, arguments)

    async def _close_mcp_clients(self) -> None:
        """Close all open MCP server connections."""
        for client in self._mcp_clients.values():
            await client.close()
        self._mcp_clients.clear()

    # discover(), delegate(), _emit_trace(), _report_trust() are inherited from MeshCaller.
