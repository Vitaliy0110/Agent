"""Zero-boilerplate agents — turn a plain async function into a mesh agent.

Usage:
    from sdk import simple_agent

    @simple_agent(name="translate", description="Translates text between languages")
    async def translate(input_data: dict) -> dict:
        return {"translated": "..."}

    translate.serve()  # blocks: registers, listens, runs until Ctrl-C
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import uuid
from collections.abc import Callable, Coroutine
from typing import Any

from mesh.models import CapabilitySchema, RoutingPolicy
from sdk.agent import MeshAgent

logger = logging.getLogger("agentmesh.sdk")


def _free_port() -> int:
    """Bind to port 0 to let the OS pick a free port, then release it.

    Small TOCTOU race: another process could claim the port before the
    agent's WebSocket server binds it. Acceptable for dev/quickstart use.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class SimpleAgent:
    """Wraps a plain async function as a single-capability mesh agent.

    The wrapped function remains directly callable/awaitable — `SimpleAgent`
    only adds `.serve()` / `.aserve()` for hosting it on the mesh.
    """

    def __init__(self, fn: Callable[[dict], Coroutine[Any, Any, dict]], schema: CapabilitySchema):
        self._fn = fn
        self.schema = schema
        self._agent: MeshAgent | None = None

    async def __call__(self, input_data: dict) -> dict:
        return await self._fn(input_data)

    async def aserve(
        self,
        registry_url: str | None = None,
        ws_port: int | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Build a MeshAgent hosting this single capability and run it until stopped."""
        registry_url = registry_url or os.environ.get("REGISTRY_URL", "http://localhost:8000")
        ws_port = ws_port or _free_port()
        agent_id = agent_id or f"agent-{self.schema.name}-{uuid.uuid4().hex[:6]}"

        agent = MeshAgent(
            name=self.schema.name,
            registry_url=registry_url,
            ws_port=ws_port,
            agent_id=agent_id,
        )
        agent.add_capability(self.schema, self._fn)
        self._agent = agent
        try:
            await agent.start()
        finally:
            await agent.stop()

    def serve(
        self,
        registry_url: str | None = None,
        ws_port: int | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Synchronous entrypoint: runs aserve() until Ctrl-C, then deregisters."""
        try:
            asyncio.run(self.aserve(registry_url=registry_url, ws_port=ws_port, agent_id=agent_id))
        except KeyboardInterrupt:
            logger.info(f"[{self.schema.name}] Shutting down")


def simple_agent(
    name: str,
    description: str,
    *,
    input_schema: dict | None = None,
    output_schema: dict | None = None,
    avg_latency_ms: float | None = None,
    cost_per_call_usd: float | None = None,
    policy: str | RoutingPolicy | None = None,
    tags: list[str] | None = None,
) -> Callable[[Callable[[dict], Coroutine[Any, Any, dict]]], SimpleAgent]:
    """Decorator: wrap a plain `async def fn(input_data: dict) -> dict` as a mesh agent.

    `tags` is stored on the schema for `serve()`'s multi-capability builder;
    a single-capability SimpleAgent applies its own tags when hosted directly.
    """

    def decorator(fn: Callable[[dict], Coroutine[Any, Any, dict]]) -> SimpleAgent:
        schema = CapabilitySchema(
            name=name,
            description=description,
            input_schema=input_schema or {},
            output_schema=output_schema or {},
            avg_latency_ms=avg_latency_ms,
            cost_per_call_usd=cost_per_call_usd,
            policy=policy,
        )
        wrapped = SimpleAgent(fn, schema)
        wrapped._tags = tags or []  # type: ignore[attr-defined]
        return wrapped

    return decorator


def serve(
    *agents: SimpleAgent,
    name: str | None = None,
    registry_url: str | None = None,
    ws_port: int | None = None,
    agent_id: str | None = None,
) -> None:
    """Host several @simple_agent-decorated functions as one multi-capability agent."""
    if not agents:
        raise ValueError("serve() requires at least one @simple_agent-decorated function")

    async def _run() -> None:
        resolved_registry_url = registry_url or os.environ.get("REGISTRY_URL", "http://localhost:8000")
        resolved_ws_port = ws_port or _free_port()
        resolved_name = name or "+".join(a.schema.name for a in agents)
        resolved_agent_id = agent_id or f"agent-{resolved_name}-{uuid.uuid4().hex[:6]}"

        tags: list[str] = []
        for a in agents:
            tags.extend(getattr(a, "_tags", []))

        mesh_agent = MeshAgent(
            name=resolved_name,
            registry_url=resolved_registry_url,
            ws_port=resolved_ws_port,
            agent_id=resolved_agent_id,
            tags=tags,
        )
        for a in agents:
            mesh_agent.add_capability(a.schema, a._fn)

        try:
            await mesh_agent.start()
        finally:
            await mesh_agent.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        logger.info("Shutting down")
