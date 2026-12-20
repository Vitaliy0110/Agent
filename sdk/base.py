"""MeshCaller — shared discovery/delegation logic for anything that talks to the mesh.

MeshAgent (a full peer that also accepts inbound tasks) and MeshClient (a
lightweight caller with no inbound server) both subclass this. Anything that
provides `agent_id` and `name` can discover(), delegate(), and report trust.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.parse
from typing import Any

import httpx
import websockets

from mesh.evaluator import OutputEvaluator
from mesh.models import (
    AgentRecord,
    DiscoveryQuery,
    DiscoveryResult,
    NegotiationResponse,
    RoutingPolicy,
    TaskRequest,
    TaskResult,
    TaskStatus,
    TraceEventType,
)

logger = logging.getLogger("agentmesh.sdk")


class MeshCaller:
    """Base class providing discover(), delegate(), and trust reporting.

    Subclasses must set `self.agent_id` and `self.name` before calling any
    of these methods.
    """

    name: str

    def __init__(
        self,
        registry_url: str = "http://localhost:8000",
        secret: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.registry_url = registry_url.rstrip("/")
        self._secret = secret
        self._token: str | None = None
        self._evaluator: OutputEvaluator = OutputEvaluator()
        self._transport = transport

    @property
    def agent_id(self) -> str:
        raise NotImplementedError

    def _auth_headers(self) -> dict[str, str]:
        """Return Authorization header if a token is available."""
        if self._token:
            return {"Authorization": f"Bearer {self._token}"}
        return {}

    # --- Outbound: Discovery & Delegation ---

    async def discover(
        self,
        capability_name: str | None = None,
        description: str | None = None,
        min_trust: float = 0.0,
        top_k: int = 5,
        max_cost_usd: float | None = None,
        max_latency_ms: float | None = None,
        tags: list[str] | None = None,
        policy: str | RoutingPolicy | None = None,
    ) -> list[AgentRecord]:
        """Find agents on the mesh that can help with a task."""
        query = DiscoveryQuery(
            capability_name=capability_name,
            capability_description=description,
            min_trust_score=min_trust,
            top_k=top_k,
            max_cost_usd=max_cost_usd,
            max_latency_ms=max_latency_ms,
            tags=tags or [],
            policy=policy,
        )
        async with httpx.AsyncClient(timeout=10.0, transport=self._transport) as client:
            resp = await client.post(
                f"{self.registry_url}/discover",
                json=query.model_dump(mode="json"),
            )
            resp.raise_for_status()
            result = DiscoveryResult(**resp.json())
            return result.agents

    async def _emit_trace(
        self,
        task_id: str,
        event_type: TraceEventType,
        to_agent: str,
        payload: dict | None = None,
    ) -> None:
        """Fire-and-forget POST to /traces on the registry."""
        try:
            async with httpx.AsyncClient(timeout=5.0, transport=self._transport) as client:
                await client.post(
                    f"{self.registry_url}/traces",
                    json={
                        "task_id": task_id,
                        "event_type": event_type,
                        "from_agent": self.agent_id,
                        "to_agent": to_agent,
                        "payload": payload or {},
                    },
                )
        except Exception:
            pass  # traces are best-effort — never fail a real task

    async def delegate(
        self,
        capability: str,
        input_data: dict[str, Any],
        target: AgentRecord | None = None,
        deadline_ms: int = 30000,
        policy: str | RoutingPolicy | None = None,
    ) -> TaskResult:
        """Delegate a task to another agent on the mesh.

        If no target is specified, auto-discovers the best match. `policy`
        only affects auto-discovery — it has no effect when `target` is given.
        Handles the full negotiation + execution + result cycle.
        """
        # Auto-discover if no target
        if target is None:
            candidates = await self.discover(capability_name=capability, policy=policy)
            if not candidates:
                raise RuntimeError(f"No agents found for capability '{capability}'")
            target = candidates[0]

        endpoint = target.manifest.endpoint

        # security: validate endpoint scheme to prevent SSRF via malicious registry entries
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in ("ws", "wss"):
            raise ValueError(f"Invalid endpoint scheme: {parsed.scheme}")

        request = TaskRequest(  # type: ignore[call-arg]
            capability=capability,
            input_data=input_data,
            requester_id=self.agent_id,
            target_id=target.manifest.agent_id,
            deadline_ms=deadline_ms,
        )

        # Send task request via WebSocket
        async with websockets.connect(endpoint) as ws:
            await ws.send(json.dumps({
                "method": "task.request",
                "params": request.model_dump(mode="json"),
            }))
            await self._emit_trace(
                request.task_id, TraceEventType.REQUEST_SENT,
                target.manifest.agent_id, {"capability": capability},
            )

            # Wait for negotiation response
            neg_raw = await asyncio.wait_for(ws.recv(), timeout=10)
            neg_data = json.loads(neg_raw)["result"]
            neg = NegotiationResponse(**neg_data)

            if neg.status == TaskStatus.REJECTED:
                await self._emit_trace(
                    request.task_id, TraceEventType.REJECTED,
                    target.manifest.agent_id, {"reason": neg.reason},
                )
                raise RuntimeError(
                    f"Agent {target.manifest.agent_id} rejected: {neg.reason}"
                )

            if neg.status == TaskStatus.COUNTERED:
                await self._emit_trace(
                    request.task_id, TraceEventType.COUNTERED,
                    target.manifest.agent_id, neg.counter_proposal or {},
                )
                proposed = neg.counter_proposal or {}
                proposed_deadline_ms = proposed.get("deadline_ms", deadline_ms * 2)
                if proposed_deadline_ms <= deadline_ms * 1.5:
                    # Re-send with proposed deadline
                    request = TaskRequest(  # type: ignore[call-arg]
                        capability=capability,
                        input_data=input_data,
                        requester_id=self.agent_id,
                        target_id=target.manifest.agent_id,
                        deadline_ms=int(proposed_deadline_ms),
                    )
                    await ws.send(json.dumps({
                        "method": "task.request",
                        "params": request.model_dump(mode="json"),
                    }))
                    neg_raw2 = await asyncio.wait_for(ws.recv(), timeout=10)
                    neg = NegotiationResponse(**json.loads(neg_raw2)["result"])
                    if neg.status != TaskStatus.ACCEPTED:
                        raise RuntimeError(f"Agent rejected after counter-proposal: {neg.reason}")
                else:
                    raise RuntimeError(
                        f"Counter-proposal deadline too far: {proposed_deadline_ms}ms (max acceptable: {deadline_ms * 1.5}ms)"
                    )

            await self._emit_trace(
                request.task_id, TraceEventType.ACCEPTED,
                target.manifest.agent_id, {"capability": capability},
            )

            # Wait for task result
            timeout = deadline_ms / 1000
            try:
                result_raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except (TimeoutError, Exception):
                await self._emit_trace(
                    request.task_id, TraceEventType.FAILED,
                    target.manifest.agent_id, {"error": "timeout"},
                )
                await self._report_trust(
                    agent_id=target.manifest.agent_id,
                    task_id=request.task_id,
                    success=False,
                    quality=0.0,
                )
                raise
            result_data = json.loads(result_raw)["params"]
            result = TaskResult(**result_data)

            # Evaluate output quality and report trust update
            if result.status == TaskStatus.COMPLETED:
                await self._emit_trace(
                    result.task_id, TraceEventType.COMPLETED,
                    target.manifest.agent_id, {"capability": capability},
                )
                try:
                    eval_result = await self._evaluator.evaluate(
                        task_capability=capability,
                        input_data=input_data,
                        output=result.output,
                    )
                    quality = eval_result.score
                    logger.debug(
                        f"[{self.name}] Eval '{capability}': {quality:.2f} — {eval_result.reasoning}"
                    )
                except Exception as e:
                    logger.warning(f"[{self.name}] Evaluation failed: {e}, defaulting quality=0.7")
                    quality = 0.7
            else:
                await self._emit_trace(
                    result.task_id, TraceEventType.FAILED,
                    target.manifest.agent_id, {"capability": capability},
                )
                quality = 0.0

            await self._report_trust(
                agent_id=target.manifest.agent_id,
                task_id=result.task_id,
                success=result.status == TaskStatus.COMPLETED,
                quality=quality,
            )

            return result

    async def _report_trust(
        self, agent_id: str, task_id: str, success: bool, quality: float
    ):
        """Report a trust update to the registry. Best-effort — a failed
        trust report must not fail an otherwise-completed task."""
        try:
            async with httpx.AsyncClient(timeout=10.0, transport=self._transport) as client:
                await client.post(
                    f"{self.registry_url}/trust/update",
                    params={
                        "agent_id": agent_id,
                        "success": success,
                        "quality": quality,
                    },
                    headers=self._auth_headers(),
                )
        except Exception as e:
            logger.warning(f"[{self.name}] Trust report failed: {e}")
