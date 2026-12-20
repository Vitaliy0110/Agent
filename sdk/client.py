"""MeshClient — call the mesh from a plain script or backend without being an agent.

Usage:
    from sdk.client import MeshClient

    client = MeshClient(registry_url="http://localhost:8000")
    result = await client.run("analyze_csv", {"csv_path": "data.csv"})
    print(result.output)
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import httpx

from mesh.models import AgentRecord, RoutingPolicy, TaskResult
from sdk.base import MeshCaller

logger = logging.getLogger("agentmesh.sdk")


class MeshClient(MeshCaller):
    """A lightweight, non-agent caller for the mesh.

    Unlike MeshAgent, a MeshClient never registers itself, never runs a
    heartbeat, and never listens for inbound tasks — it only discovers and
    delegates. Use this from a backend service, script, or notebook that
    wants to submit work to the mesh without becoming a peer on it.
    """

    def __init__(
        self,
        registry_url: str = "http://localhost:8000",
        client_id: str | None = None,
        secret: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__(registry_url=registry_url, secret=secret, transport=transport)
        self._agent_id = client_id or f"client-{uuid.uuid4().hex[:8]}"
        self.name = self._agent_id

    @property
    def agent_id(self) -> str:
        return self._agent_id

    async def _ensure_token(self) -> None:
        """Obtain a JWT if a shared secret is configured and we don't have one yet."""
        if not self._secret or self._token:
            return
        try:
            async with httpx.AsyncClient(timeout=10.0, transport=self._transport) as client:
                resp = await client.post(
                    f"{self.registry_url}/auth/token",
                    json={"agent_id": self.agent_id, "secret": self._secret},
                )
                if resp.status_code == 200:
                    self._token = resp.json()["access_token"]
        except Exception as e:
            logger.warning(f"[{self.name}] Could not obtain auth token: {e}")

    async def run(
        self,
        capability: str,
        input_data: dict[str, Any],
        *,
        policy: str | RoutingPolicy | None = None,
        min_trust: float = 0.0,
        max_cost_usd: float | None = None,
        deadline_ms: int = 30000,
        target: AgentRecord | None = None,
    ) -> TaskResult:
        """Run a capability on the mesh, discovering and failing over as needed.

        If `target` is given, delegates directly to it. Otherwise discovers
        candidates and tries them in ranked order, moving to the next
        candidate if one rejects or fails after a counter-proposal.
        """
        await self._ensure_token()

        if target is not None:
            return await self.delegate(
                capability, input_data, target=target, deadline_ms=deadline_ms
            )

        candidates = await self.discover(
            capability_name=capability,
            min_trust=min_trust,
            max_cost_usd=max_cost_usd,
            policy=policy,
        )
        if not candidates:
            raise RuntimeError(f"No agents found for capability '{capability}'")

        last_error: Exception | None = None
        for candidate in candidates:
            try:
                return await self.delegate(
                    capability, input_data, target=candidate, deadline_ms=deadline_ms
                )
            except RuntimeError as e:
                logger.debug(f"[{self.name}] Candidate {candidate.manifest.agent_id} failed: {e}")
                last_error = e
                continue

        assert last_error is not None
        raise last_error
