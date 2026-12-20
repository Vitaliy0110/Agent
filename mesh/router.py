"""Task Router — finds the best agent for a given task.

Dual matching strategy:
1. Exact match on capability name  → match_score = 1.0
2. Semantic similarity on capability descriptions via sentence-transformers
3. Tag overlap as a soft boost on top of semantic similarity

Results are ranked by a composite score:

  match_score    = semantic_similarity * 0.85 + tag_overlap * 0.15
  effective_trust = trust_score weighted by interaction volume
                   (new agents start humble; full trust after ~10 tasks)

  composite = match_score * w_match + effective_trust * w_trust
            + availability * w_avail + cost_factor * w_cost

Where the weights (w_match, w_trust, w_avail, w_cost) come from — in order
of precedence:

  1. query.policy           — explicit override from the caller
  2. matched capability's default policy  — declared by the agent via
     @capability(..., policy=...)
  3. legacy _dynamic_weights(query)  — base weights (match=.40 trust=.30
     avail=.15 cost=.15) nudged by max_latency_ms / max_cost_usd, unchanged
     from pre-policy behavior

Because policy resolution happens per-candidate (a capability's default
policy can differ agent to agent), different candidates in the same
discovery call may be scored with different weight vectors. This is
intentional: each capability owner declares how it wants to be routed,
and every weight vector sums to 1.0 over factors in [0, 1], so cross-
candidate ranking stays meaningful.

When no policy is in effect anywhere (the common case for existing
deployments), scoring is bit-identical to the pre-policy implementation.
"""

from __future__ import annotations

import asyncio
import functools
import urllib.parse
from typing import Any, NamedTuple

import numpy as np
from sentence_transformers import SentenceTransformer

from .models import (
    AgentRecord,
    AgentStatus,
    DiscoveryQuery,
    RoutingPolicy,
    resolve_routing_policy,
)


class _IndexedCapability(NamedTuple):
    name: str
    description: str
    embedding: Any
    cost_per_call_usd: float | None
    avg_latency_ms: float | None
    policy: str | RoutingPolicy | None


class TaskRouter:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model: SentenceTransformer | None = None
        self._model_name = model_name

        self._index: dict[str, list[_IndexedCapability]] = {}

    def _ensure_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)

    async def _encode(self, text: str) -> Any:
        """Run model.encode() in a thread so it doesn't block the event loop."""
        self._ensure_model()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, functools.partial(self._model.encode, text, normalize_embeddings=True)
        )

    async def index_agent(self, record: AgentRecord):
        """Index an agent's capabilities for semantic search."""
        entries = []
        for cap in record.manifest.capabilities:
            text = f"{cap.name}: {cap.description}"
            embedding = await self._encode(text)
            entries.append(
                _IndexedCapability(
                    cap.name, cap.description, embedding,
                    cap.cost_per_call_usd, cap.avg_latency_ms, cap.policy,
                )
            )

        self._index[record.manifest.agent_id] = entries

    def remove_agent(self, agent_id: str):
        """Remove an agent from the search index."""
        self._index.pop(agent_id, None)

    @staticmethod
    def _dynamic_weights(query: DiscoveryQuery) -> tuple[float, float, float, float]:
        """Compute routing weights based on what the caller signals they care about.

        Base: match=0.40  trust=0.30  availability=0.15  cost=0.15
        When max_latency_ms is set, availability matters more (latency-sensitive).
        When max_cost_usd is set, cost matters more (budget-sensitive).
        Weights always sum to 1.0.
        """
        w_match = 0.40
        w_trust = 0.30
        w_avail = 0.15
        w_cost  = 0.15

        if query.max_latency_ms is not None:
            w_avail += 0.10
            w_trust -= 0.10

        if query.max_cost_usd is not None:
            w_cost  += 0.10
            w_trust -= 0.10

        return w_match, w_trust, w_avail, w_cost

    @staticmethod
    def _effective_trust(record: AgentRecord) -> float:
        """Confidence-weighted trust score.

        New agents (few completed tasks) are discounted so a high trust score
        from a single lucky task doesn't dominate over a proven agent.
        Agents with 0 tasks get 30% of face-value trust (avoids a cold-start cliff).
        Full face-value trust is reached at ~10 completed tasks.
        """
        confidence = min(record.tasks_completed / 10.0, 1.0)
        return record.trust_score * confidence + record.trust_score * 0.3 * (1.0 - confidence)

    async def match(
        self,
        query: DiscoveryQuery,
        candidates: list[AgentRecord],
        task_counts: dict[str, int] | None = None,
    ) -> list[AgentRecord]:
        """Find and rank agents matching a discovery query.

        Returns up to query.top_k agents, sorted by composite score.
        """
        # security: limit input length to prevent DoS via huge embeddings
        if query.capability_description and len(query.capability_description) > 1000:
            query = query.model_copy(update={"capability_description": query.capability_description[:1000]})

        # Encode query once — reused for every candidate capability comparison
        query_emb = None
        if query.capability_description:
            query_emb = await self._encode(query.capability_description)

        query_policy = resolve_routing_policy(query.policy)
        legacy_weights = self._dynamic_weights(query)

        # Pass 1: match/trust/availability/cost-basis per candidate, plus the
        # policy each candidate resolves to (for cost-factor normalization below).
        Candidate = tuple[AgentRecord, float, float, float, float | None, RoutingPolicy | None]
        pass1: list[Candidate] = []
        min_cost_seen: float | None = None
        max_cost_seen: float | None = None

        for record in candidates:
            agent_id = record.manifest.agent_id

            if record.status == AgentStatus.OFFLINE:
                continue

            if agent_id not in self._index:
                continue

            # Tags: soft overlap score (0.0–1.0) used to boost match_score
            # No longer a hard filter — partial overlap still contributes
            tag_overlap = 0.0
            if query.tags and record.manifest.tags:
                matched_tags = len(set(query.tags) & set(record.manifest.tags))
                tag_overlap = matched_tags / len(query.tags)
            elif query.tags and not record.manifest.tags:
                # Caller specified tags but agent has none — small penalty
                tag_overlap = 0.0

            best_semantic = 0.0
            best_cost: float | None = None
            exact_hit = False
            matched_policy: str | RoutingPolicy | None = None

            for cap in self._index[agent_id]:
                cap_name, _cap_desc, cap_emb, cap_cost, cap_latency, cap_policy = cap

                # Cost filter: skip capability if it exceeds budget
                if (
                    cap_cost is not None
                    and query.max_cost_usd is not None
                    and cap_cost > query.max_cost_usd
                ):
                    continue

                # Latency filter: skip capability if tracked latency exceeds max
                if (
                    cap_latency is not None
                    and query.max_latency_ms is not None
                    and cap_latency > query.max_latency_ms
                ):
                    continue

                # 1. Exact name match — always wins
                if query.capability_name and query.capability_name == cap_name:
                    exact_hit = True
                    if cap_cost is not None:
                        best_cost = cap_cost
                    matched_policy = cap_policy
                    continue

                # 2. Semantic similarity
                if query_emb is not None:
                    similarity = float(np.dot(query_emb, cap_emb))
                    if similarity > best_semantic:
                        best_semantic = similarity
                        matched_policy = cap_policy

                # 3. Partial name match fallback
                if query.capability_name and query.capability_name in cap_name:
                    if best_semantic < 0.7:
                        best_semantic = 0.7
                        matched_policy = cap_policy

                if cap_cost is not None:
                    best_cost = cap_cost

            # Compute match_score: exact hit = 1.0, otherwise blend semantic + tag overlap
            if exact_hit:
                match_score = 1.0
            else:
                if best_semantic < 0.3:
                    continue
                match_score = best_semantic * 0.85 + tag_overlap * 0.15

            effective_policy = query_policy or resolve_routing_policy(matched_policy)

            # Trust floor: query floor and (if a policy applies) the policy's own floor
            trust_floor = query.min_trust_score
            if effective_policy is not None and effective_policy.min_trust is not None:
                trust_floor = max(trust_floor, effective_policy.min_trust)
            if record.trust_score < trust_floor:
                continue

            # Availability: live task load + degraded penalty
            max_tasks = record.manifest.max_concurrent_tasks or 3
            active = (task_counts or {}).get(agent_id, 0)
            availability = max(0.0, 1.0 - (active / max_tasks))
            if record.status == AgentStatus.DEGRADED:
                availability *= 0.3

            effective_trust = self._effective_trust(record)

            if best_cost is not None:
                max_cost_seen = best_cost if max_cost_seen is None else max(max_cost_seen, best_cost)
                min_cost_seen = best_cost if min_cost_seen is None else min(min_cost_seen, best_cost)

            pass1.append((record, match_score, effective_trust, availability, best_cost, effective_policy))

        # Pass 2: cost factor + composite score.
        # Legacy path (no policy anywhere) is bit-identical to pre-policy behavior.
        scored: list[tuple[float, AgentRecord]] = []
        for record, match_score, effective_trust, availability, best_cost, effective_policy in pass1:
            if effective_policy is None:
                if query.max_cost_usd and query.max_cost_usd > 0 and best_cost is not None:
                    cost_factor = 1.0 - min(best_cost / query.max_cost_usd, 1.0)
                else:
                    cost_factor = 1.0
                w_match, w_trust, w_avail, w_cost = legacy_weights
            else:
                if query.max_cost_usd and query.max_cost_usd > 0 and best_cost is not None:
                    cost_factor = 1.0 - min(best_cost / query.max_cost_usd, 1.0)
                elif best_cost is None:
                    cost_factor = 0.5
                elif max_cost_seen is not None and min_cost_seen is not None and max_cost_seen > min_cost_seen:
                    cost_factor = 1.0 - (best_cost - min_cost_seen) / (max_cost_seen - min_cost_seen)
                else:
                    # Only one distinct declared cost in the candidate set — no
                    # relative signal to rank on, so nobody is penalised for cost.
                    cost_factor = 1.0
                w_match = effective_policy.match_weight
                w_trust = effective_policy.trust_weight
                w_avail = effective_policy.availability_weight
                w_cost = effective_policy.cost_weight

            composite = (
                match_score    * w_match
                + effective_trust * w_trust
                + availability    * w_avail
                + cost_factor     * w_cost
            )
            scored.append((composite, record))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Diversity re-ranking: iteratively select candidates, penalising any
        # remaining candidate whose host was already selected. A second agent on
        # the same host must score 0.15 higher than a fresh-host candidate to win.
        selected: list[AgentRecord] = []
        selected_hosts: set[str] = set()
        remaining = list(scored)

        while len(selected) < query.top_k and remaining:
            penalised = [
                (
                    score - (0.15 if (urllib.parse.urlparse(r.manifest.endpoint).hostname or "") in selected_hosts else 0.0),
                    r,
                )
                for score, r in remaining
            ]
            penalised.sort(key=lambda x: x[0], reverse=True)
            _, best = penalised[0]
            selected.append(best)
            selected_hosts.add(urllib.parse.urlparse(best.manifest.endpoint).hostname or "")
            remaining = [(s, r) for s, r in remaining if r is not best]

        return selected
