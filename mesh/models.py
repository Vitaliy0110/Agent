"""Core data models for AgentMesh.

These schemas define the protocol: how agents describe themselves,
how they request and deliver work, and how trust is tracked.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Routing Policies
# ---------------------------------------------------------------------------

class RoutingPolicy(BaseModel):
    """Weights the router uses to score candidates for a discovery query.

    Weights must sum to 1.0. `min_trust` (if set) is combined with any
    query-level `min_trust_score` via max() — whichever floor is higher wins.
    """

    match_weight: float = Field(0.40, ge=0.0, le=1.0)
    trust_weight: float = Field(0.30, ge=0.0, le=1.0)
    availability_weight: float = Field(0.15, ge=0.0, le=1.0)
    cost_weight: float = Field(0.15, ge=0.0, le=1.0)
    min_trust: float | None = Field(None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> RoutingPolicy:
        total = self.match_weight + self.trust_weight + self.availability_weight + self.cost_weight
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"routing policy weights must sum to 1.0 (got {total:.3f})")
        return self


ROUTING_POLICY_PRESETS: dict[str, RoutingPolicy] = {
    "balanced": RoutingPolicy(),  # type: ignore[call-arg]
    "quality": RoutingPolicy(  # type: ignore[call-arg]
        match_weight=0.30, trust_weight=0.55, availability_weight=0.10, cost_weight=0.05,
    ),
    "cost": RoutingPolicy(  # type: ignore[call-arg]
        match_weight=0.25, trust_weight=0.15, availability_weight=0.05, cost_weight=0.55,
        min_trust=0.4,
    ),
    "speed": RoutingPolicy(  # type: ignore[call-arg]
        match_weight=0.30, trust_weight=0.10, availability_weight=0.55, cost_weight=0.05,
    ),
}


def resolve_routing_policy(policy: str | RoutingPolicy | None) -> RoutingPolicy | None:
    """Resolve a policy name or RoutingPolicy instance to a RoutingPolicy (or None)."""
    if policy is None or isinstance(policy, RoutingPolicy):
        return policy
    if policy not in ROUTING_POLICY_PRESETS:
        raise ValueError(
            f"Unknown routing policy '{policy}'. Valid presets: {sorted(ROUTING_POLICY_PRESETS)}"
        )
    return ROUTING_POLICY_PRESETS[policy]


def _validate_policy_field(v: str | RoutingPolicy | None) -> str | RoutingPolicy | None:
    if isinstance(v, str):
        resolve_routing_policy(v)  # raises on unknown preset name
    return v


# ---------------------------------------------------------------------------
# Capability & Agent Identity
# ---------------------------------------------------------------------------

class CapabilitySchema(BaseModel):
    """A single capability an agent advertises on the mesh."""

    name: str = Field(..., description="Machine-readable capability name, e.g. 'analyze_csv'")
    description: str = Field(..., description="Human-readable description for semantic matching")
    input_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema describing expected input",
    )
    output_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema describing expected output",
    )
    avg_latency_ms: float | None = Field(None, description="Rolling average execution time")
    cost_per_call_usd: float | None = Field(None, description="Estimated cost per invocation")
    policy: str | RoutingPolicy | None = Field(
        None, description="Default routing policy for this capability: preset name or custom RoutingPolicy"
    )

    @field_validator("cost_per_call_usd")
    @classmethod
    def validate_cost_per_call(cls, v):
        if v is not None and v < 0:
            raise ValueError("cost_per_call_usd must be non-negative")
        return v

    @field_validator("policy")
    @classmethod
    def validate_policy(cls, v):
        return _validate_policy_field(v)


class AgentManifest(BaseModel):
    """The full identity + capability manifest an agent registers with."""

    agent_id: str = Field(default_factory=lambda: f"agent-{uuid.uuid4().hex[:8]}")
    # security: enforce max lengths to prevent registry bloat and injection via oversized strings
    name: str = Field(..., max_length=128)
    version: str = "0.1.0"
    description: str = Field("", max_length=1024)
    capabilities: list[CapabilitySchema] = Field(default_factory=list)
    mcp_servers: list[str] = Field(default_factory=list, description="Connected MCP server names")
    max_concurrent_tasks: int = 3
    endpoint: str = Field(..., description="WebSocket URL where this agent listens")
    tags: list[str] = Field(default_factory=list)


class AgentStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    OFFLINE = "offline"


class AgentRecord(BaseModel):
    """Internal registry record — manifest + runtime state."""

    manifest: AgentManifest
    trust_score: float = 0.5
    status: AgentStatus = AgentStatus.HEALTHY
    registered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_heartbeat: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tasks_completed: int = 0
    tasks_failed: int = 0


# ---------------------------------------------------------------------------
# Task Delegation Protocol
# ---------------------------------------------------------------------------

class TaskStatus(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    COUNTERED = "countered"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class TaskRequest(BaseModel):
    """A request from one agent to another to perform a task."""

    task_id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    capability: str = Field(..., description="Name of the capability being requested")
    input_data: dict[str, Any] = Field(default_factory=dict)
    requester_id: str = Field(..., description="agent_id of the requesting agent")
    target_id: str | None = Field(None, description="Specific agent to target, or None for auto-route")
    deadline_ms: int = Field(30000, description="Max time allowed for task completion")
    priority: int = Field(1, ge=1, le=5, description="1=lowest, 5=highest")
    context: str = Field("", description="Additional context for the agent")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class NegotiationResponse(BaseModel):
    """Response to a TaskRequest during the negotiation phase."""

    task_id: str
    responder_id: str
    status: TaskStatus
    estimated_latency_ms: int | None = None
    counter_proposal: dict[str, Any] | None = Field(
        None,
        description="If status=countered, what the agent needs instead",
    )
    reason: str | None = Field(None, description="Why rejected or countered")


class TaskResult(BaseModel):
    """The final output of a completed (or failed) task."""

    task_id: str
    executor_id: str
    status: TaskStatus  # completed | failed
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    tokens_used: int = 0
    execution_time_ms: int = 0
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ---------------------------------------------------------------------------
# Trust & Reputation
# ---------------------------------------------------------------------------

class TrustUpdate(BaseModel):
    """Submitted after a task completes to update an agent's trust score."""

    agent_id: str
    task_id: str
    success: bool
    quality_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="How good was the output? 0=terrible, 1=perfect",
    )
    latency_ms: int
    reviewer_id: str


# ---------------------------------------------------------------------------
# Trace / Observability
# ---------------------------------------------------------------------------

class TraceEventType(StrEnum):
    REQUEST_SENT = "request_sent"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    COUNTERED = "countered"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"


class TraceEvent(BaseModel):
    """A single event in a cross-agent workflow trace."""

    trace_id: str = Field(default_factory=lambda: f"trace-{uuid.uuid4().hex[:8]}")
    task_id: str = Field(..., max_length=64)
    event_type: TraceEventType
    from_agent: str = Field(..., max_length=128)
    to_agent: str = Field(..., max_length=128)
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

class DiscoveryQuery(BaseModel):
    """Query the mesh to find agents with matching capabilities."""

    capability_name: str | None = None
    capability_description: str | None = Field(
        None, description="Free-text description for semantic matching"
    )
    min_trust_score: float = 0.0
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None
    tags: list[str] = Field(default_factory=list)
    top_k: int = Field(5, ge=1, le=20)
    policy: str | RoutingPolicy | None = Field(
        None, description="Routing policy for this query: preset name or custom RoutingPolicy. "
        "Overrides any capability-level default policy."
    )

    @field_validator("max_cost_usd")
    @classmethod
    def validate_max_cost(cls, v):
        if v is not None and v < 0:
            raise ValueError("max_cost_usd must be non-negative")
        return v

    @field_validator("policy")
    @classmethod
    def validate_policy(cls, v):
        return _validate_policy_field(v)


class DiscoveryResult(BaseModel):
    """Ranked list of agents matching a discovery query."""

    agents: list[AgentRecord]
    query: DiscoveryQuery
    matched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    applied_policy: str | None = Field(
        None, description="Policy preset name applied at query level, 'custom' for inline "
        "RoutingPolicy, or None if no query-level policy was set"
    )
