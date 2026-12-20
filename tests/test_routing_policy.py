"""Tests for routing policies: RoutingPolicy model, presets, precedence, router behavior."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mesh.models import (
    ROUTING_POLICY_PRESETS,
    AgentManifest,
    AgentRecord,
    CapabilitySchema,
    DiscoveryQuery,
    RoutingPolicy,
    resolve_routing_policy,
)
from mesh.router import TaskRouter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_record(
    agent_id: str,
    caps: list[tuple[str, str]],
    trust_score: float = 0.5,
    cost: float | None = None,
    policy: str | RoutingPolicy | None = None,
    tasks_completed: int = 20,
    max_concurrent_tasks: int = 3,
) -> AgentRecord:
    capabilities = [
        CapabilitySchema(name=n, description=d, cost_per_call_usd=cost, policy=policy)
        for n, d in caps
    ]
    manifest = AgentManifest(
        agent_id=agent_id,
        name=agent_id,
        endpoint="ws://localhost:9000",
        capabilities=capabilities,
        max_concurrent_tasks=max_concurrent_tasks,
    )
    record = AgentRecord(manifest=manifest, trust_score=trust_score)
    record.tasks_completed = tasks_completed
    return record


# ---------------------------------------------------------------------------
# RoutingPolicy model
# ---------------------------------------------------------------------------

class TestRoutingPolicyModel:
    def test_default_weights_sum_to_one(self):
        policy = RoutingPolicy()
        total = (
            policy.match_weight + policy.trust_weight
            + policy.availability_weight + policy.cost_weight
        )
        assert abs(total - 1.0) < 1e-9

    def test_custom_weights_valid(self):
        policy = RoutingPolicy(
            match_weight=0.5, trust_weight=0.3, availability_weight=0.1, cost_weight=0.1
        )
        assert policy.match_weight == 0.5

    def test_weights_not_summing_to_one_raises(self):
        with pytest.raises(ValidationError):
            RoutingPolicy(
                match_weight=0.9, trust_weight=0.9, availability_weight=0.0, cost_weight=0.0
            )

    def test_negative_weight_raises(self):
        with pytest.raises(ValidationError):
            RoutingPolicy(match_weight=-0.1, trust_weight=0.5, availability_weight=0.3, cost_weight=0.3)

    def test_all_presets_valid(self):
        for name, policy in ROUTING_POLICY_PRESETS.items():
            total = (
                policy.match_weight + policy.trust_weight
                + policy.availability_weight + policy.cost_weight
            )
            assert abs(total - 1.0) < 1e-9, f"preset {name} weights don't sum to 1.0"

    def test_resolve_preset_name(self):
        assert resolve_routing_policy("quality") is ROUTING_POLICY_PRESETS["quality"]

    def test_resolve_none_returns_none(self):
        assert resolve_routing_policy(None) is None

    def test_resolve_instance_passthrough(self):
        custom = RoutingPolicy(match_weight=0.25, trust_weight=0.25, availability_weight=0.25, cost_weight=0.25)
        assert resolve_routing_policy(custom) is custom

    def test_resolve_unknown_preset_raises(self):
        with pytest.raises(ValueError, match="Unknown routing policy"):
            resolve_routing_policy("nonexistent")

    def test_cost_preset_has_min_trust_floor(self):
        assert ROUTING_POLICY_PRESETS["cost"].min_trust == 0.4


class TestPolicyFieldValidation:
    def test_capability_schema_no_policy_validates(self):
        """Backward compat: capabilities without a policy still validate."""
        cap = CapabilitySchema(name="x", description="y")
        assert cap.policy is None

    def test_capability_schema_unknown_preset_raises(self):
        with pytest.raises(ValidationError):
            CapabilitySchema(name="x", description="y", policy="not-a-real-preset")

    def test_capability_schema_valid_preset_name(self):
        cap = CapabilitySchema(name="x", description="y", policy="quality")
        assert cap.policy == "quality"

    def test_capability_schema_inline_custom_policy(self):
        custom = RoutingPolicy(match_weight=0.5, trust_weight=0.2, availability_weight=0.2, cost_weight=0.1)
        cap = CapabilitySchema(name="x", description="y", policy=custom)
        assert isinstance(cap.policy, RoutingPolicy)

    def test_discovery_query_no_policy_validates(self):
        query = DiscoveryQuery(capability_name="x")
        assert query.policy is None

    def test_discovery_query_unknown_preset_raises(self):
        with pytest.raises(ValidationError):
            DiscoveryQuery(capability_name="x", policy="bogus")

    def test_manifest_json_roundtrip_string_preset(self):
        cap = CapabilitySchema(name="x", description="y", policy="speed")
        restored = CapabilitySchema.model_validate_json(cap.model_dump_json())
        assert restored.policy == "speed"

    def test_manifest_json_roundtrip_custom_policy(self):
        custom = RoutingPolicy(match_weight=0.4, trust_weight=0.3, availability_weight=0.2, cost_weight=0.1)
        cap = CapabilitySchema(name="x", description="y", policy=custom)
        restored = CapabilitySchema.model_validate_json(cap.model_dump_json())
        assert isinstance(restored.policy, RoutingPolicy)
        assert restored.policy.match_weight == 0.4


# ---------------------------------------------------------------------------
# Router: preset behavior
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestPolicyRoutingBehavior:
    async def test_quality_prefers_busy_high_trust_over_idle_low_trust(self):
        router = TaskRouter()
        busy_high_trust = _make_record(
            "agent-busy-hi", [("analyze_csv", "Analyze CSV data")], trust_score=0.9
        )
        idle_low_trust = _make_record(
            "agent-idle-lo", [("analyze_csv", "Analyze CSV data")], trust_score=0.5
        )
        await router.index_agent(busy_high_trust)
        await router.index_agent(idle_low_trust)

        task_counts = {"agent-busy-hi": 3, "agent-idle-lo": 0}
        query = DiscoveryQuery(capability_name="analyze_csv", policy="quality", top_k=5)
        results = await router.match(query, [busy_high_trust, idle_low_trust], task_counts=task_counts)
        assert results[0].manifest.agent_id == "agent-busy-hi"

    async def test_speed_flips_the_same_pair(self):
        """Same two agents as above, but under 'speed' the idle one should win."""
        router = TaskRouter()
        busy_high_trust = _make_record(
            "agent-busy-hi2", [("analyze_csv", "Analyze CSV data")], trust_score=0.9
        )
        idle_low_trust = _make_record(
            "agent-idle-lo2", [("analyze_csv", "Analyze CSV data")], trust_score=0.5
        )
        await router.index_agent(busy_high_trust)
        await router.index_agent(idle_low_trust)

        task_counts = {"agent-busy-hi2": 3, "agent-idle-lo2": 0}
        query = DiscoveryQuery(capability_name="analyze_csv", policy="speed", top_k=5)
        results = await router.match(query, [busy_high_trust, idle_low_trust], task_counts=task_counts)
        assert results[0].manifest.agent_id == "agent-idle-lo2"

    async def test_cost_prefers_cheapest_without_budget_set(self):
        """cost preset should normalize within the candidate set even with no max_cost_usd."""
        router = TaskRouter()
        cheap = _make_record(
            "agent-cheap-pol", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=0.001
        )
        pricey = _make_record(
            "agent-pricey-pol", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=0.02
        )
        await router.index_agent(cheap)
        await router.index_agent(pricey)

        query = DiscoveryQuery(capability_name="analyze_csv", policy="cost", top_k=5)
        results = await router.match(query, [cheap, pricey])
        assert results[0].manifest.agent_id == "agent-cheap-pol"

    async def test_cost_excludes_agent_below_min_trust_floor(self):
        """The cost preset's min_trust=0.4 floor excludes low-trust agents."""
        router = TaskRouter()
        low_trust = _make_record(
            "agent-low-trust-cost", [("analyze_csv", "Analyze CSV data")], trust_score=0.3, cost=0.001
        )
        ok_trust = _make_record(
            "agent-ok-trust-cost", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=0.001
        )
        await router.index_agent(low_trust)
        await router.index_agent(ok_trust)

        query = DiscoveryQuery(capability_name="analyze_csv", policy="cost", top_k=5)
        results = await router.match(query, [low_trust, ok_trust])
        ids = [r.manifest.agent_id for r in results]
        assert "agent-low-trust-cost" not in ids
        assert "agent-ok-trust-cost" in ids

    async def test_unknown_cost_agent_does_not_outrank_declared_cheap(self):
        router = TaskRouter()
        cheap_declared = _make_record(
            "agent-declared-cheap", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=0.001
        )
        unknown_cost = _make_record(
            "agent-unknown-cost", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=None
        )
        await router.index_agent(cheap_declared)
        await router.index_agent(unknown_cost)

        query = DiscoveryQuery(capability_name="analyze_csv", policy="cost", top_k=5)
        results = await router.match(query, [cheap_declared, unknown_cost])
        assert results[0].manifest.agent_id == "agent-declared-cheap"


@pytest.mark.asyncio
class TestPolicyPrecedence:
    async def test_capability_default_policy_used_when_query_has_none(self):
        """Capability declares policy='speed' as its default; query sets no policy."""
        router = TaskRouter()
        busy_high_trust = _make_record(
            "agent-cap-default-busy", [("analyze_csv", "Analyze CSV data")],
            trust_score=0.9, policy="speed",
        )
        idle_low_trust = _make_record(
            "agent-cap-default-idle", [("analyze_csv", "Analyze CSV data")],
            trust_score=0.5, policy="speed",
        )
        await router.index_agent(busy_high_trust)
        await router.index_agent(idle_low_trust)

        task_counts = {"agent-cap-default-busy": 3, "agent-cap-default-idle": 0}
        query = DiscoveryQuery(capability_name="analyze_csv", top_k=5)
        results = await router.match(
            query, [busy_high_trust, idle_low_trust], task_counts=task_counts
        )
        assert results[0].manifest.agent_id == "agent-cap-default-idle"

    async def test_query_policy_overrides_capability_default(self):
        """Capability defaults to 'speed', but the query explicitly asks for 'quality'."""
        router = TaskRouter()
        busy_high_trust = _make_record(
            "agent-override-busy", [("analyze_csv", "Analyze CSV data")],
            trust_score=0.9, policy="speed",
        )
        idle_low_trust = _make_record(
            "agent-override-idle", [("analyze_csv", "Analyze CSV data")],
            trust_score=0.5, policy="speed",
        )
        await router.index_agent(busy_high_trust)
        await router.index_agent(idle_low_trust)

        task_counts = {"agent-override-busy": 3, "agent-override-idle": 0}
        query = DiscoveryQuery(capability_name="analyze_csv", policy="quality", top_k=5)
        results = await router.match(
            query, [busy_high_trust, idle_low_trust], task_counts=task_counts
        )
        assert results[0].manifest.agent_id == "agent-override-busy"

    async def test_custom_routing_policy_instance_in_query(self):
        """A fully custom RoutingPolicy instance works the same as a preset name."""
        router = TaskRouter()
        cheap = _make_record(
            "agent-custom-cheap", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=0.001
        )
        pricey = _make_record(
            "agent-custom-pricey", [("analyze_csv", "Analyze CSV data")], trust_score=0.5, cost=0.02
        )
        await router.index_agent(cheap)
        await router.index_agent(pricey)

        cost_heavy = RoutingPolicy(
            match_weight=0.2, trust_weight=0.1, availability_weight=0.1, cost_weight=0.6
        )
        query = DiscoveryQuery(capability_name="analyze_csv", policy=cost_heavy, top_k=5)
        results = await router.match(query, [cheap, pricey])
        assert results[0].manifest.agent_id == "agent-custom-cheap"

    async def test_different_capability_defaults_scored_independently(self):
        """Two candidates with different capability-default policies each use their own weights.

        Both agents have identical trust and cost, but agent-quality-default is
        heavily loaded (bad availability) while agent-speed-default is idle. Under
        'quality' (availability_weight=0.10) the load barely matters; under
        'speed' (availability_weight=0.55) idleness is decisive. Scoring each
        agent under its own declared default should let the idle speed-preset
        agent win despite otherwise-identical trust/cost.
        """
        router = TaskRouter()
        loaded_quality_default = _make_record(
            "agent-quality-default", [("analyze_csv", "Analyze CSV data")],
            trust_score=0.5, policy="quality", max_concurrent_tasks=3,
        )
        idle_speed_default = _make_record(
            "agent-speed-default", [("analyze_csv", "Analyze CSV data")],
            trust_score=0.5, policy="speed", max_concurrent_tasks=3,
        )
        await router.index_agent(loaded_quality_default)
        await router.index_agent(idle_speed_default)

        task_counts = {"agent-quality-default": 3, "agent-speed-default": 0}
        query = DiscoveryQuery(capability_name="analyze_csv", top_k=5)
        results = await router.match(
            query, [loaded_quality_default, idle_speed_default], task_counts=task_counts
        )
        assert results[0].manifest.agent_id == "agent-speed-default"


@pytest.mark.asyncio
class TestLegacyRegression:
    async def test_no_policy_anywhere_matches_pre_policy_ranking(self):
        """With no policy set on query or capabilities, ordering matches legacy behavior."""
        router = TaskRouter()
        low = _make_record(
            "agent-legacy-low", [("analyze_csv", "Analyze CSV data")], trust_score=0.3
        )
        high = _make_record(
            "agent-legacy-high", [("analyze_csv", "Analyze CSV data")], trust_score=0.9
        )
        await router.index_agent(low)
        await router.index_agent(high)

        query = DiscoveryQuery(capability_name="analyze_csv", top_k=5)
        results = await router.match(query, [low, high])
        assert results[0].manifest.agent_id == "agent-legacy-high"

    async def test_dynamic_weights_unchanged(self):
        query = DiscoveryQuery(capability_name="analyze_csv", max_latency_ms=1000, max_cost_usd=0.005)
        w_match, w_trust, w_avail, w_cost = TaskRouter._dynamic_weights(query)
        assert w_match == 0.40
        assert abs(w_trust - 0.10) < 1e-9
        assert abs(w_avail - 0.25) < 1e-9
        assert abs(w_cost - 0.25) < 1e-9
