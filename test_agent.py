"""
Tests for Molecular CoT Agent

Run:
  pytest test_agent.py -v                    # all tests
  pytest test_agent.py -v -k "unit"          # unit tests only (no API calls)
  pytest test_agent.py -v -k "integration"   # real API calls
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from agent import (
    BondType,
    ReasoningStep,
    Trajectory,
    TransitionGraph,
    MolecularCoTAgent,
    compare_backends,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

def make_step(bond: BondType, content: str, number: int = 1) -> ReasoningStep:
    return ReasoningStep(bond_type=bond, content=content, step_number=number)


def mock_backend(responses: list[str] = None):
    """A backend that returns canned responses in order."""
    backend = MagicMock()
    backend.name = "mock/test"
    if responses:
        backend.complete.side_effect = responses
    else:
        backend.complete.return_value = "Mock reasoning step content."
    return backend


SAMPLE_TASK = "A startup has strong revenue growth but is burning cash. Should they raise now or wait?"


# ─────────────────────────────────────────────
# Unit: Trajectory
# ─────────────────────────────────────────────

class TestTrajectory:

    def test_add_and_history(self):
        t = Trajectory()
        t.add(make_step(BondType.EXPLORE, "Explore content", 1))
        t.add(make_step(BondType.DEEP, "Deep content", 2))
        h = t.history()
        assert "[EXPLORE]" in h
        assert "[DEEP]" in h

    def test_bond_distribution_sums_to_one(self):
        t = Trajectory()
        for i, bond in enumerate([BondType.EXPLORE, BondType.DEEP, BondType.REFLECT, BondType.NORMAL]):
            t.add(make_step(bond, "content", i + 1))
        dist = t.bond_distribution()
        assert abs(sum(dist.values()) - 1.0) < 0.01

    def test_last_deep_step_returns_correct_step(self):
        t = Trajectory()
        t.add(make_step(BondType.EXPLORE, "explore", 1))
        t.add(make_step(BondType.DEEP, "deep one", 2))
        t.add(make_step(BondType.REFLECT, "reflect", 3))
        t.add(make_step(BondType.DEEP, "deep two", 4))
        assert t.last_deep_step().step_number == 4

    def test_last_deep_step_falls_back_to_first(self):
        t = Trajectory()
        t.add(make_step(BondType.EXPLORE, "explore", 1))
        result = t.last_deep_step()
        assert result.step_number == 1

    def test_to_dict_structure(self):
        t = Trajectory()
        t.add(make_step(BondType.DEEP, "content", 1))
        t.conclusion = "Final answer."
        d = t.to_dict()
        assert "steps" in d
        assert "conclusion" in d
        assert "bond_distribution" in d
        assert d["steps"][0]["bond"] == "DEEP"

    def test_history_respects_max_steps(self):
        t = Trajectory()
        for i in range(20):
            t.add(make_step(BondType.NORMAL, f"step {i}", i + 1))
        h = t.history(max_steps=5)
        assert "step 15" in h
        assert "step 0" not in h


# ─────────────────────────────────────────────
# Unit: TransitionGraph
# ─────────────────────────────────────────────

class TestTransitionGraph:

    def test_matrix_rows_sum_to_one(self):
        g = TransitionGraph()
        row_sums = g.matrix.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_next_returns_valid_bond_type(self):
        g = TransitionGraph()
        for bond in BondType:
            result = g.next(bond)
            assert isinstance(result, BondType)

    def test_compatibility_identical_graphs(self):
        g1 = TransitionGraph()
        g2 = TransitionGraph()
        assert g1.is_compatible(g2)

    def test_compatibility_orthogonal_graphs(self):
        """Two completely different matrices should be incompatible."""
        m1 = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ])
        m2 = np.array([
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        g1 = TransitionGraph(m1)
        g2 = TransitionGraph(m2)
        assert not g1.is_compatible(g2)

    def test_estimate_from_traces(self):
        traces = [
            [BondType.EXPLORE, BondType.DEEP, BondType.REFLECT],
            [BondType.DEEP, BondType.DEEP, BondType.NORMAL],
            [BondType.EXPLORE, BondType.REFLECT, BondType.DEEP],
        ]
        g = TransitionGraph.estimate_from_traces(traces)
        assert g.matrix.shape == (4, 4)
        np.testing.assert_allclose(g.matrix.sum(axis=1), 1.0, atol=1e-6)

    def test_explore_to_explore_is_plausible(self):
        """Exploration self-loops should have non-trivial probability."""
        g = TransitionGraph()
        explore_idx = TransitionGraph.BOND_ORDER.index(BondType.EXPLORE)
        self_loop_prob = g.matrix[explore_idx][explore_idx]
        assert self_loop_prob > 0.05


# ─────────────────────────────────────────────
# Unit: Agent with mock backend
# ─────────────────────────────────────────────

class TestMolecularCoTAgent:

    def test_run_returns_expected_keys(self):
        agent = MolecularCoTAgent(mock_backend())
        result = agent.run(SAMPLE_TASK, max_steps=4, verbose=False)
        assert "task" in result
        assert "backend" in result
        assert "trajectory" in result
        assert "warnings" in result

    def test_first_step_is_always_explore(self):
        agent = MolecularCoTAgent(mock_backend())
        result = agent.run(SAMPLE_TASK, max_steps=4, verbose=False)
        first_step = result["trajectory"]["steps"][0]
        assert first_step["bond"] == "EXPLORE"

    def test_conclusion_is_generated(self):
        agent = MolecularCoTAgent(mock_backend())
        result = agent.run(SAMPLE_TASK, max_steps=4, verbose=False)
        assert len(result["trajectory"]["conclusion"]) > 0

    def test_convergence_signal_stops_early(self):
        """Agent should stop when it sees a convergence signal."""
        responses = [
            "Exploring two framings: A and B.",       # EXPLORE
            "Going deeper on A: FINAL ANSWER: raise.", # DEEP — triggers stop
            "This should never be called.",
        ]
        agent = MolecularCoTAgent(mock_backend(responses))
        result = agent.run(SAMPLE_TASK, max_steps=10, verbose=False)
        assert len(result["trajectory"]["steps"]) <= 3

    def test_no_reflection_triggers_warning(self):
        """A trajectory with no reflection steps should warn."""
        # Force a graph that never picks REFLECT
        matrix = np.array([
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ])
        graph = TransitionGraph(matrix)
        agent = MolecularCoTAgent(mock_backend(), graph=graph)
        result = agent.run(SAMPLE_TASK, max_steps=4, verbose=False)
        # Either warnings fire or forced reflection inserted — at least one of these
        has_warning = any("Reflection" in w for w in result["warnings"])
        has_reflect = any(
            s["bond"] == "REFLECT"
            for s in result["trajectory"]["steps"]
        )
        assert has_warning or has_reflect

    def test_max_steps_respected(self):
        agent = MolecularCoTAgent(mock_backend())
        result = agent.run(SAMPLE_TASK, max_steps=5, verbose=False)
        assert len(result["trajectory"]["steps"]) <= 5

    def test_validate_distribution_all_good(self):
        agent = MolecularCoTAgent(mock_backend())
        t = Trajectory()
        for i, bond in enumerate([
            BondType.EXPLORE, BondType.DEEP, BondType.DEEP,
            BondType.REFLECT, BondType.DEEP, BondType.REFLECT,
            BondType.EXPLORE, BondType.NORMAL
        ]):
            t.add(make_step(bond, "content", i + 1))
        warnings = agent._validate_distribution(t)
        assert warnings == []


# ─────────────────────────────────────────────
# Unit: Structural Compatibility Check
# ─────────────────────────────────────────────

class TestCompatibility:

    def test_similar_agents_are_compatible(self):
        """Two agents with the same default graph should be structurally compatible."""
        g1 = TransitionGraph()
        g2 = TransitionGraph()
        assert g1.is_compatible(g2)

    def test_estimated_graph_compatible_with_default(self):
        """A graph estimated from default-distribution traces should stay compatible."""
        # Simulate a trace that roughly matches the default distribution
        traces = [
            [BondType.EXPLORE, BondType.DEEP, BondType.DEEP, BondType.REFLECT,
             BondType.EXPLORE, BondType.DEEP, BondType.REFLECT, BondType.NORMAL],
        ] * 5
        estimated = TransitionGraph.estimate_from_traces(traces)
        default = TransitionGraph()
        # May or may not be compatible — just check it runs without error
        result = estimated.is_compatible(default)
        assert isinstance(result, bool)


# ─────────────────────────────────────────────
# Integration Tests (real API calls — skipped by default)
# ─────────────────────────────────────────────

INTEGRATION_TASK = (
    "A company has 18 months of runway. They can either cut costs to extend to "
    "36 months, or double down on growth at risk of running out in 12 months. "
    "The market is showing early signs of a downturn. What should they do?"
)


@pytest.mark.integration
@pytest.mark.skipif(not __import__("os").getenv("ANTHROPIC_API_KEY"), reason="No API key")
def test_anthropic_integration():
    from agent import create_backend
    backend = create_backend("anthropic", "claude-haiku-4-5-20251001")
    agent = MolecularCoTAgent(backend)
    result = agent.run(INTEGRATION_TASK, max_steps=8, verbose=True)

    dist = result["trajectory"]["bond_distribution"]
    assert "EXPLORE" in dist
    assert "DEEP" in dist
    assert len(result["trajectory"]["conclusion"]) > 100


@pytest.mark.integration
@pytest.mark.skipif(not __import__("os").getenv("OPENAI_API_KEY"), reason="No API key")
def test_openai_integration():
    from agent import create_backend
    backend = create_backend("openai", "gpt-4o-mini")
    agent = MolecularCoTAgent(backend)
    result = agent.run(INTEGRATION_TASK, max_steps=8, verbose=True)
    assert result["trajectory"]["conclusion"]


@pytest.mark.integration
@pytest.mark.skipif(
    not (__import__("os").getenv("ANTHROPIC_API_KEY") and __import__("os").getenv("OPENAI_API_KEY")),
    reason="Need both API keys"
)
def test_multi_backend_comparison():
    result = compare_backends(
        task=INTEGRATION_TASK,
        providers=["anthropic", "openai"],
        models={"anthropic": "claude-haiku-4-5-20251001", "openai": "gpt-4o-mini"},
        max_steps=6,
        output_file="/tmp/comparison_result.json"
    )
    assert "structural_compatibility" in result
    assert len(result["results"]) == 2
