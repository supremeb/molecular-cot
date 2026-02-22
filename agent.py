"""
Molecular Chain-of-Thought Agent
Based on: "The Molecular Structure of Thought" (Chen et al., 2026)

Supports: Anthropic, OpenAI, Google Gemini, Ollama (local)
"""

import os
import json
import re
from pathlib import Path
import numpy as np

# Load .env if present
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import Optional
from abc import ABC, abstractmethod


# ─────────────────────────────────────────────
# Core Types
# ─────────────────────────────────────────────

class BondType(Enum):
    EXPLORE = "EXPLORE"
    DEEP = "DEEP"
    REFLECT = "REFLECT"
    NORMAL = "NORMAL"


@dataclass
class ReasoningStep:
    bond_type: BondType
    content: str
    step_number: int
    reflects_on: Optional[int] = None  # Step number this reflection targets


@dataclass
class Trajectory:
    steps: list[ReasoningStep] = field(default_factory=list)
    conclusion: str = ""

    def add(self, step: ReasoningStep):
        self.steps.append(step)

    def history(self, max_steps: int = 10) -> str:
        recent = self.steps[-max_steps:]
        lines = []
        for s in recent:
            prefix = f"[{s.bond_type.value}]"
            if s.reflects_on is not None:
                prefix += f" (re: step {s.reflects_on})"
            lines.append(f"Step {s.step_number} {prefix}\n{s.content}")
        return "\n\n".join(lines)

    def bond_distribution(self) -> dict:
        from collections import Counter
        counts = Counter(s.bond_type.value for s in self.steps)
        total = len(self.steps) or 1
        return {k: round(v / total, 2) for k, v in counts.items()}

    def last_deep_step(self) -> Optional[ReasoningStep]:
        for step in reversed(self.steps):
            if step.bond_type == BondType.DEEP:
                return step
        return self.steps[0] if self.steps else None

    def to_dict(self) -> dict:
        return {
            "steps": [
                {
                    "step": s.step_number,
                    "bond": s.bond_type.value,
                    "reflects_on": s.reflects_on,
                    "content": s.content
                }
                for s in self.steps
            ],
            "conclusion": self.conclusion,
            "bond_distribution": self.bond_distribution()
        }


# ─────────────────────────────────────────────
# Transition Graph
# ─────────────────────────────────────────────

class TransitionGraph:
    """
    Markov chain over bond types.
    Default values estimated from R1-class model traces (paper Figure 5).
    Replace with your own by calling estimate_from_traces().
    """

    BOND_ORDER = [BondType.NORMAL, BondType.DEEP, BondType.REFLECT, BondType.EXPLORE]

    def __init__(self, matrix: Optional[np.ndarray] = None):
        raw = matrix if matrix is not None else np.array([
            [0.74, 0.10, 0.05, 0.11],  # From NORMAL
            [0.32, 0.21, 0.10, 0.37],  # From DEEP
            [0.35, 0.10, 0.17, 0.38],  # From REFLECT
            [0.31, 0.11, 0.10, 0.48],  # From EXPLORE
        ])
        self.matrix = raw / raw.sum(axis=1, keepdims=True)

    def next(self, current: BondType) -> BondType:
        idx = self.BOND_ORDER.index(current)
        probs = self.matrix[idx]
        chosen = np.random.choice(len(self.BOND_ORDER), p=probs)
        return self.BOND_ORDER[chosen]

    def is_compatible(self, other: "TransitionGraph", threshold: float = 0.8) -> bool:
        """
        Paper Section 5.2: mixing agents with Pearson < 0.8
        causes structural chaos and performance collapse.
        """
        a = self.matrix.flatten()
        b = other.matrix.flatten()
        r = float(np.corrcoef(a, b)[0, 1])
        return r >= threshold

    @classmethod
    def estimate_from_traces(cls, traces: list[list[BondType]]) -> "TransitionGraph":
        n = len(cls.BOND_ORDER)
        counts = np.ones((n, n))  # Laplace smoothing
        for trace in traces:
            for curr, nxt in zip(trace, trace[1:]):
                i = cls.BOND_ORDER.index(curr)
                j = cls.BOND_ORDER.index(nxt)
                counts[i, j] += 1
        matrix = counts / counts.sum(axis=1, keepdims=True)
        return cls(matrix)


# ─────────────────────────────────────────────
# LLM Backends
# ─────────────────────────────────────────────

class LLMBackend(ABC):
    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class AnthropicBackend(LLMBackend):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model = model

    @property
    def name(self) -> str:
        return f"anthropic/{self.model}"

    def complete(self, prompt: str, system: str = "") -> str:
        kwargs = {
            "model": self.model,
            "max_tokens": 1500,
            "messages": [{"role": "user", "content": prompt}]
        }
        if system:
            kwargs["system"] = system
        response = self.client.messages.create(**kwargs)
        return response.content[0].text


class OpenAIBackend(LLMBackend):
    def __init__(self, model: str = "gpt-4o"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    @property
    def name(self) -> str:
        return f"openai/{self.model}"

    def complete(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1500
        )
        return response.choices[0].message.content


class GeminiBackend(LLMBackend):
    def __init__(self, model: str = "gemini-2.0-flash"):
        import google.generativeai as genai
        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        self.model_name = model
        self.genai = genai

    @property
    def name(self) -> str:
        return f"google/{self.model_name}"

    def complete(self, prompt: str, system: str = "") -> str:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        model = self.genai.GenerativeModel(self.model_name)
        response = model.generate_content(full_prompt)
        return response.text


class OpenRouterBackend(LLMBackend):
    """OpenRouter — access many models via OpenAI-compatible API."""
    def __init__(self, model: str = "qwen/qwen3-30b-a3b"):
        from openai import OpenAI
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            timeout=120.0,
        )
        self.model = model

    @property
    def name(self) -> str:
        return f"openrouter/{self.model}"

    def complete(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=800,
        )
        return response.choices[0].message.content


class OllamaBackend(LLMBackend):
    """Local models via Ollama. Run: ollama pull llama3.1"""
    def __init__(self, model: str = "llama3.1"):
        import requests
        self.model = model
        self.requests = requests
        self.base_url = "http://localhost:11434"

    @property
    def name(self) -> str:
        return f"ollama/{self.model}"

    def complete(self, prompt: str, system: str = "") -> str:
        payload = {
            "model": self.model,
            "prompt": f"{system}\n\n{prompt}" if system else prompt,
            "stream": False
        }
        response = self.requests.post(
            f"{self.base_url}/api/generate",
            json=payload
        )
        return response.json()["response"]


def create_backend(provider: str, model: Optional[str] = None) -> LLMBackend:
    """Factory. Usage: create_backend('anthropic') or create_backend('openai', 'gpt-4o-mini')"""
    backends = {
        "anthropic":   (AnthropicBackend,   "claude-sonnet-4-6"),
        "openai":      (OpenAIBackend,       "gpt-4o"),
        "openrouter":  (OpenRouterBackend,   "qwen/qwen3-30b-a3b"),
        "gemini":      (GeminiBackend,       "gemini-2.0-flash"),
        "ollama":      (OllamaBackend,       "llama3.1"),
    }
    if provider not in backends:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(backends.keys())}")
    cls, default_model = backends[provider]
    return cls(model or default_model)


# ─────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a careful, structured reasoner. You will be told which type of reasoning step to perform next. Follow the instruction precisely — do not switch to a different mode, do not conclude early, do not summarize prior steps. Just perform the requested reasoning type and stop."""

PROMPTS = {
    BondType.EXPLORE: """
You are performing a SELF-EXPLORATION step.

Your job: generate 2-3 genuinely different ways to frame or approach this problem. Not variations on the same idea — structurally different starting points. Keep all paths open. Do not commit to any of them yet.

Task: {task}

Reasoning so far:
{history}

Explore alternative framings now:
""",

    BondType.DEEP: """
You are performing a DEEP REASONING step.

Your job: take the current line of reasoning and go further than feels necessary. Introduce new intermediate variables, hidden assumptions, or causal links. Do not summarize what was already said — extend it. Follow the logic until it gets uncomfortable, then keep going.

Task: {task}

Reasoning so far:
{history}

Continue with deep reasoning:
""",

    BondType.REFLECT: """
You are performing a SELF-REFLECTION step.

Your job: return to a specific earlier step and interrogate it. Name the step. State what was assumed. Ask whether that assumption was actually justified. Show what breaks if it wasn't. Do not vaguely reconsider — be surgical.

Task: {task}

Reasoning so far:
{history}

Step to examine closely:
{focus}

Reflect and identify any cracks:
""",

    BondType.NORMAL: """
You are performing a NORMAL OPERATION step.

Your job: apply the established reasoning directly. Calculate, apply, or execute — the path is clear. Be concise. No new branches or second-guessing here.

Task: {task}

Reasoning so far:
{history}

Execute the next direct step:
"""
}

CONCLUSION_PROMPT = """
The structured reasoning is complete. Now write a clean, direct conclusion.

Task: {task}

Full reasoning trajectory:
{history}

Write the conclusion. Answer the question directly. Do not repeat the step labels. Do not hedge unnecessarily. If there's a concrete answer, state it. If there are genuine uncertainties remaining, name them specifically.

Conclusion:
"""


# ─────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────

class MolecularCoTAgent:

    def __init__(self, backend: LLMBackend, graph: Optional[TransitionGraph] = None):
        self.backend = backend
        self.graph = graph or TransitionGraph()

    def _execute_step(self, task: str, bond_type: BondType, trajectory: Trajectory) -> ReasoningStep:
        focus = ""
        reflects_on = None

        if bond_type == BondType.REFLECT:
            target = trajectory.last_deep_step()
            if target:
                focus = f"Step {target.step_number}: {target.content[:300]}..."
                reflects_on = target.step_number
            else:
                focus = trajectory.history(max_steps=3)

        prompt = PROMPTS[bond_type].format(
            task=task,
            history=trajectory.history(),
            focus=focus
        ).strip()

        content = self.backend.complete(prompt, system=SYSTEM_PROMPT)

        return ReasoningStep(
            bond_type=bond_type,
            content=content.strip(),
            step_number=len(trajectory.steps) + 1,
            reflects_on=reflects_on
        )

    def _is_done(self, step: ReasoningStep) -> bool:
        signals = ["FINAL ANSWER:", "In conclusion,", "Therefore, the answer is", "\\boxed{"]
        return any(s in step.content for s in signals)

    def _conclude(self, task: str, trajectory: Trajectory) -> str:
        prompt = CONCLUSION_PROMPT.format(
            task=task,
            history=trajectory.history(max_steps=20)
        ).strip()
        return self.backend.complete(prompt, system=SYSTEM_PROMPT)

    def _validate_distribution(self, trajectory: Trajectory) -> list[str]:
        """Warn if the trajectory has structural imbalances."""
        dist = trajectory.bond_distribution()
        warnings = []
        if dist.get("REFLECT", 0) < 0.1:
            warnings.append("Low Self-Reflection — conclusions may rest on unchecked assumptions")
        if dist.get("EXPLORE", 0) < 0.1:
            warnings.append("Low Self-Exploration — may have anchored on first framing")
        if dist.get("DEEP", 0) < 0.15:
            warnings.append("Low Deep Reasoning — argument may be shallow")
        return warnings

    def run_direct(self, task: str, verbose: bool = True) -> dict:
        """Single-shot answer — no structured reasoning, just ask and answer."""
        if verbose:
            print(f"\n{'='*60}")
            print(f"Agent: {self.backend.name} [DIRECT — no CoT]")
            print(f"Task: {task[:80]}...")
            print(f"{'='*60}\n")

        answer = self.backend.complete(task)

        if verbose:
            print(f"ANSWER:\n{answer}")
            print(f"{'='*60}\n")

        return {
            "task": task,
            "backend": self.backend.name,
            "mode": "direct",
            "answer": answer,
        }

    def run(self, task: str, max_steps: int = 12, verbose: bool = True) -> dict:
        trajectory = Trajectory()
        current_bond = BondType.EXPLORE  # Always open with exploration

        if verbose:
            print(f"\n{'='*60}")
            print(f"Agent: {self.backend.name}")
            print(f"Task: {task[:80]}...")
            print(f"{'='*60}\n")

        for i in range(max_steps):
            if verbose:
                print(f"Step {i+1} [{current_bond.value}]", end=" ", flush=True)

            step = self._execute_step(task, current_bond, trajectory)
            trajectory.add(step)

            if verbose:
                print(f"✓ ({len(step.content)} chars)")

            if self._is_done(step):
                break

            # Force a reflection before the final steps
            if i == max_steps - 3 and BondType.REFLECT not in [s.bond_type for s in trajectory.steps]:
                current_bond = BondType.REFLECT
            else:
                current_bond = self.graph.next(current_bond)

        trajectory.conclusion = self._conclude(task, trajectory)

        warnings = self._validate_distribution(trajectory)

        if verbose:
            print(f"\n{'─'*60}")
            print(f"Bond distribution: {trajectory.bond_distribution()}")
            if warnings:
                print(f"Structural warnings:")
                for w in warnings:
                    print(f"  ⚠ {w}")
            print(f"\nCONCLUSION:\n{trajectory.conclusion}")
            print(f"{'='*60}\n")

        self._last_result = {
            "task": task,
            "backend": self.backend.name,
            "trajectory": trajectory.to_dict(),
            "warnings": warnings
        }
        return self._last_result


# ─────────────────────────────────────────────
# Multi-LLM Comparison
# ─────────────────────────────────────────────

def compare_backends(
    task: str,
    providers: list[str],
    models: Optional[dict] = None,
    max_steps: int = 10,
    output_file: Optional[str] = None
) -> dict:
    """
    Run the same task across multiple LLM backends and compare.
    Includes structural compatibility check before merging outputs.

    providers: ['anthropic', 'openai', 'gemini', 'ollama']
    models: {'openai': 'gpt-4o-mini'} to override defaults
    """
    models = models or {}
    results = []
    graphs = {}

    for provider in providers:
        try:
            backend = create_backend(provider, models.get(provider))
            agent = MolecularCoTAgent(backend)
            result = agent.run(task, max_steps=max_steps, verbose=True)
            results.append(result)

            # Estimate transition graph from this run's trajectory
            bond_sequence = [
                BondType[s["bond"]]
                for s in result["trajectory"]["steps"]
            ]
            graphs[provider] = TransitionGraph.estimate_from_traces([bond_sequence])

        except Exception as e:
            print(f"\n[{provider}] Failed: {e}")
            results.append({"backend": provider, "error": str(e)})

    # Compatibility matrix
    compatibility = {}
    provider_list = list(graphs.keys())
    for i, p1 in enumerate(provider_list):
        for p2 in provider_list[i+1:]:
            pair = f"{p1} vs {p2}"
            compatible = graphs[p1].is_compatible(graphs[p2])
            compatibility[pair] = compatible
            if not compatible:
                print(f"\n⚠ Structural incompatibility: {pair}")
                print("  Merging outputs from these two would cause structural chaos (paper §5.2)")

    summary = {
        "task": task,
        "results": results,
        "structural_compatibility": compatibility
    }

    if output_file:
        with open(output_file, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved to {output_file}")

    return summary


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Molecular CoT Agent")
    parser.add_argument("task", help="The reasoning task or question")
    parser.add_argument("--provider", default="anthropic",
                        help="LLM provider: anthropic, openai, gemini, ollama")
    parser.add_argument("--model", default=None,
                        help="Model override (e.g. gpt-4o-mini)")
    parser.add_argument("--compare", nargs="+",
                        help="Compare multiple providers: --compare anthropic openai")
    parser.add_argument("--steps", type=int, default=10,
                        help="Max reasoning steps (default: 10)")
    parser.add_argument("--mode", default="cot", choices=["cot", "direct"],
                        help="cot = molecular reasoning (default), direct = single-shot answer")
    parser.add_argument("--output", default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    if args.compare:
        compare_backends(
            task=args.task,
            providers=args.compare,
            max_steps=args.steps,
            output_file=args.output
        )
    else:
        backend = create_backend(args.provider, args.model)
        agent = MolecularCoTAgent(backend)

        if args.mode == "direct":
            result = agent.run_direct(args.task)
        else:
            result = agent.run(args.task, max_steps=args.steps)

        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"\nSaved to {args.output}")
