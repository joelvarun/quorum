"""Simulation harness for benchmarking adaptive vs fixed self-consistency.

Models LLM sampling behavior as a stochastic process: each problem has a ground
truth answer and a difficulty parameter (probability of producing the correct
answer per sample). This lets us run controlled experiments measuring accuracy
and sample efficiency without requiring live LLM API calls.
"""

import numpy as np
from dataclasses import dataclass, field

from quorum.bayes import BetaBinomialStopper
from quorum.voter import QuorumVoter
from quorum.clustering import AnswerClusterer


@dataclass
class Problem:
    """A simulated reasoning problem."""
    problem_id: int
    correct_answer: str
    difficulty: float  # P(correct answer per sample), in (0, 1)
    distractor_answers: list[str] = field(default_factory=list)


def generate_problem_set(
    n_problems: int = 1000,
    seed: int = 42,
    n_distractors: int = 4,
) -> list[Problem]:
    """Generate a set of problems with realistic difficulty distribution.

    Difficulty is drawn from Beta(2.5, 1.5), which produces a distribution
    skewed toward higher accuracy (most problems are medium to easy, with
    a tail of genuinely hard ones). This matches empirical observations of
    LLM performance on math/reasoning benchmarks.
    """
    rng = np.random.default_rng(seed)
    difficulties = rng.beta(2.5, 1.5, size=n_problems)
    difficulties = np.clip(difficulties, 0.1, 0.99)

    problems = []
    for i, diff in enumerate(difficulties):
        distractors = [f"wrong_{i}_{j}" for j in range(n_distractors)]
        problems.append(Problem(
            problem_id=i,
            correct_answer=str(i * 7 + 3),
            difficulty=diff,
            distractor_answers=distractors,
        ))
    return problems


def make_sampler(problem: Problem, rng: np.random.Generator):
    """Create a sampler function for a given problem.

    Each call simulates one LLM inference: returns the correct answer with
    probability equal to the problem's difficulty, otherwise returns a
    random distractor.
    """
    def sampler() -> str:
        if rng.random() < problem.difficulty:
            return problem.correct_answer
        return rng.choice(problem.distractor_answers)
    return sampler


@dataclass
class BenchmarkResult:
    """Results from one benchmark configuration."""
    method: str
    accuracy: float
    mean_samples: float
    median_samples: float
    total_samples: int
    per_problem: list[dict] = field(default_factory=list)


def run_benchmark(
    problems: list[Problem],
    fixed_n: int = 20,
    confidence_threshold: float = 0.95,
    max_samples: int = 20,
    seed: int = 123,
) -> tuple[BenchmarkResult, BenchmarkResult]:
    """Run both fixed-N and adaptive voting on the same problem set.

    Uses the same random seed for both methods so they face identical
    sampling conditions. Returns (fixed_result, adaptive_result).
    """
    # Fixed-N baseline
    rng_fixed = np.random.default_rng(seed)
    clusterer = AnswerClusterer(numeric_mode=True)
    stopper_fixed = BetaBinomialStopper(max_samples=fixed_n)
    voter_fixed = QuorumVoter(stopper=stopper_fixed, clusterer=clusterer)

    fixed_correct = 0
    fixed_total_samples = 0
    fixed_per_problem = []

    for problem in problems:
        sampler = make_sampler(problem, rng_fixed)
        result = voter_fixed.vote_fixed(sampler, n=fixed_n)
        correct = result["answer"] == problem.correct_answer
        fixed_correct += int(correct)
        fixed_total_samples += result["samples_used"]
        fixed_per_problem.append({
            "problem_id": problem.problem_id,
            "difficulty": problem.difficulty,
            "correct": correct,
            "samples_used": result["samples_used"],
            "confidence": result["confidence"],
        })

    # Adaptive (Quorum)
    rng_adaptive = np.random.default_rng(seed)
    stopper_adaptive = BetaBinomialStopper(
        confidence_threshold=confidence_threshold,
        max_samples=max_samples,
    )
    voter_adaptive = QuorumVoter(stopper=stopper_adaptive, clusterer=clusterer)

    adaptive_correct = 0
    adaptive_total_samples = 0
    adaptive_samples_list = []
    adaptive_per_problem = []

    for problem in problems:
        sampler = make_sampler(problem, rng_adaptive)
        result = voter_adaptive.vote(sampler, min_samples=2)
        correct = result["answer"] == problem.correct_answer
        adaptive_correct += int(correct)
        adaptive_total_samples += result["samples_used"]
        adaptive_samples_list.append(result["samples_used"])
        adaptive_per_problem.append({
            "problem_id": problem.problem_id,
            "difficulty": problem.difficulty,
            "correct": correct,
            "samples_used": result["samples_used"],
            "confidence": result["confidence"],
        })

    n = len(problems)
    fixed_result = BenchmarkResult(
        method=f"Fixed-{fixed_n}",
        accuracy=fixed_correct / n,
        mean_samples=fixed_total_samples / n,
        median_samples=float(fixed_n),
        total_samples=fixed_total_samples,
        per_problem=fixed_per_problem,
    )
    adaptive_result = BenchmarkResult(
        method="Quorum (adaptive)",
        accuracy=adaptive_correct / n,
        mean_samples=adaptive_total_samples / n,
        median_samples=float(np.median(adaptive_samples_list)),
        total_samples=adaptive_total_samples,
        per_problem=adaptive_per_problem,
    )
    return fixed_result, adaptive_result


def run_sweep(
    problems: list[Problem],
    thresholds: list[float] | None = None,
    fixed_n: int = 20,
    max_samples: int = 20,
    seed: int = 123,
) -> list[tuple[float, BenchmarkResult]]:
    """Sweep across confidence thresholds to map the accuracy/cost Pareto front."""
    if thresholds is None:
        thresholds = [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]

    results = []
    for thresh in thresholds:
        _, adaptive = run_benchmark(
            problems,
            fixed_n=fixed_n,
            confidence_threshold=thresh,
            max_samples=max_samples,
            seed=seed,
        )
        results.append((thresh, adaptive))
    return results
