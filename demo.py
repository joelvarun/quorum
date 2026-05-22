"""Benchmark Quorum adaptive voting against fixed-N self-consistency.

Generates:
- Console output with accuracy and cost comparisons
- docs/before_after.png with a multi-panel comparison chart
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quorum.simulator import generate_problem_set, run_benchmark, run_sweep


def main():
    print("Generating problem set (1000 problems, Beta(2.5, 1.5) difficulty)...")
    problems = generate_problem_set(n_problems=1000, seed=42)

    difficulties = [p.difficulty for p in problems]
    print(f"  Mean difficulty: {np.mean(difficulties):.3f}")
    print(f"  Std difficulty:  {np.std(difficulties):.3f}")
    print(f"  Range: [{np.min(difficulties):.3f}, {np.max(difficulties):.3f}]")
    print()

    # Main benchmark: Fixed-20 vs Quorum (threshold=0.95, max=20)
    print("Running benchmark: Fixed-20 vs Quorum (threshold=0.95)...")
    fixed, adaptive = run_benchmark(
        problems, fixed_n=20, confidence_threshold=0.95, max_samples=20, seed=123
    )

    print(f"\n{'Metric':<25} {'Fixed-20':>12} {'Quorum':>12} {'Delta':>12}")
    print("-" * 65)
    print(f"{'Accuracy':<25} {fixed.accuracy:>11.1%} {adaptive.accuracy:>11.1%} {adaptive.accuracy - fixed.accuracy:>+11.1%}")
    print(f"{'Mean samples/query':<25} {fixed.mean_samples:>12.1f} {adaptive.mean_samples:>12.1f} {adaptive.mean_samples - fixed.mean_samples:>+12.1f}")
    print(f"{'Median samples/query':<25} {fixed.median_samples:>12.1f} {adaptive.median_samples:>12.1f} {adaptive.median_samples - fixed.median_samples:>+12.1f}")
    print(f"{'Total samples':<25} {fixed.total_samples:>12,} {adaptive.total_samples:>12,} {adaptive.total_samples - fixed.total_samples:>+12,}")

    cost_reduction = (1 - adaptive.total_samples / fixed.total_samples) * 100
    print(f"\nSample cost reduction: {cost_reduction:.1f}%")
    print(f"Accuracy delta: {(adaptive.accuracy - fixed.accuracy)*100:+.2f} percentage points")

    # Threshold sweep
    print("\nRunning confidence threshold sweep...")
    sweep = run_sweep(problems, fixed_n=20, max_samples=20, seed=123)

    print(f"\n{'Threshold':>10} {'Accuracy':>10} {'Mean Samples':>14} {'Cost Reduction':>16}")
    print("-" * 55)
    for thresh, result in sweep:
        cr = (1 - result.total_samples / fixed.total_samples) * 100
        print(f"{thresh:>10.2f} {result.accuracy:>9.1%} {result.mean_samples:>14.1f} {cr:>15.1f}%")

    # Difficulty-binned analysis
    print("\nDifficulty-binned sample usage (Quorum)...")
    bins = [(0, 0.4, "Hard (p<0.4)"), (0.4, 0.7, "Medium (0.4<p<0.7)"), (0.7, 1.0, "Easy (p>0.7)")]
    for lo, hi, label in bins:
        subset = [r for r in adaptive.per_problem if lo <= r["difficulty"] < hi]
        if subset:
            mean_s = np.mean([r["samples_used"] for r in subset])
            acc = np.mean([r["correct"] for r in subset])
            print(f"  {label:<25} mean_samples={mean_s:.1f}  accuracy={acc:.1%}  n={len(subset)}")

    # Generate the chart
    print("\nGenerating docs/before_after.png...")
    os.makedirs("docs", exist_ok=True)
    generate_chart(fixed, adaptive, sweep, problems)
    print("Done. Chart saved to docs/before_after.png")


def generate_chart(fixed, adaptive, sweep, problems):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Quorum: Adaptive Self-Consistency vs Fixed-N Sampling", fontsize=14, fontweight="bold")

    colors = {"fixed": "#2563eb", "adaptive": "#dc2626"}

    # Panel 1: Cost comparison (bar chart)
    ax = axes[0, 0]
    methods = ["Fixed-20", "Quorum"]
    totals = [fixed.total_samples, adaptive.total_samples]
    bars = ax.bar(methods, totals, color=[colors["fixed"], colors["adaptive"]], width=0.5, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Total Samples (1000 problems)")
    ax.set_title("Sampling Cost")
    for bar, val in zip(bars, totals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    reduction = (1 - adaptive.total_samples / fixed.total_samples) * 100
    ax.text(0.95, 0.95, f"{reduction:.0f}% reduction", transform=ax.transAxes,
            ha="right", va="top", fontsize=12, fontweight="bold", color=colors["adaptive"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=colors["adaptive"]))

    # Panel 2: Accuracy comparison (bar chart)
    ax = axes[0, 1]
    accs = [fixed.accuracy * 100, adaptive.accuracy * 100]
    bars = ax.bar(methods, accs, color=[colors["fixed"], colors["adaptive"]], width=0.5, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Answer Accuracy")
    ax.set_ylim(min(accs) - 2, 100)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)

    # Panel 3: Samples-per-query histogram by difficulty
    ax = axes[1, 0]
    easy = [r["samples_used"] for r in adaptive.per_problem if r["difficulty"] >= 0.7]
    medium = [r["samples_used"] for r in adaptive.per_problem if 0.4 <= r["difficulty"] < 0.7]
    hard = [r["samples_used"] for r in adaptive.per_problem if r["difficulty"] < 0.4]
    bin_edges = np.arange(1.5, 22.5, 1)
    ax.hist([easy, medium, hard], bins=bin_edges, label=["Easy (p>=0.7)", "Medium", "Hard (p<0.4)"],
            color=["#22c55e", "#f59e0b", "#ef4444"], edgecolor="black", linewidth=0.3, stacked=True)
    ax.axvline(x=20, color=colors["fixed"], linestyle="--", linewidth=2, label="Fixed-20 baseline")
    ax.set_xlabel("Samples Used per Query")
    ax.set_ylabel("Number of Problems")
    ax.set_title("Sample Distribution by Difficulty (Quorum)")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 4: Pareto front from sweep
    ax = axes[1, 1]
    thresholds = [t for t, _ in sweep]
    sweep_accs = [r.accuracy * 100 for _, r in sweep]
    sweep_costs = [r.mean_samples for _, r in sweep]
    ax.plot(sweep_costs, sweep_accs, "o-", color=colors["adaptive"], linewidth=2, markersize=6, zorder=3)
    for t, cost, acc in zip(thresholds, sweep_costs, sweep_accs):
        ax.annotate(f"t={t}", (cost, acc), textcoords="offset points",
                    xytext=(8, -3), fontsize=7, color="#555555")
    ax.axhline(y=fixed.accuracy * 100, color=colors["fixed"], linestyle="--", linewidth=1.5, label="Fixed-20 accuracy")
    ax.axvline(x=fixed.mean_samples, color=colors["fixed"], linestyle=":", linewidth=1.5, label="Fixed-20 cost")
    ax.set_xlabel("Mean Samples per Query")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Cost (Confidence Threshold Sweep)")
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("docs/before_after.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
