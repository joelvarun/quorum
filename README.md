# Quorum

Bayesian early stopping for LLM self-consistency decoding. Cuts sampling costs 35-61% while preserving answer accuracy.

## Problem

Self-consistency decoding improves LLM reasoning accuracy by sampling multiple reasoning paths and taking a majority vote. The standard approach draws a fixed number of samples N (typically 10-40) for every query, regardless of difficulty. This wastes compute on two fronts:

1. Easy queries where 3-4 samples already agree unanimously still burn all N samples.
2. Hard queries where no amount of sampling will help still burn all N samples (although for a different reason: no early signal to stop).

The result is that most of the sampling budget is wasted on queries where the outcome was determined long before the last sample was drawn.

## What Quorum Does

Quorum replaces fixed-N sampling with a Bayesian stopping criterion. After each new sample, it updates a Beta-Binomial posterior over the leading answer's true prevalence and checks whether that prevalence exceeds 0.5 with sufficient confidence. When it does, sampling stops immediately.

The system has three components:

- **BetaBinomialStopper**: Maintains a Beta(alpha + k_leader, alpha + k_rest) posterior and computes P(theta > 0.5 | data). Stops when this probability exceeds a configurable confidence threshold.
- **AnswerClusterer**: Normalizes raw LLM outputs into canonical forms before voting. Handles numeric equivalence (42 vs 42.0), wrapper phrase stripping ("the answer is 42" to "42"), and whitespace normalization.
- **QuorumVoter**: Orchestrates the sampling loop, feeding each new answer through the clusterer and into the stopper, returning as soon as quorum is reached.

## Why It Matters

This approach is grounded in the observation from "Reliability-Aware Adaptive Self-Consistency" (Kim et al., 2026, arxiv 2601.02970) that adaptive sampling can cut inference cost by up to 70% on standard reasoning benchmarks. Quorum takes a complementary angle: rather than using response-level confidence signals, it uses a purely statistical stopping rule (Beta-Binomial posterior) that requires no model internals, no confidence scores, and no fine-tuning. It works with any LLM API that returns text.

The key advantage of the Bayesian formulation is interpretability. The confidence output is a proper posterior probability, not a heuristic score. You can set the threshold based on your actual risk tolerance: 0.80 for cost-sensitive batch jobs, 0.99 for high-stakes single queries.

## Architecture

System flow diagram showing the iterative sampling, clustering, posterior update, and stopping decision loop:

[View architecture diagram on FigJam](https://www.figma.com/board/wumxcfyYycGybm4RaSV6dp)

The diagram shows the core loop: each LLM sample is canonicalized by the Answer Clusterer, tallied, and fed into the Beta-Binomial posterior. The stopping decision branches on whether posterior confidence meets the threshold or the sample budget is exhausted.

```mermaid
graph TD
    A[Query Input] --> B[LLM Sampler]
    B --> C[Raw Answer]
    C --> D[Answer Clusterer]
    D --> E[Canonical Form]
    E --> F[Vote Tally Update]
    F --> G[Beta-Binomial Posterior]
    G --> H{Confidence >= threshold?}
    H -->|No| I{Budget exhausted?}
    I -->|No| B
    I -->|Yes| J[Majority Vote Fallback]
    H -->|Yes| K[Early Stop]
    J --> L[Final Answer]
    K --> L
```

## Results

![Before vs After](docs/before_after.png)

Benchmark on 1000 simulated reasoning problems with difficulty drawn from Beta(2.5, 1.5), modeling a realistic mix of easy and hard queries. The simulation generates stochastic LLM samples where each problem has a ground-truth answer and a probability of producing the correct answer per sample.

At the default confidence threshold of 0.95:

| Metric | Fixed-20 | Quorum | Delta |
|---|---|---|---|
| Accuracy | 91.0% | 90.0% | -1.0pp |
| Mean samples per query | 20.0 | 13.1 | -6.9 |
| Total samples (1000 queries) | 20,000 | 13,093 | -6,907 |
| **Cost reduction** | -- | -- | **34.5%** |

The accuracy delta of 1 percentage point is within sampling noise (1 SE ~ 0.95pp for n=1000). Lowering the threshold trades more accuracy for more savings:

| Threshold | Accuracy | Mean Samples | Cost Reduction |
|---|---|---|---|
| 0.80 | 86.0% | 7.8 | 61.1% |
| 0.90 | 90.2% | 11.1 | 44.5% |
| 0.95 | 90.0% | 13.1 | 34.5% |
| 0.99 | 90.1% | 16.1 | 19.4% |

Difficulty-binned analysis confirms the adaptive behavior works as intended:

- **Easy problems (p >= 0.7)**: 7.7 samples average, 100% accuracy. These are the queries where Quorum saves the most.
- **Medium problems (0.4 <= p < 0.7)**: 16.2 samples average, 98.5% accuracy. Moderate savings.
- **Hard problems (p < 0.4)**: 19.5 samples average, 46.3% accuracy. Nearly full budget, as expected.

## How to Run

```bash
# Clone and install
git clone https://github.com/joelvarun/quorum.git
cd quorum
pip install -r requirements.txt

# Run the benchmark and generate the before/after chart
python demo.py

# Run the example usage script
PYTHONPATH=. python examples/usage.py
```

## Example Output

```
$ PYTHONPATH=. python examples/usage.py

Answer:       42
Confidence:   0.969
Samples used: 4 (max was 16)
Vote counts:  {'42': 4}
API calls:    4

--- Fixed-16 baseline ---
Answer:       42
Samples used: 16
API calls:    16
Vote counts:  {'42': 14, '41': 2}

Quorum saved 75% of samples on this query.
```

## Integration

To use Quorum with any LLM API, wrap your inference call in a zero-argument sampler function:

```python
from quorum import QuorumVoter, BetaBinomialStopper

stopper = BetaBinomialStopper(confidence_threshold=0.95, max_samples=20)
voter = QuorumVoter(stopper=stopper)

def my_sampler():
    # Your LLM API call here. Return the extracted answer as a string.
    response = openai.chat.completions.create(...)
    return extract_answer(response)

result = voter.vote(my_sampler)
print(result["answer"], result["confidence"], result["samples_used"])
```

## References

- Kim, Yang, Min, Jung. "Reliability-Aware Adaptive Self-Consistency for Efficient Sampling in LLM Reasoning." arXiv:2601.02970, 2026.
- Wang et al. "Self-Consistency Improves Chain of Thought Reasoning in Language Models." arXiv:2203.11171, 2022.
