"""Example: using Quorum with a real LLM API.

This shows how to wire Quorum into any LLM backend. Replace the sampler
function with your actual inference call.
"""

from quorum import QuorumVoter, BetaBinomialStopper, AnswerClusterer


def main():
    # Configure the stopper: stop once 95% confident, max 16 samples
    stopper = BetaBinomialStopper(
        confidence_threshold=0.95,
        max_samples=16,
        prior_alpha=1.0,
    )

    # Configure answer clustering: normalize numeric answers and strip wrappers
    clusterer = AnswerClusterer(numeric_mode=True, strip_wrappers=True)

    voter = QuorumVoter(stopper=stopper, clusterer=clusterer)

    # -- Replace this with your actual LLM call --
    # For demonstration, we simulate an LLM that usually returns "42"
    # but sometimes returns other answers.
    import random
    random.seed(0)

    call_count = 0

    def my_llm_sampler() -> str:
        nonlocal call_count
        call_count += 1
        # Simulate: 85% chance correct, 15% chance wrong
        if random.random() < 0.85:
            return "The answer is 42."
        return random.choice(["41", "43"])

    # Run adaptive voting
    result = voter.vote(my_llm_sampler, min_samples=2)

    print(f"Answer:       {result['answer']}")
    print(f"Confidence:   {result['confidence']:.3f}")
    print(f"Samples used: {result['samples_used']} (max was {stopper.max_samples})")
    print(f"Vote counts:  {result['vote_counts']}")
    print(f"API calls:    {call_count}")

    # Compare with fixed-N baseline
    random.seed(0)
    call_count = 0
    baseline = voter.vote_fixed(my_llm_sampler, n=16)

    print(f"\n--- Fixed-16 baseline ---")
    print(f"Answer:       {baseline['answer']}")
    print(f"Samples used: {baseline['samples_used']}")
    print(f"API calls:    {call_count}")
    print(f"Vote counts:  {baseline['vote_counts']}")

    savings = (1 - result["samples_used"] / baseline["samples_used"]) * 100
    print(f"\nQuorum saved {savings:.0f}% of samples on this query.")


if __name__ == "__main__":
    main()
