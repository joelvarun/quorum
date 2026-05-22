"""Core adaptive voter that integrates sampling, clustering, and stopping."""

from collections import defaultdict
from typing import Callable

from quorum.bayes import BetaBinomialStopper
from quorum.clustering import AnswerClusterer


class QuorumVoter:
    """Adaptive self-consistency voter with Bayesian early stopping.

    Draws samples from a provided sampler function one at a time, clusters
    answers, updates vote tallies, and stops as soon as the Bayesian stopper
    declares sufficient confidence.

    Parameters
    ----------
    stopper : BetaBinomialStopper or None
        Stopping criterion. If None, uses default settings.
    clusterer : AnswerClusterer or None
        Answer clustering. If None, uses default settings.
    """

    def __init__(
        self,
        stopper: BetaBinomialStopper | None = None,
        clusterer: AnswerClusterer | None = None,
    ):
        self.stopper = stopper or BetaBinomialStopper()
        self.clusterer = clusterer or AnswerClusterer()

    def vote(
        self,
        sampler: Callable[[], str],
        min_samples: int = 2,
    ) -> dict:
        """Run adaptive self-consistency on a single query.

        Parameters
        ----------
        sampler : callable
            Zero-argument function that returns an answer string each time
            it is called. Represents one LLM inference call.
        min_samples : int
            Minimum number of samples before the stopper can trigger.

        Returns
        -------
        result : dict
            Keys: answer, confidence, samples_used, vote_counts, all_answers.
        """
        all_answers: list[str] = []
        vote_counts: dict[str, int] = defaultdict(int)

        for i in range(self.stopper.max_samples):
            raw_answer = sampler()
            all_answers.append(raw_answer)
            canonical = self.clusterer.canonicalize(raw_answer)
            vote_counts[canonical] += 1

            if i + 1 >= min_samples:
                stop, confidence, leader = self.stopper.should_stop(dict(vote_counts))
                if stop:
                    return {
                        "answer": leader,
                        "confidence": confidence,
                        "samples_used": i + 1,
                        "vote_counts": dict(vote_counts),
                        "all_answers": all_answers,
                    }

        final_leader = max(vote_counts, key=vote_counts.get)
        _, final_conf, _ = self.stopper.should_stop(dict(vote_counts))
        return {
            "answer": final_leader,
            "confidence": final_conf,
            "samples_used": self.stopper.max_samples,
            "vote_counts": dict(vote_counts),
            "all_answers": all_answers,
        }

    def vote_fixed(
        self,
        sampler: Callable[[], str],
        n: int = 20,
    ) -> dict:
        """Run fixed-N self-consistency (baseline for comparison).

        Parameters
        ----------
        sampler : callable
            Zero-argument function that returns an answer string.
        n : int
            Fixed number of samples to draw.

        Returns
        -------
        result : dict
            Same schema as vote().
        """
        all_answers = [sampler() for _ in range(n)]
        vote_counts = self.clusterer.cluster(all_answers)
        leader = max(vote_counts, key=vote_counts.get)
        _, confidence, _ = self.stopper.should_stop(vote_counts)
        return {
            "answer": leader,
            "confidence": confidence,
            "samples_used": n,
            "vote_counts": vote_counts,
            "all_answers": all_answers,
        }
