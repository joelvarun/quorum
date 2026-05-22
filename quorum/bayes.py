"""Beta-Binomial stopping criterion for adaptive self-consistency."""

from scipy import stats
import numpy as np


class BetaBinomialStopper:
    """Decides when enough samples have been drawn to declare a majority winner.

    Uses a Dirichlet-Multinomial model (reduced to Beta-Binomial for the leading
    answer vs rest) to compute the posterior probability that the current leader
    genuinely holds a majority. Sampling stops once this probability exceeds
    a configurable confidence threshold.

    Parameters
    ----------
    confidence_threshold : float
        Posterior probability required to declare early. Default 0.95.
    max_samples : int
        Hard ceiling on samples per query. Default 20.
    prior_alpha : float
        Symmetric Dirichlet concentration parameter. Lower values (< 1) express
        a prior belief that one answer dominates; higher values spread probability
        more evenly. Default 1.0 (uniform).
    """

    def __init__(
        self,
        confidence_threshold: float = 0.95,
        max_samples: int = 20,
        prior_alpha: float = 1.0,
    ):
        self.confidence_threshold = confidence_threshold
        self.max_samples = max_samples
        self.prior_alpha = prior_alpha

    def should_stop(self, vote_counts: dict[str, int]) -> tuple[bool, float, str]:
        """Check whether sampling can stop.

        Parameters
        ----------
        vote_counts : dict[str, int]
            Mapping from canonical answer string to number of votes so far.

        Returns
        -------
        stop : bool
            True if the stopping criterion is met or the budget is exhausted.
        confidence : float
            Posterior probability that the leading answer is the true majority.
        leader : str
            The current leading answer.
        """
        if not vote_counts:
            return False, 0.0, ""

        total = sum(vote_counts.values())
        leader = max(vote_counts, key=vote_counts.get)
        leader_count = vote_counts[leader]
        rest_count = total - leader_count

        if total >= self.max_samples:
            confidence = self._posterior_majority_prob(leader_count, rest_count)
            return True, confidence, leader

        confidence = self._posterior_majority_prob(leader_count, rest_count)
        if confidence >= self.confidence_threshold:
            return True, confidence, leader

        return False, confidence, leader

    def _posterior_majority_prob(self, k_leader: int, k_rest: int) -> float:
        """Compute P(theta_leader > 0.5 | data) under Beta posterior.

        With a Beta(alpha + k_leader, alpha + k_rest) posterior on the leader's
        true prevalence, this returns the probability that prevalence exceeds 0.5.
        """
        a = self.prior_alpha + k_leader
        b = self.prior_alpha + k_rest
        return 1.0 - stats.beta.cdf(0.5, a, b)

    def required_margin(self, n_so_far: int) -> int:
        """Estimate how many more votes the leader needs to reach the threshold.

        Useful for progress reporting. Returns 0 if threshold is already met.
        """
        for extra in range(self.max_samples - n_so_far + 1):
            prob = self._posterior_majority_prob(
                n_so_far + extra,
                0,
            )
            if prob >= self.confidence_threshold:
                return extra
        return self.max_samples - n_so_far
