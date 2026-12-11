"""Exact chance baselines for the quest.

Any ticket fixed before a draw, whatever program chose it, matches the six
drawn balls with the hypergeometric law: P(k) = C(6,k) C(31,6-k) / C(37,6),
mean 36/37 = 0.973. Over ``d`` draws the total is the d-fold convolution of
that law, so the chance of a total at least as high as a program's is exact,
not simulated.

The search tries many programs. The best of ``m`` programs is expected to look
better than one program, so the reported best is compared with the best of
``m`` chance programs (``best_of_m_quantile``) and its p-value is multiplied
by ``m`` (Bonferroni, valid whatever the dependence between programs).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

N_NUMBERS, N_DRAWN, N_STRONG = 37, 6, 7

#: P(k matching balls), k = 0..6.
MATCH_PMF = np.array([math.comb(6, k) * math.comb(31, 6 - k) for k in range(7)], dtype=float) / math.comb(37, 6)
BASELINE_MATCHES = N_DRAWN * N_DRAWN / N_NUMBERS  # 0.9730


def matches(predicted: tuple[int, ...], actual: tuple[int, ...]) -> int:
    return len(set(predicted) & set(actual))


@lru_cache(maxsize=64)
def total_pmf(n_draws: int) -> np.ndarray:
    """Distribution of total matches over ``n_draws`` draws for one fixed program.

    Cached, because the search scores every program over the same number of
    draws; the returned array is read-only for that reason."""
    if n_draws < 1:
        raise ValueError("n_draws must be positive")
    distribution = np.array([1.0])
    for _ in range(n_draws):
        distribution = np.convolve(distribution, MATCH_PMF)
    distribution = distribution / distribution.sum()
    distribution.flags.writeable = False
    return distribution


def p_at_least(total: int, n_draws: int) -> float:
    """P(total matches >= total) for one program by chance."""
    pmf = total_pmf(n_draws)
    return float(min(1.0, pmf[max(0, total):].sum()))


def strong_p_at_least(hits: int, n_draws: int) -> float:
    """P(at least ``hits`` strong-number hits in ``n_draws``) for one program, p = 1/7 each."""
    if hits <= 0:
        return 1.0
    p = 1.0 / N_STRONG

    def log_term(k: int) -> float:
        return (math.lgamma(n_draws + 1) - math.lgamma(k + 1) - math.lgamma(n_draws - k + 1)
                + k * math.log(p) + (n_draws - k) * math.log1p(-p))

    return float(min(1.0, sum(math.exp(log_term(k)) for k in range(hits, n_draws + 1))))


def best_of_m_quantile(n_draws: int, m: int, q: float) -> int:
    """The total that the best of ``m`` independent chance programs reaches with probability ``q``.

    P(max <= x) = F(x)^m, so this is the smallest x with F(x)^m >= q.
    """
    cdf = np.cumsum(total_pmf(n_draws))
    return int(np.searchsorted(cdf ** max(1, m), q))


def bonferroni(p: float, m: int) -> float:
    return float(min(1.0, p * max(1, m)))


def summarise(totals_by_draw: list[int], strong_hits: int) -> dict:
    """Scores of one program over a window of draws."""
    n = len(totals_by_draw)
    total = int(sum(totals_by_draw))
    return {
        "draws": n,
        "total_matches": total,
        "mean_matches": round(total / n, 4) if n else None,
        "chance_mean": round(BASELINE_MATCHES, 4),
        "match_counts": [int(totals_by_draw.count(k)) for k in range(7)],
        "strong_hits": int(strong_hits),
        "p_one_program": p_at_least(total, n) if n else None,
        "strong_p_one_program": strong_p_at_least(strong_hits, n) if n else None,
    }
