"""Forms built to finish a draw ahead: the prizes pay more than the form cost.

Coverage designs maximise the chance of *any* prize, but 10 NIS back on a 42 NIS
form is a loss. This module counts a different event exactly: total payout
strictly above the price of the form. It also builds *stacked* forms, which
repeat one set of six main numbers with different strong numbers. Every row is
still a different complete combination, so the jackpot odds are unchanged, but a
single three-number match is paid once per copy.

Fair, independent draws are assumed and no history is used. The expected return
is the same for every form with the same number of rows; stacking trades fewer
wins for bigger ones.
"""

from __future__ import annotations

from itertools import cycle

import numpy as np

from lotto.core.data import N_DRAWN, N_STRONG
from lotto.core.validation import is_integer
from lotto.tickets.coverage import full_tickets, tickets_to_masks
from lotto.tickets.draw_plan import ROW_PRICE, TIERS

#: Typical prizes in ``TIERS`` order. Three main numbers is the fixed prize. Tiers 3-7 are
#: the average pool share per winning row, from 583 official tables (draws 3400-3982).
#: The first two are the smallest announced prizes; any value above the form cost gives
#: the same counts.
ORDINARY_PRIZES = (5_000_000, 750_000, 4725, 700, 150, 50, 38, 10)
BONUS_PRIZES = (5_000_000, 750_000, 7192, 1067, 228, 76, 58, 15)

#: 12.47% of ordinary draws finish ahead, against about 6.5% for six random rows: three sets
#: of main numbers, two strong numbers each, so any win pays at least 20 NIS on an 18 NIS form.
AHEAD_ORDINARY_FORM = (
    (8, 9, 11, 13, 15, 21, 1),
    (8, 9, 11, 13, 15, 21, 2),
    (1, 2, 12, 24, 30, 35, 3),
    (1, 2, 12, 24, 30, 35, 4),
    (10, 23, 26, 27, 29, 34, 5),
    (10, 23, 26, 27, 29, 34, 6),
)

#: 18.30% of bonus draws finish ahead, against about 12.3% for fourteen random rows: four sets
#: played three times (at least 45 NIS on a 42 NIS form) and two single rows.
AHEAD_BONUS_FORM = (
    (3, 8, 9, 11, 13, 21, 1),
    (3, 8, 9, 11, 13, 21, 2),
    (3, 8, 9, 11, 13, 21, 3),
    (1, 2, 12, 24, 30, 35, 4),
    (1, 2, 12, 24, 30, 35, 5),
    (1, 2, 12, 24, 30, 35, 6),
    (10, 23, 26, 27, 29, 34, 7),
    (10, 23, 26, 27, 29, 34, 1),
    (10, 23, 26, 27, 29, 34, 2),
    (4, 7, 17, 18, 25, 33, 3),
    (4, 7, 17, 18, 25, 33, 4),
    (4, 7, 17, 18, 25, 33, 5),
    (6, 16, 20, 28, 32, 37, 6),
    (5, 14, 15, 19, 31, 36, 7),
)


def payout_odds(tickets, prizes):
    """Exact chance that a form wins anything, and that it pays more than it costs.

    ``prizes`` are whole NIS per winning row in ``TIERS`` order, before tax.
    Breaking even does not count as ahead.
    """
    from lotto.tickets._kernels import outcomes, payout_counts

    rows = full_tickets(tickets)
    prizes = tuple(prizes)
    if len(prizes) != len(TIERS) or any(not is_integer(p) or p < 0 for p in prizes):
        raise ValueError(f"Provide {len(TIERS)} nonnegative whole prizes, one per tier")
    masks = outcomes()[1]
    cost = ROW_PRICE * len(rows)
    winning, ahead = payout_counts(masks, tickets_to_masks([row[:N_DRAWN] for row in rows]),
                                   np.asarray([row[N_DRAWN] - 1 for row in rows], dtype=np.int64),
                                   np.asarray(prizes, dtype=np.int64), cost)
    total = len(masks) * N_STRONG
    return {"rows": len(rows), "cost": cost, "any_prize_outcomes": int(winning), "ahead_outcomes": int(ahead),
            "total_full_outcomes": total, "p_any_prize": winning / total, "p_ahead": ahead / total}


def stacked_form(mains, copies):
    """Repeat each set of main numbers ``copies`` times, each time with another strong number."""
    mains, copies = [tuple(row) for row in mains], tuple(copies)
    if len(mains) != len(copies) or any(not is_integer(c) or not 1 <= c <= N_STRONG for c in copies):
        raise ValueError(f"Give one copy count in 1..{N_STRONG} for each set of main numbers")
    strong = cycle(range(1, N_STRONG + 1))
    return full_tickets([(*row, next(strong)) for row, count in zip(mains, copies) for _ in range(count)])
