#!/usr/bin/env python3
"""Which form most often pays more than it costs?

Scans every way to repeat main numbers across strong numbers, counts each form
exactly, compares it with random forms and coverage designs of the same size,
then replays the fixed forms on official prize tables. No draw is predicted, and
the expected return is the same for every form with the same number of rows.
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lotto.core.data import N_DRAWN, N_NUMBERS, N_STRONG, RAW_CSV, REPO_ROOT, load
from lotto.core.files import write_json
from lotto.tickets.coverage import greedy_coverage_tickets, portfolio_odds, refine_coverage_tickets
from lotto.tickets.draw_plan import BONUS_FORM, RESULT_URL, ROW_PRICE, TIERS, parse_result
from lotto.tickets.finish_ahead import (
    AHEAD_BONUS_FORM,
    AHEAD_ORDINARY_FORM,
    BONUS_PRIZES,
    ORDINARY_PRIZES,
    payout_odds,
    stacked_form,
)

#: Draws 3400-3984 (2021-10-19 to 2026-11-14), read from pais.co.il on 2026-12-25.
FROZEN_TABLES = REPO_ROOT / "experiments/prize_tables_2026_12_25.csv"
FIELDS = ["draw_id", "bonus", *(f"ball_{i}" for i in range(1, 7)), "strong", "first_prize", "second_prize",
          *(f"prize_{tier}" for tier in TIERS)]
WORKERS = min(8, os.cpu_count() or 1)


def copy_patterns(rows, largest=N_STRONG):
    """Every way to split ``rows`` into groups of at most seven, largest group first."""
    if rows == 0:
        return [()]
    return [(first, *rest) for first in range(min(rows, largest), 0, -1) for rest in copy_patterns(rows - first, first)]


def design(count):
    """A coverage design: ``count`` rows that overlap as little as the search can manage."""
    return refine_coverage_tickets(greedy_coverage_tickets(count, seed=0), max_passes=4)[0]


def scan_patterns(rows, prizes):
    """Exact odds of every stacking pattern for this form size, best chance of finishing ahead first.

    Each pattern repeats the rows of one coverage design. This compares patterns,
    not every possible form, so the winner is not claimed to be a global optimum.
    """
    patterns = copy_patterns(rows)
    with ThreadPoolExecutor(WORKERS) as pool:
        mains = dict(zip(range(1, rows + 1), pool.map(design, range(1, rows + 1))))
        forms = [stacked_form([row[:N_DRAWN] for row in mains[len(p)]], p) for p in patterns]
        odds = list(pool.map(lambda form: payout_odds(form, prizes), forms))
    scored = [{"copies": list(p), "form": f, **o} for p, f, o in zip(patterns, forms, odds)]
    return sorted(scored, key=lambda s: (-s["ahead_outcomes"], -s["any_prize_outcomes"], s["copies"]))


def random_forms(count, rows, seed):
    """``count`` forms of independent random rows, shape (count, rows, 7)."""
    rng = np.random.default_rng(seed)
    main = np.sort(rng.random((count, rows, N_NUMBERS)).argsort(axis=2)[:, :, :N_DRAWN] + 1, axis=2)
    return np.concatenate([main, rng.integers(1, N_STRONG + 1, (count, rows, 1))], axis=2)


def relabelled(form, count, seed):
    """The same design under ``count`` random renamings of the balls; its odds do not change."""
    rng = np.random.default_rng(seed)
    form = np.asarray(form)
    out = np.empty((count, *form.shape), dtype=np.int64)
    for i in range(count):
        out[i, :, :N_DRAWN] = rng.permutation(N_NUMBERS)[form[:, :N_DRAWN] - 1] + 1
        out[i, :, N_DRAWN] = rng.permutation(N_STRONG)[form[:, N_DRAWN] - 1] + 1
    return out


def read_archive():
    """Drawn numbers by draw id from the committed archive."""
    with open(RAW_CSV, encoding="latin-1") as stream:
        return {int(row[0]): [int(x) for x in row[2:9]] for row in list(csv.reader(stream))[1:]}


def fetch_tables(ids, archive, get):
    """Read official result pages with ``get(url)`` and join them to the drawn numbers."""
    def one(draw_id):
        result = parse_result(get(RESULT_URL.format(draw_id=draw_id)))
        if result.draw_id != draw_id:
            raise ValueError(f"Asked for draw {draw_id}, but the page shows draw {result.draw_id}")
        # A tier won only by Double rows lists 0 for regular rows; Double pays exactly twice.
        prizes = [p or d // 2 for p, d in zip(result.prizes, result.double_prizes)]
        return {"draw_id": draw_id, "bonus": result.was_bonus, "balls": archive[draw_id][:6],
                "strong": archive[draw_id][6], "first_prize": result.first_prize,
                "second_prize": result.second_prize, "prizes": prizes}
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, ids))


def write_tables(path, tables):
    """Save prize tables as CSV, one draw per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows([t["draw_id"], int(t["bonus"]), *t["balls"], t["strong"], t["first_prize"],
                          t["second_prize"], *t["prizes"]] for t in tables)


def read_tables(path):
    """Load prize tables written by ``write_tables``."""
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        if next(reader) != FIELDS:
            raise ValueError(f"{path} does not have the expected prize-table columns")
        rows = [[int(x) for x in row] for row in reader]
    return [{"draw_id": r[0], "bonus": bool(r[1]), "balls": r[2:8], "strong": r[8], "first_prize": r[9],
             "second_prize": r[10], "prizes": r[11:]} for r in rows]


def replay(forms, tables):
    """NIS paid before tax to each form on each draw, shape (forms, draws).

    A top tier nobody won pays its announced prize. Sharing with other winners is
    already in the published amounts; one extra winning row would lower them slightly.
    """
    forms = np.asarray(forms)
    balls = np.asarray([t["balls"] for t in tables])
    strong = np.asarray([t["strong"] for t in tables])
    prizes = np.asarray([[t["prizes"][0] or t["first_prize"], t["prizes"][1] or t["second_prize"], *t["prizes"][2:]]
                         for t in tables])
    paid = np.zeros((len(forms), len(tables)), dtype=np.int64)
    member = np.zeros((*forms.shape[:2], N_NUMBERS + 1), dtype=bool)
    np.put_along_axis(member, forms[:, :, :N_DRAWN], True, axis=2)
    for d in range(len(tables)):
        hits = member[:, :, balls[d]].sum(axis=2)
        tier = 2 * (6 - hits) + (forms[:, :, N_DRAWN] != strong[d])
        won = hits >= 3
        amounts = np.where(won, prizes[d][np.minimum(tier, 7)], 0)
        if (won & (amounts == 0)).any():
            raise ValueError(f"Draw {tables[d]['draw_id']} has no published prize for a tier a row won")
        paid[:, d] = amounts.sum(axis=1)
    return paid


def archive_check(form, prizes, draws):
    """How often a form would have finished ahead over ``draws`` if each paid typical ``prizes``.

    A larger sample than the prize tables, which cover few bonus draws, but the prizes are assumed.
    """
    tables = [{"draw_id": i, "balls": balls, "strong": strong, "first_prize": 0, "second_prize": 0, "prizes": prizes}
              for i, (balls, strong) in enumerate(zip(draws.balls.tolist(), draws.strong.tolist()))]
    odds = payout_odds(form, prizes)
    return {"draws": len(draws), "draws_ahead": int((replay([form], tables)[0] > odds["cost"]).sum()),
            "expected": len(draws) * odds["p_ahead"]}


def _spread(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return {"mean": float(np.mean(values)), "low": float(low), "high": float(high)}


def compare(name, ahead_form, coverage_form, prizes, tables, n_random, seed):
    """Exact odds and prize-table replay of both designs against random forms of the same size."""
    rows = len(ahead_form)
    randoms = random_forms(n_random, rows, seed)
    with ThreadPoolExecutor(WORKERS) as pool:
        random_odds = list(pool.map(lambda form: payout_odds(form.tolist(), prizes), randoms))
    exact = [{"draw": name, "form": label, "rows": rows, "cost": ROW_PRICE * rows,
              "jackpot_combinations": portfolio_odds(form)["jackpot_covered_outcomes"], **payout_odds(form, prizes)}
             for label, form in (("finish-ahead", ahead_form), ("coverage", coverage_form))]
    exact.append({"draw": name, "form": "random", "rows": rows, "cost": ROW_PRICE * rows, "forms": n_random,
                  "p_any_prize": float(np.mean([o["p_any_prize"] for o in random_odds])),
                  "p_ahead": float(np.mean([o["p_ahead"] for o in random_odds])),
                  "p_ahead_best": max(o["p_ahead"] for o in random_odds)})

    cost = ROW_PRICE * rows
    replayed = {"draws": len(tables), "rows": rows}
    for label, forms in (("finish-ahead", relabelled(ahead_form, n_random, seed + 1)),
                         ("coverage", relabelled(coverage_form, n_random, seed + 2)), ("random", randoms)):
        paid = replay(forms, tables)
        replayed[label] = {"draws_ahead": _spread((paid > cost).sum(axis=1)),
                           "draws_with_prize": _spread((paid > 0).sum(axis=1))}
    for label, form in (("finish-ahead", ahead_form), ("coverage", coverage_form)):
        paid = replay([form], tables)[0]
        replayed[label]["fixed_form"] = {"draws_ahead": int((paid > cost).sum()), "draws_with_prize": int((paid > 0).sum()),
                                         "paid": int(paid.sum()), "staked": cost * len(tables)}
    return exact, replayed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-forms", type=int, default=1000, help="Random forms per comparison (default: 1000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scan", action="store_true", help="Also score every stacking pattern for 2 to 14 rows")
    parser.add_argument("--tables", type=Path, default=FROZEN_TABLES, help="Prize tables to replay (default: frozen copy)")
    parser.add_argument("--fetch", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Read these draws from pais.co.il into results/finish-ahead/ and stop")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/finish-ahead/finish_ahead.json")
    args = parser.parse_args()
    if args.random_forms < 1 or args.seed < 0:
        parser.error("--random-forms must be positive and --seed nonnegative")
    if args.fetch:
        from lotto.experiments.draw_planner import _get

        first, last = args.fetch
        archive = read_archive()
        missing = [i for i in range(first, last + 1) if i not in archive]
        if first > last or missing:
            parser.error("--fetch needs FIRST <= LAST, both in the archive; run `lotto report` to add new draws")
        path = REPO_ROOT / "results/finish-ahead/prize_tables.csv"
        write_tables(path, fetch_tables(range(first, last + 1), archive, lambda url: _get(url, 20.0)))
        print(f"Saved {last - first + 1} prize tables to {path}")
        return

    tables = read_tables(args.tables)
    draws = load(clean_csv=None)
    result = {"question": "Which form most often pays more than it costs?",
              "assumption": "Independent uniform fair draws; prizes before tax",
              "configuration": {"random_forms": args.random_forms, "seed": args.seed, "tables": args.tables.name},
              "prizes": {"ordinary": ORDINARY_PRIZES, "bonus": BONUS_PRIZES}, "exact": [], "replay": {}}
    ordinary, bonus = [list(r) for r in AHEAD_ORDINARY_FORM], [list(r) for r in AHEAD_BONUS_FORM]
    for name, form, coverage, prizes, wanted in (
            ("ordinary", ordinary, design(len(ordinary)), ORDINARY_PRIZES, False),
            ("bonus", bonus, [list(r) for r in BONUS_FORM], BONUS_PRIZES, True)):
        exact, replayed = compare(name, form, coverage, prizes, [t for t in tables if t["bonus"] == wanted],
                                  args.random_forms, args.seed)
        result["exact"] += exact
        replayed["archive_at_typical_prizes"] = check = archive_check(form, prizes, draws)
        result["replay"][name] = replayed
        print(f"\n{name.capitalize()} draw, {len(form)} rows, {ROW_PRICE * len(form)} NIS (exact counts)")
        for row in exact:
            print(f"  {row['form']:<13} any prize {row['p_any_prize']:7.2%}   finish ahead {row['p_ahead']:7.2%}")
        print(f"  Replay on {replayed['draws']} official prize tables, draws finished ahead:")
        for label in ("finish-ahead", "coverage", "random"):
            spread = replayed[label]["draws_ahead"]
            fixed = replayed[label].get("fixed_form")
            note = f"; the fixed form: {fixed['draws_ahead']}" if fixed else ""
            print(f"  {label:<13} {spread['mean']:6.1f} on average, 95% of forms {spread['low']:.0f}-{spread['high']:.0f}{note}")
        print(f"  The fixed finish-ahead form over all {check['draws']:,} modern draws at typical prizes: "
              f"ahead {check['draws_ahead']} times, {check['expected']:.1f} expected")
    if args.scan:
        result["scan"] = {name: {str(n): scan_patterns(n, prizes)[:5] for n in range(2, 15, 2)}
                          for name, prizes in (("ordinary", ORDINARY_PRIZES), ("bonus", BONUS_PRIZES))}
        for name, sizes in result["scan"].items():
            print(f"\nBest repeat pattern by form size, {name} draw:")
            for n, best in sizes.items():
                print(f"  {n:>2} rows  {'+'.join(map(str, best[0]['copies'])):<16} finish ahead {best[0]['p_ahead']:7.2%}"
                      f"   any prize {best[0]['p_any_prize']:7.2%}")
    write_json(args.out, result)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
