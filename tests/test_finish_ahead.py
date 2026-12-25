"""Forms built to finish a draw ahead: exact counts, the fixed forms and the replay."""

import csv
import json
from itertools import combinations

import numpy as np
import pytest

from lotto.core.data import load
from lotto.experiments import finish_ahead as experiment
from lotto.tickets.coverage import portfolio_odds
from lotto.tickets.draw_plan import BONUS_FORM, ORDINARY_FORM
from lotto.tickets.finish_ahead import (
    AHEAD_BONUS_FORM,
    AHEAD_ORDINARY_FORM,
    BONUS_PRIZES,
    ORDINARY_PRIZES,
    payout_odds,
    stacked_form,
)
from tests import SNAPSHOT
from tests.test_draw_plan import _page


def _reference(rows, prizes, cost):
    """Independent count of (any prize, ahead) by Python sets, over every draw the rows can win."""
    winners = {}
    for index, row in enumerate(rows):
        main = set(row[:6])
        rest = [n for n in range(1, 38) if n not in main]
        for hits in range(3, 7):
            for inside in combinations(sorted(main), hits):
                for outside in combinations(rest, 6 - hits):
                    winners.setdefault(frozenset(inside + outside), []).append((index, hits))
    any_prize = 7 * len(winners)
    ahead = 0
    for hit in winners.values():
        for strong in range(1, 8):
            paid = sum(prizes[2 * (6 - hits) + (rows[i][6] != strong)] for i, hits in hit)
            ahead += paid > cost
    return any_prize, ahead


@pytest.mark.parametrize("prizes", [ORDINARY_PRIZES, BONUS_PRIZES])
def test_payout_odds_match_an_independent_enumeration(prizes):
    rows = [[1, 2, 3, 4, 5, 6, 1], [1, 2, 3, 4, 5, 6, 2], [4, 5, 6, 7, 8, 9, 2], [20, 21, 22, 23, 24, 25, 7]]
    odds = payout_odds(rows, prizes)
    assert (odds["any_prize_outcomes"], odds["ahead_outcomes"]) == _reference(rows, prizes, 12)
    assert odds["cost"] == 12 and odds["total_full_outcomes"] == 16_273_488


def test_breaking_even_is_not_ahead():
    row = [[1, 2, 3, 4, 5, 6, 1]]
    three_only = (0, 0, 0, 0, 0, 0, 0, 3)
    assert payout_odds(row, three_only)["ahead_outcomes"] == 0
    assert payout_odds(row, (0, 0, 0, 0, 0, 0, 0, 4))["ahead_outcomes"] == 539_400


def test_any_prize_agrees_with_the_coverage_evaluator():
    rows = [list(row) for row in BONUS_FORM]
    assert payout_odds(rows, BONUS_PRIZES)["p_any_prize"] == pytest.approx(portfolio_odds(rows)["p_any_prize"])


def test_payout_odds_reject_bad_prizes():
    for prizes in ((1, 2), (0, 0, 0, 0, 0, 0, 0, -1), (0, 0, 0, 0, 0, 0, 0, 1.5)):
        with pytest.raises(ValueError):
            payout_odds([[1, 2, 3, 4, 5, 6, 1]], prizes)


def test_stacked_form_repeats_mains_with_different_strong_numbers():
    rows = stacked_form([(1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12)], (3, 2))
    assert [row[:6] for row in rows] == [[1, 2, 3, 4, 5, 6]] * 3 + [[7, 8, 9, 10, 11, 12]] * 2
    assert len({tuple(row) for row in rows}) == 5
    for copies in ((8, 1), (0, 1), (1,)):
        with pytest.raises(ValueError):
            stacked_form([(1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12)], copies)


@pytest.mark.parametrize("form, plain, prizes, size", [
    (AHEAD_ORDINARY_FORM, ORDINARY_FORM, ORDINARY_PRIZES, 6), (AHEAD_BONUS_FORM, BONUS_FORM, BONUS_PRIZES, 14)])
def test_fixed_forms_keep_every_jackpot_combination_and_beat_the_planner_form(form, plain, prizes, size):
    rows = [list(row) for row in form]
    assert len(rows) == size == portfolio_odds(rows)["jackpot_covered_outcomes"]
    assert payout_odds(rows, prizes)["p_ahead"] > payout_odds([list(r) for r in plain], prizes)["p_ahead"]


def test_ordinary_form_is_ahead_whenever_it_wins():
    """Two copies of the fixed 10 NIS prize already exceed the 18 NIS cost."""
    odds = payout_odds([list(row) for row in AHEAD_ORDINARY_FORM], ORDINARY_PRIZES)
    assert odds["ahead_outcomes"] == odds["any_prize_outcomes"]


TABLE = {"draw_id": 1, "bonus": False, "balls": [1, 2, 3, 20, 21, 22], "strong": 5,
         "first_prize": 5_000_000, "second_prize": 750_000,
         "prizes": [0, 0, 4000, 700, 150, 50, 38, 10]}


def test_replay_pays_the_published_prizes():
    rows = np.asarray([[[1, 2, 3, 4, 5, 6, 5], [1, 2, 3, 4, 5, 6, 6]]])
    paid = experiment.replay(rows, [TABLE, {**TABLE, "balls": [1, 2, 30, 31, 32, 33]}])
    assert paid.tolist() == [[48, 0]]


def test_replay_uses_the_announced_prize_when_a_top_tier_had_no_winner():
    rows = np.asarray([[[1, 2, 3, 20, 21, 22, 5], [1, 2, 3, 20, 21, 22, 6]]])
    assert experiment.replay(rows, [TABLE]).tolist() == [[5_750_000]]


def test_replay_refuses_a_lower_tier_without_a_published_prize():
    rows = np.asarray([[[1, 2, 3, 20, 21, 9, 5]]])
    with pytest.raises(ValueError, match="no published prize"):
        experiment.replay(rows, [{**TABLE, "prizes": [0, 0, 0, 700, 150, 50, 38, 10]}])


def test_tables_round_trip(tmp_path):
    path = tmp_path / "tables.csv"
    experiment.write_tables(path, [TABLE, {**TABLE, "draw_id": 2, "bonus": True}])
    assert experiment.read_tables(path) == [TABLE, {**TABLE, "draw_id": 2, "bonus": True}]


def test_frozen_tables_are_complete_and_match_the_committed_archive():
    tables = experiment.read_tables(experiment.FROZEN_TABLES)
    ids = [t["draw_id"] for t in tables]
    assert ids == list(range(3400, 3985))
    with open(experiment.RAW_CSV, encoding="latin-1") as stream:
        archive = {int(r[0]): [int(x) for x in r[2:9]] for r in list(csv.reader(stream))[1:]}
    for table in tables:
        assert [*table["balls"], table["strong"]] == archive[table["draw_id"]]
        assert table["prizes"][7] == (15 if table["bonus"] else 10)


def test_command_writes_a_small_offline_run(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["finish-ahead", "--random-forms", "20", "--out", str(out)])
    experiment.main()
    result = json.loads(out.read_text())
    assert {row["draw"] for row in result["exact"]} == {"ordinary", "bonus"}
    assert result["replay"]["ordinary"]["draws"] + result["replay"]["bonus"]["draws"] == 585
    assert "finish ahead" in capsys.readouterr().out


def test_copy_patterns_are_every_split_the_seven_strong_numbers_allow():
    assert experiment.copy_patterns(4) == [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    assert (8,) not in experiment.copy_patterns(8) and (7, 1) in experiment.copy_patterns(8)


def test_pattern_scan_finds_that_pairs_win_for_four_ordinary_rows():
    best = experiment.scan_patterns(4, ORDINARY_PRIZES)[0]
    assert best["copies"] == [2, 2] and best["p_ahead"] == pytest.approx(0.0833, abs=1e-4)


def test_fetched_page_becomes_a_table_and_a_double_only_tier_uses_half_its_prize():
    page = _page(draw_id=3929, prizes=(0, 250000, 4843, 693, 135, 48, 34, 10))
    archive = {3929: [1, 2, 3, 4, 5, 6, 7]}
    table = experiment.fetch_tables([3929], archive, get=lambda url: page)[0]
    assert table == {"draw_id": 3929, "bonus": False, "balls": [1, 2, 3, 4, 5, 6], "strong": 7,
                     "first_prize": 40_000_000, "second_prize": 750_000,
                     "prizes": [0, 250000, 4843, 693, 135, 48, 34, 10]}
    double_only = page.replace("<b>4,843 ₪</b>", "<b>0 ₪</b>")
    assert experiment.fetch_tables([3929], archive, get=lambda url: double_only)[0]["prizes"][2] == 4843


def test_fetch_refuses_a_page_for_another_draw():
    with pytest.raises(ValueError, match="draw 3929"):
        experiment.fetch_tables([3930], {3930: [1, 2, 3, 4, 5, 6, 7]}, get=lambda url: _page(draw_id=3929))


def test_archive_replay_counts_draws_ahead_at_typical_prizes():
    draws = load(SNAPSHOT, clean_csv=None)
    form = [list(row) for row in AHEAD_ORDINARY_FORM]
    check = experiment.archive_check(form, ORDINARY_PRIZES, draws)
    mains = {tuple(row[:6]) for row in form}
    wins = sum(any(len(set(m) & set(balls)) >= 3 for m in mains) for balls in draws.balls.tolist())
    assert check["draws"] == len(draws) and check["draws_ahead"] == wins
    assert check["expected"] == pytest.approx(len(draws) * payout_odds(form, ORDINARY_PRIZES)["p_ahead"])
