"""The FunSearch quest: the sandbox, the memorisation guard, the split, and the exact baselines."""

import random

import numpy as np
import pytest

from lotto.funsearch import quest as quest_module
from lotto.funsearch import scoring
from lotto.funsearch.database import Database, Entry
from lotto.funsearch.proposers import MutationProposer, ProposalFailed, build_prompt, extract_code
from lotto.funsearch.quest import SEED_PROGRAM, Quest, draws_from_archive
from lotto.funsearch.sandbox import (
    DEFAULT_LIMITS,
    CandidatePool,
    Limits,
    RejectedProgram,
    as_ticket,
    check_program,
    predict,
    program_sha,
    run_candidate,
    top_six,
)
from tests import SNAPSHOT


@pytest.fixture(scope="module")
def draws():
    return draws_from_archive(SNAPSHOT)


# --- the static check ------------------------------------------------------------------------


def test_seed_program_passes_and_costs_its_constants():
    stats = check_program(SEED_PROGRAM)
    assert 180 < stats.constant_bits < 200  # three 64-bit constants


@pytest.mark.parametrize("source, reason", [
    ("import os\ndef generate(n, date, past):\n    return 1\n", "only function definitions"),
    ("def generate(n, date, past):\n    import os\n    return 1\n", "Import"),
    ("def generate(n, date, past):\n    return n.__class__\n", "attribute"),
    ("def generate(n, date, past):\n    math.floor = abs\n    return 1\n", "assigning to the attribute"),
    ("def generate(n, date, past):\n    return (x for x in ()).gi_frame\n", "attribute"),
    ("def generate(n, date, past):\n    return eval('1')\n", "name"),
    ("def generate(n, date):\n    return 1\n", "signature"),
    ("def generate(n, date, past, memo={}):\n    return 1\n", "without defaults"),
    ("def generate(n, date, past):\n    return '{0.x}'.format(n)\n", "attribute"),
    ("def generate(n, date, past):\n    return [" + ", ".join(map(str, range(17))) + "][0]\n", "literal"),
    ("def helper(n):\n    return n\n", "must define generate"),
    ("def generate(n, date, past):\n    return (\n", "syntax"),
])
def test_static_check_rejects(source, reason):
    with pytest.raises(RejectedProgram, match=reason):
        check_program(source)


def memoriser(draws, count):
    lines = ["def generate(n, date, past):"]
    for i in range(count):
        lines.append(f"    if n == {i}:\n        return ({draws[i][1]}, {draws[i][2]})")
    lines.append("    return 0")
    return "\n".join(lines) + "\n"


def test_memorisation_guard_rejects_a_lookup_table_and_the_window_exposes_it(draws):
    source = memoriser(draws, 60)
    with pytest.raises(RejectedProgram, match="memorisation guard"):
        check_program(source)
    # With the guard switched off, the table is perfect on what it stored and chance elsewhere.
    stored = predict(source, draws[:60], list(range(60)))
    assert all(scoring.matches(p[0], d[1]) == 6 for p, d in zip(stored, draws))
    unseen = predict(source, draws[:400], list(range(100, 400)))
    mean = np.mean([scoring.matches(p[0], draws[i][1]) for p, i in zip(unseen, range(100, 400))])
    assert abs(mean - scoring.BASELINE_MATCHES) < 0.25


def test_identity_ignores_formatting_and_docstrings():
    variant = '# a comment\ndef generate(n, date, past):\n    """Doc."""\n    x = (n*6364136223846793005 ' \
              '+ 1442695040888963407) % 18446744073709551616\n    return x\n'
    assert program_sha(variant) == program_sha(SEED_PROGRAM)


# --- running programs -------------------------------------------------------------------------


def test_past_holds_only_earlier_draws(draws):
    source = ("def generate(n, date, past):\n"
              "    if len(past) != n:\n        raise ValueError('lookahead')\n"
              "    return n\n")
    assert len(predict(source, draws[:50], list(range(50)))) == 50


def test_child_reports_errors_nondeterminism_and_timeouts(draws):
    ok = run_candidate(SEED_PROGRAM, draws[:20], list(range(20)), timeout=20)
    assert ok["status"] == "ok" and len(ok["predictions"]) == 20
    noisy = "def generate(n, date, past):\n    return Random().getrandbits(64)\n"
    result = run_candidate(noisy, draws[:40], list(range(40)), timeout=20)
    assert result["status"] == "error" and "non-deterministic" in result["reason"]
    escape = "def generate(n, date, past):\n    return open('/etc/passwd')\n"
    assert "NameError" in run_candidate(escape, draws[:5], [0], timeout=20)["reason"]
    spin = "def generate(n, date, past):\n    while True:\n        pass\n"
    assert run_candidate(spin, draws[:5], [0], timeout=1)["status"] == "timeout"


def test_pool_matches_a_fresh_child_and_recovers(draws):
    targets = list(range(40))
    expected = run_candidate(SEED_PROGRAM, draws[:40], targets, timeout=20)["predictions"]
    spin = "def generate(n, date, past):\n    while True:\n        pass\n"
    crash = "def generate(n, date, past):\n    return [0] * 10 ** 12\n"
    with CandidatePool(draws[:40], workers=1, timeout=1, recycle_every=2) as pool:
        assert pool.run(SEED_PROGRAM, targets)["predictions"] == expected
        assert pool.run(spin, [0])["status"] == "timeout"
        assert pool.run(crash, [0])["status"] == "error"
        for _ in range(3):  # across a recycle, the answers stay the same
            assert pool.run(SEED_PROGRAM, targets)["predictions"] == expected
        with pytest.raises(ValueError, match="beyond"):
            pool.run(SEED_PROGRAM, [40])


def test_ticket_conversions():
    balls, strong = as_ticket(0)
    assert balls == (1, 2, 3, 4, 5, 6) and strong == 1
    assert as_ticket(([6, 5, 4, 3, 2, 1], 7)) == ((1, 2, 3, 4, 5, 6), 7)
    for bad in (([1, 1, 2, 3, 4, 5], 1), ([1, 2, 3, 4, 5, 38], 1), ([1, 2, 3, 4, 5, 6], 8), "x"):
        with pytest.raises(ValueError):
            as_ticket(bad)
    assert top_six([0] * 37) == (1, 2, 3, 4, 5, 6)


# --- the exact baselines ------------------------------------------------------------------------


def test_baselines_are_exact():
    assert scoring.MATCH_PMF.sum() == pytest.approx(1.0)
    assert scoring.MATCH_PMF @ np.arange(7) == pytest.approx(36 / 37)
    pmf = scoring.total_pmf(300)
    assert pmf @ np.arange(len(pmf)) == pytest.approx(300 * 36 / 37)
    assert scoring.p_at_least(0, 300) == 1.0
    assert scoring.best_of_m_quantile(300, 1, 0.5) < scoring.best_of_m_quantile(300, 100, 0.5)
    assert scoring.strong_p_at_least(0, 50) == 1.0
    assert scoring.strong_p_at_least(50, 50) == pytest.approx((1 / 7) ** 50)
    assert scoring.bonferroni(0.02, 10) == pytest.approx(0.2)


# --- the population and the proposers ---------------------------------------------------------


def test_database_samples_from_one_island_and_resets_the_weak_half():
    database = Database(4)
    database.seed(Entry("a", SEED_PROGRAM, 0.97, 10))
    database.add(Entry("b", SEED_PROGRAM, 1.10, 10), 2)
    _, parents = database.sample(random.Random(0), k=2)
    assert parents == sorted(parents, key=lambda e: e.score)
    database.reset_weak_islands(random.Random(0))
    assert database.best().sha == "b"
    assert sum(1 for i in database.islands if i.best().sha == "b") >= 2


def test_mutation_proposer_is_reproducible():
    parent = [Entry("s", SEED_PROGRAM, 0.97, 187)]
    first = MutationProposer().propose(parent, random.Random(5))
    assert first == MutationProposer().propose(parent, random.Random(5))
    assert program_sha(first) != program_sha(SEED_PROGRAM)


def test_prompt_and_reply_parsing():
    prompt = build_prompt([Entry("s", SEED_PROGRAM, 0.9731, 187)], DEFAULT_LIMITS)
    assert "0.9731" in prompt and "512 bits" in prompt
    reply = "<think>hmm</think>Here:\n```python\ndef generate(n, date, past):\n    return n\n```\n"
    assert extract_code(reply).startswith("def generate")
    with pytest.raises(ProposalFailed):
        extract_code("I cannot help with that.")


# --- the whole quest ------------------------------------------------------------------------------


def test_search_never_hands_held_out_draws_to_a_program(draws, tmp_path, monkeypatch):
    quest = Quest(tmp_path)
    quest.open(draws, 300, DEFAULT_LIMITS, {"archive_file": "snapshot"})
    seen = []
    real_run, real_pool = quest_module.run_candidate, quest_module.CandidatePool

    def spy(source, visible, targets, timeout):
        seen.append((len(visible), max(targets)))
        return real_run(source, visible, targets, timeout)

    class SpyPool(real_pool):
        def run(self, source, targets):
            seen.append((len(self.draws), max(targets)))
            return super().run(source, targets)

    monkeypatch.setattr(quest_module, "run_candidate", spy)
    monkeypatch.setattr(quest_module, "CandidatePool", SpyPool)
    quest.search(draws, MutationProposer(), 3, log=lambda line: None)
    train_stop = len(draws) - 300
    assert len(seen) > 1 and all(length <= train_stop and target < train_stop for length, target in seen)


def test_validate_counts_every_look_then_freeze_and_test_once(draws, tmp_path):
    past, future = draws[:-8], draws
    quest = Quest(tmp_path)
    quest.open(past, 200, DEFAULT_LIMITS, {"archive_file": "snapshot"})
    quest.search(past, MutationProposer(), 6, log=lambda line: None)
    quest.validate(past, top=2)
    quest.validate(past, top=2)
    report = quest.report()
    assert report["held_out"]["programs_looked_at"] == 4
    signatures = [Quest._signature(row["train"]) for row in quest.read_lines("validations.jsonl")]
    assert len(set(signatures)) == len(signatures)  # look-alike programs are shown once
    assert report["held_out"]["p_corrected_for_m"] >= report["held_out"]["p_best_one_program"]
    frozen = quest.freeze(past, None, test_draws=5)
    with pytest.raises(ValueError, match="frozen"):
        quest.search(past, MutationProposer(), 1, log=lambda line: None)
    with pytest.raises(ValueError, match="Already frozen"):
        quest.freeze(past, None, test_draws=5)
    assert quest.test(past)["status"] == "waiting"
    result = quest.test(future)
    assert result["status"] == "ok" and result["scores"]["draws"] == 5 and result["sha"] == frozen["sha"]
    assert quest.test(future) == result


def test_a_run_refuses_a_different_archive_or_limits(draws, tmp_path):
    quest = Quest(tmp_path)
    quest.open(draws, 300, DEFAULT_LIMITS, {"archive_file": "snapshot"})
    quest.open(draws + [((2026, 11, 7, 5), (1, 2, 3, 4, 5, 6), 1)], 300, DEFAULT_LIMITS, {})
    altered = [((2012, 1, 3, 1), (1, 2, 3, 4, 5, 6), 1)] + draws[1:]
    with pytest.raises(ValueError, match="does not contain"):
        quest.open(altered, 300, DEFAULT_LIMITS, {})
    with pytest.raises(ValueError, match="limits"):
        quest.open(draws, 300, Limits(max_constant_bits=1024), {})
