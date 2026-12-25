"""The FunSearch quest: search, held-out check, freeze, future-draw test.

The archive is cut into three windows, in time order:

    | training draws ............ | held-out draws | ... | future draws (after the freeze) |
      the search scores here        scored after      the one look that counts
                                     the search

1. ``search`` evolves programs. Child processes receive the training draws
   only, so no candidate can see a held-out draw, and no score from one ever
   reaches the proposer.
2. ``validate`` scores the best programs by training score on the held-out
   draws. Every program whose held-out score is looked at is counted, across
   all calls, and the best held-out total is compared with the best of that
   many chance programs.
3. ``freeze`` picks one program and fixes how many future draws will judge it.
   The search cannot run again in that directory.
4. ``test`` waits for that many draws after the freeze, then scores the
   frozen program on exactly those draws, once.

Everything lives in one run directory, by default under ``results/``:
``manifest.json`` (the archive, split and limits, checked on every resume),
``candidates.jsonl`` (every distinct program ever proposed),
``database.json`` (the islands), ``validations.jsonl``, ``frozen.json``,
``test.json`` and ``report.json``.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from lotto.core.files import write_json
from lotto.funsearch import scoring
from lotto.funsearch.database import Database, Entry
from lotto.funsearch.proposers import ProposalFailed
from lotto.funsearch.sandbox import (
    CandidatePool,
    Draw,
    Limits,
    RejectedProgram,
    check_program,
    normalise,
    program_sha,
    run_candidate,
)

VERSION = "funsearch-generators-v1"

#: Where every search starts: a 64-bit linear congruential generator of the draw number.
SEED_PROGRAM = '''def generate(n, date, past):
    """A linear congruential generator of the draw number."""
    x = (n * 6364136223846793005 + 1442695040888963407) % 18446744073709551616
    return x
'''


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def draws_from_archive(raw_csv: str | Path) -> list[Draw]:
    """The modern-era draws, oldest first, as plain tuples for the child processes."""
    from lotto.core.data import load

    draws = load(raw_csv=str(raw_csv), clean_csv=None, refresh=False)
    out = []
    for day, balls, strong in zip(draws.dates, draws.balls, draws.strong):
        d = day.astype("datetime64[D]").astype(object)
        out.append(((d.year, d.month, d.day, d.weekday()), tuple(int(b) for b in balls), int(strong)))
    return out


def history_sha(draws: list[Draw]) -> str:
    return hashlib.sha256(json.dumps(draws, separators=(",", ":")).encode("ascii")).hexdigest()


def iso(draw: Draw) -> str:
    year, month, day, _ = draw[0]
    return f"{year:04d}-{month:02d}-{day:02d}"


def score(predictions: list, draws: list[Draw], targets: list[int]) -> dict:
    per_draw = [scoring.matches(p[0], draws[i][1]) for p, i in zip(predictions, targets)]
    strong = sum(p[1] == draws[i][2] for p, i in zip(predictions, targets))
    return scoring.summarise(per_draw, strong)


class Quest:
    """One run directory. All writes go through this class, from one process at a time."""

    def __init__(self, out_dir: Path):
        self.dir = Path(out_dir)
        self._lock = threading.Lock()

    # --- files -----------------------------------------------------------------------------

    def path(self, name: str) -> Path:
        return self.dir / name

    def read_json(self, name: str):
        path = self.path(name)
        return json.loads(path.read_text()) if path.exists() else None

    def read_lines(self, name: str) -> list[dict]:
        path = self.path(name)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def append_line(self, name: str, record: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path(name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()

    # --- the experiment's identity ---------------------------------------------------------------

    def open(self, draws: list[Draw], valid_draws: int, limits: Limits, source: dict) -> dict:
        """Create the manifest, or check that this archive and these settings match it.

        The split is pinned by the draws themselves: a later archive with new
        draws appended still matches, an archive whose old draws differ does not.
        """
        existing = self.read_json("manifest.json")
        if existing is not None:
            valid_stop = existing["split"]["valid_stop"]
            if len(draws) < valid_stop or history_sha(draws[:valid_stop]) != existing["archive"]["history_sha"]:
                raise ValueError("This archive does not contain the draws this run was split on; "
                                 "use a new --out-dir for a new experiment")
            if existing["limits"] != limits.to_json():
                raise ValueError("The limits differ from this run's; use a new --out-dir to change them")
            return existing
        if not 1 <= valid_draws < len(draws) - 50:
            raise ValueError("--valid-draws must leave at least 50 training draws")
        valid_stop = len(draws)
        train_stop = valid_stop - valid_draws
        manifest = {
            "version": VERSION, "created_at_utc": now(),
            "archive": {**source, "history_sha": history_sha(draws[:valid_stop]),
                        "first_date": iso(draws[0]), "last_date": iso(draws[valid_stop - 1])},
            "split": {"train_start": 0, "train_stop": train_stop, "valid_stop": valid_stop,
                      "train_dates": [iso(draws[0]), iso(draws[train_stop - 1])],
                      "valid_dates": [iso(draws[train_stop]), iso(draws[valid_stop - 1])]},
            "limits": limits.to_json(),
            "seed_program_sha": program_sha(SEED_PROGRAM),
        }
        write_json(self.path("manifest.json"), manifest)
        return manifest

    def manifest(self) -> dict:
        manifest = self.read_json("manifest.json")
        if manifest is None:
            raise ValueError(f"No run in {self.dir}; start one with `search`")
        return manifest

    # --- evaluating one program ------------------------------------------------------------------

    def evaluate(self, source: str, draws: list[Draw], targets: list[int], limits: Limits,
                 pool: CandidatePool | None = None) -> dict:
        """Check and run a program on these targets; a record with status and scores."""
        try:
            stats = check_program(source, limits)
        except RejectedProgram as exc:
            return {"status": "rejected", "reason": str(exc)}
        if pool is not None:  # the pool's children hold the training draws and nothing newer
            result = pool.run(source, targets)
        else:
            visible = draws[: max(targets) + 1]  # the child never receives a draw after the last target
            result = run_candidate(source, visible, targets, limits.timeout_seconds)
        record = {"status": result["status"], "chars": stats.chars, "constant_bits": stats.constant_bits}
        if result["status"] != "ok":
            record["reason"] = result["reason"]
            return record
        record["scores"] = score(result["predictions"], draws, targets)
        return record

    def candidates(self) -> dict[str, dict]:
        return {record["sha"]: record for record in self.read_lines("candidates.jsonl")}

    def _candidate_lines(self):
        path = self.path("candidates.jsonl")
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield line

    def known_shas(self) -> set[str]:
        """Every program already tried, read without parsing each line (a run can hold millions)."""
        shas = set()
        for line in self._candidate_lines():
            shas.add(line[9:73] if line.startswith('{"sha": "') else json.loads(line)["sha"])
        return shas

    def scan(self, top: int = 0, exclude: frozenset = frozenset(), want: frozenset = frozenset()) -> dict:
        """One pass over every program: status counts, the ``top`` best by training score
        (skipping ``exclude``), and the full records of the programs in ``want``."""
        statuses: dict[str, int] = {}
        best: list = []
        found: dict[str, dict] = {}
        for n, line in enumerate(self._candidate_lines()):
            record = json.loads(line)
            statuses[record["status"]] = statuses.get(record["status"], 0) + 1
            if record["sha"] in want:
                found[record["sha"]] = record
            if top and record["status"] == "ok" and record["sha"] not in exclude:
                key = (record["scores"]["total_matches"], -record["constant_bits"], -n)
                if len(best) < top:
                    heapq.heappush(best, (key, record))
                elif key > best[0][0]:
                    heapq.heapreplace(best, (key, record))
        ranked = [record for _, record in sorted(best, key=lambda item: item[0], reverse=True)]
        return {"statuses": statuses, "distinct": sum(statuses.values()), "top": ranked, "records": found}

    # --- 1. search -------------------------------------------------------------------------------

    def search(self, draws: list[Draw], proposer, iterations: int, *, workers: int = 1, n_islands: int = 4,
               reset_every: int = 100, seed: int = 0, max_seconds: float | None = None,
               log=print) -> dict:
        manifest = self.manifest()
        if self.path("frozen.json").exists():
            raise ValueError("This run is frozen; the search cannot continue. Use a new --out-dir.")
        limits = Limits(**manifest["limits"])
        split = manifest["split"]
        train_draws = draws[: split["train_stop"]]
        targets = list(range(split["train_start"], split["train_stop"]))
        records = self.known_shas()  # only the identities: a run can hold millions of programs
        state = self.read_json("state.json") or {"proposals": 0, "sessions": []}
        database_state = self.read_json("database.json")
        in_database = frozenset(sha for island in (database_state or {}).get("islands", []) for sha in island)
        entries = {sha: Entry(sha, r["source"], r["scores"]["mean_matches"], r["constant_bits"])
                   for sha, r in self.scan(want=in_database)["records"].items() if r["status"] == "ok"}
        database = (Database.from_json(database_state, entries) if database_state
                    else Database(n_islands))
        seed_sha = program_sha(SEED_PROGRAM)
        if seed_sha not in records:
            record = self._register(SEED_PROGRAM, seed_sha, draws=train_draws, targets=targets, limits=limits,
                                    island=None, parents=[], proposer="seed")
            if record["status"] != "ok":
                raise RuntimeError(f"The seed program failed: {record.get('reason')}")
            records.add(seed_sha)
            entries[seed_sha] = Entry(seed_sha, record["source"], record["scores"]["mean_matches"],
                                      record["constant_bits"])
        if not database_state:
            database.seed(entries[seed_sha])
        session = {"started_at_utc": now(), **proposer.config(), "requested_proposals": iterations,
                   "workers": workers, "seed": seed}
        counts = {"proposed": 0, "duplicate": 0, "failed_proposals": 0, "new": 0, "ok": 0}
        in_flight: set[str] = set()
        start = time.perf_counter()
        first = state["proposals"]
        reset_rng = random.Random(f"{seed}:reset:{first}")

        def one(step: int) -> None:
            if max_seconds is not None and time.perf_counter() - start > max_seconds:
                return
            rng = random.Random(f"{seed}:{step}")
            with self._lock:
                island, parents = database.sample(rng)
            try:
                source = proposer.propose(parents, rng)
                sha = program_sha(source)
            except ProposalFailed as exc:
                with self._lock:
                    counts["failed_proposals"] += 1
                log(f"  proposal {step}: failed ({exc})")
                return
            except SyntaxError:
                sha = hashlib.sha256(source.encode()).hexdigest()
            with self._lock:
                counts["proposed"] += 1
                if sha in records or sha in in_flight:
                    counts["duplicate"] += 1
                    return
                in_flight.add(sha)
            record = self._register(source, sha, draws=train_draws, targets=targets, limits=limits,
                                    island=island, parents=[p.sha for p in parents], proposer=proposer.name,
                                    pool=pool)
            with self._lock:
                in_flight.discard(sha)
                records.add(sha)
                counts["new"] += 1
                if record["status"] == "ok":
                    counts["ok"] += 1
                    entry = Entry(sha, record["source"], record["scores"]["mean_matches"], record["constant_bits"])
                    database.add(entry, island)
                    best = database.best()
                    if entry is best:
                        log(f"  proposal {step}: new best on training, mean matches {entry.score:.4f}")
                if reset_every and counts["new"] % reset_every == 0:
                    database.reset_weak_islands(reset_rng)
                    write_json(self.path("database.json"), database.to_json())

        steps = range(first, first + iterations)
        with CandidatePool(train_draws, workers, limits.timeout_seconds) as pool:
            if workers <= 1:
                for step in steps:
                    one(step)
            else:
                with ThreadPoolExecutor(max_workers=workers) as threads:
                    list(threads.map(one, steps))
        session.update(finished_at_utc=now(), elapsed_seconds=round(time.perf_counter() - start, 1),
                       **counts, usage=dict(getattr(proposer, "usage", {}) or {}))
        state["proposals"] = first + iterations
        state["sessions"].append(session)
        write_json(self.path("database.json"), database.to_json())
        write_json(self.path("state.json"), state)
        return session

    def _register(self, source: str, sha: str, *, draws, targets, limits, island, parents, proposer,
                  pool: CandidatePool | None = None) -> dict:
        try:
            text = normalise(source)
        except SyntaxError:
            text = source
        record = {"sha": sha, "created_at_utc": now(), "proposer": proposer, "island": island,
                  "parents": parents, **self.evaluate(source, draws, targets, limits, pool), "source": text}
        with self._lock:
            self.append_line("candidates.jsonl", record)
        return record

    # --- 2. the held-out check -------------------------------------------------------------------------

    def validate(self, draws: list[Draw], top: int) -> list[dict]:
        manifest = self.manifest()
        if self.path("frozen.json").exists():
            raise ValueError("This run is frozen; its held-out results are final")
        limits = Limits(**manifest["limits"])
        split = manifest["split"]
        if len(draws) < split["valid_stop"]:
            raise ValueError("The archive is shorter than this run's split")
        done = {row["sha"] for row in self.read_lines("validations.jsonl")}
        # Many evolved programs differ only in code that never runs. Programs whose training
        # results are identical almost surely predict alike, so only the first of each is shown.
        seen = {self._signature(row["train"]) for row in self.read_lines("validations.jsonl")}
        ranked = []
        for record in self.scan(top=top * 50, exclude=frozenset(done))["top"]:
            signature = self._signature(record["scores"])
            if signature not in seen and len(ranked) < top:
                seen.add(signature)
                ranked.append(record)
        targets = list(range(split["train_stop"], split["valid_stop"]))
        rows = []
        for record in ranked[:top]:
            result = run_candidate(record["source"], draws[: split["valid_stop"]], targets, limits.timeout_seconds)
            row = {"sha": record["sha"], "created_at_utc": now(), "status": result["status"],
                   "train": record["scores"]}
            if result["status"] == "ok":
                row["valid"] = score(result["predictions"], draws, targets)
            else:
                row["reason"] = result["reason"]
            self.append_line("validations.jsonl", row)
            rows.append(row)
        return rows

    @staticmethod
    def _signature(scores: dict) -> tuple:
        return scores["total_matches"], tuple(scores["match_counts"]), scores["strong_hits"]

    # --- 3. freeze, 4. the future-draw test --------------------------------------------------------

    def freeze(self, draws: list[Draw], sha: str | None, test_draws: int) -> dict:
        if self.path("frozen.json").exists():
            raise ValueError("Already frozen; a run has one champion")
        if test_draws < 1:
            raise ValueError("--test-draws must be positive")
        validated = [row for row in self.read_lines("validations.jsonl") if row["status"] == "ok"]
        if not validated:
            raise ValueError("Run `validate` first; a champion is chosen from validated programs")
        if sha:
            matching = [row for row in validated if row["sha"].startswith(sha)]
            if len(matching) != 1:
                raise ValueError(f"{len(matching)} validated programs match {sha!r}; give a longer prefix")
            champion = matching[0]
        else:
            champion = max(validated, key=lambda r: (r["valid"]["total_matches"], r["train"]["total_matches"]))
        source = self.scan(want=frozenset({champion["sha"]}))["records"][champion["sha"]]["source"]
        frozen = {
            "frozen_at_utc": now(), "sha": champion["sha"], "source": source,
            "archive_draws": len(draws), "archive_last_date": iso(draws[-1]),
            "archive_history_sha": history_sha(draws), "test_draws": test_draws,
            "programs_validated": len({row["sha"] for row in self.read_lines("validations.jsonl")}),
            "train": champion["train"], "valid": champion["valid"],
            "rule": f"Scored once, on the first {test_draws} draws after {iso(draws[-1])}.",
        }
        write_json(self.path("frozen.json"), frozen)
        return frozen

    def test(self, draws: list[Draw]) -> dict:
        frozen = self.read_json("frozen.json")
        if frozen is None:
            raise ValueError("Nothing is frozen yet; run `freeze` first")
        existing = self.read_json("test.json")
        if existing is not None:
            return existing
        start, needed = frozen["archive_draws"], frozen["test_draws"]
        if len(draws) < start or history_sha(draws[:start]) != frozen["archive_history_sha"]:
            raise ValueError("This archive does not contain the draws the run was frozen on")
        available = len(draws) - start
        if available < needed:
            return {"status": "waiting", "future_draws_so_far": available, "needed": needed,
                    "note": "No score is computed until the window is complete, so it cannot be peeked at."}
        limits = Limits(**self.manifest()["limits"])
        targets = list(range(start, start + needed))
        result = run_candidate(frozen["source"], draws[: start + needed], targets, limits.timeout_seconds)
        test = {"status": result["status"], "tested_at_utc": now(), "sha": frozen["sha"],
                "dates": [iso(draws[start]), iso(draws[start + needed - 1])]}
        if result["status"] == "ok":
            test["scores"] = score(result["predictions"], draws, targets)
            test["note"] = "One program, one look: p_one_program needs no correction."
        else:
            test["reason"] = result["reason"]
        write_json(self.path("test.json"), test)
        return test

    # --- the report --------------------------------------------------------------------------------

    def report(self) -> dict:
        manifest = self.manifest()
        scan = self.scan(top=1)
        statuses = scan["statuses"]
        split = manifest["split"]
        n_train = split["train_stop"] - split["train_start"]
        n_valid = split["valid_stop"] - split["train_stop"]
        report = {"version": VERSION, "written_at_utc": now(), "split": split,
                  "programs": {"distinct": scan["distinct"], **statuses},
                  "sessions": (self.read_json("state.json") or {}).get("sessions", [])}
        if scan["top"]:
            best = scan["top"][0]
            k = statuses["ok"]
            report["training"] = {
                "best_sha": best["sha"], "best": best["scores"],
                "chance_best_of_k_median_mean": round(scoring.best_of_m_quantile(n_train, k, 0.5) / n_train, 4),
                "chance_best_of_k_95_mean": round(scoring.best_of_m_quantile(n_train, k, 0.95) / n_train, 4),
                "note": ("Training scores are selected on and evolved programs are not independent, so the "
                         "chance-of-k figures only show how high the best training score is expected to "
                         "climb by luck. The held-out window is the test."),
            }
        rows = self.read_lines("validations.jsonl")
        scored = [r for r in rows if r["status"] == "ok"]
        if rows:
            m = len({r["sha"] for r in rows})
            held_out = {"programs_looked_at": m}
            if scored:
                best = max(scored, key=lambda r: r["valid"]["total_matches"])
                p = best["valid"]["p_one_program"]
                median = scoring.best_of_m_quantile(n_valid, m, 0.5)
                q95 = scoring.best_of_m_quantile(n_valid, m, 0.95)
                held_out.update({
                    "best_sha": best["sha"], "best": best["valid"],
                    "chance_best_of_m": {"median_total": median, "median_mean": round(median / n_valid, 4),
                                         "p95_total": q95, "p95_mean": round(q95 / n_valid, 4)},
                    "p_best_one_program": p, "p_corrected_for_m": scoring.bonferroni(p, m),
                    "verdict": ("beats chance after correcting for the programs looked at"
                                if scoring.bonferroni(p, m) < 0.05 else
                                "no better than the best of that many chance programs"),
                })
            report["held_out"] = held_out
        frozen = self.read_json("frozen.json")
        if frozen:
            report["frozen"] = {key: frozen[key] for key in ("sha", "frozen_at_utc", "archive_last_date",
                                                              "test_draws", "rule")}
        test = self.read_json("test.json")
        if test:
            report["test"] = test
        write_json(self.path("report.json"), report)
        return report
