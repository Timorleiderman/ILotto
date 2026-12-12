#!/usr/bin/env python3
"""FunSearch over generator programs: can a short program reproduce the draws?

Four steps, each its own command, all sharing one run directory:

    uv run lotto run funsearch search --proposer mutation --iterations 200
    uv run lotto run funsearch validate --top 10
    uv run lotto run funsearch freeze --test-draws 50
    uv run lotto run funsearch test

``search`` evolves programs on the training draws only. ``validate`` scores
the best of them on held-out draws the search never saw, and compares the
best with the best of that many chance programs. ``freeze`` fixes one
champion and a number of future draws; ``test`` scores it once those draws
exist. ``status`` prints the report without running anything.

Proposers: ``mutation`` (no model, free), ``claude`` (the Anthropic API,
billed; run with ``uv run --with anthropic``), ``ollama`` (a local model).
Rerunning ``search`` with the same ``--out-dir`` continues the same search.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lotto.core import paths

DEFAULT_OUT = paths.REPO_ROOT / "results" / "funsearch" / "default"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="the run directory")
    common.add_argument("--raw-csv", type=Path, help="archive to read (default: input/Orig_IL_lotto.csv)")
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", parents=[common], help="evolve programs on the training draws")
    search.add_argument("--proposer", choices=["mutation", "claude", "ollama"], default="mutation")
    search.add_argument("--iterations", type=int, default=200, help="proposals in this session")
    search.add_argument("--workers", type=int, default=1, help="proposals evaluated in parallel")
    search.add_argument("--islands", type=int, default=4, help="islands, for a new run")
    search.add_argument("--reset-every", type=int, default=100, help="new programs between island resets")
    search.add_argument("--seed", type=int, default=0)
    search.add_argument("--max-seconds", type=float, help="stop proposing after this long")
    search.add_argument("--valid-draws", type=int, default=300,
                        help="the newest draws, held out from the search (new run only)")
    search.add_argument("--model", help="claude: default claude-opus-5-5; ollama: required, e.g. qwen3-coder")
    search.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                        help="claude only")
    search.add_argument("--ollama-url", default="http://localhost:11434")
    search.add_argument("--max-chars", type=int, help="limit on program length (new run only)")
    search.add_argument("--max-constant-bits", type=float, help="the memorisation guard (new run only)")
    search.add_argument("--timeout", type=float, help="seconds per evaluation (new run only)")

    validate = commands.add_parser("validate", parents=[common], help="score the best programs on held-out draws")
    validate.add_argument("--top", type=int, default=10, help="programs to look at, best training scores first")

    freeze = commands.add_parser("freeze", parents=[common], help="fix one champion for the future-draw test")
    freeze.add_argument("--sha", help="champion's id prefix (default: best held-out score)")
    freeze.add_argument("--test-draws", type=int, default=50, help="future draws that will judge it")

    commands.add_parser("test", parents=[common], help="score the frozen champion on future draws")
    commands.add_parser("status", parents=[common], help="print the report")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    from lotto.core.data import RAW_CSV
    from lotto.core.files import sha256_file
    from lotto.funsearch.quest import Quest, draws_from_archive
    from lotto.funsearch.sandbox import DEFAULT_LIMITS, Limits

    quest = Quest(args.out_dir)
    raw = Path(args.raw_csv or RAW_CSV)
    try:
        if args.command == "status":
            print(json.dumps(quest.report(), indent=2))
            return 0
        draws = draws_from_archive(raw)
        if args.command == "search":
            existing = quest.read_json("manifest.json")
            limits = Limits(**existing["limits"]) if existing else Limits(
                max_chars=args.max_chars or DEFAULT_LIMITS.max_chars,
                max_constant_bits=args.max_constant_bits or DEFAULT_LIMITS.max_constant_bits,
                max_collection=DEFAULT_LIMITS.max_collection,
                timeout_seconds=args.timeout or DEFAULT_LIMITS.timeout_seconds,
            )
            source = {"archive_file": raw.name, "archive_sha256": sha256_file(raw)}
            manifest = quest.open(draws, args.valid_draws, limits, source)
            proposer = make_proposer(args, limits, parser)
            split = manifest["split"]
            print(f"Training on draws {split['train_dates'][0]}..{split['train_dates'][1]}; "
                  f"{split['valid_stop'] - split['train_stop']} newer draws held out. "
                  f"Proposer: {proposer.name}.", file=sys.stderr)
            quest.search(draws, proposer, args.iterations, workers=args.workers, n_islands=args.islands,
                         reset_every=args.reset_every, seed=args.seed, max_seconds=args.max_seconds,
                         log=lambda line: print(line, file=sys.stderr))
        elif args.command == "validate":
            rows = quest.validate(draws, args.top)
            print(f"Looked at {len(rows)} more programs on the held-out draws.", file=sys.stderr)
        elif args.command == "freeze":
            frozen = quest.freeze(draws, args.sha, args.test_draws)
            print(f"Frozen {frozen['sha'][:12]}. {frozen['rule']}", file=sys.stderr)
        elif args.command == "test":
            result = quest.test(draws)
            if result["status"] == "waiting":
                print(json.dumps(result, indent=2))
                return 0
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(quest.report(), indent=2))
    return 0


def make_proposer(args, limits, parser):
    from lotto.funsearch.proposers import ClaudeProposer, MutationProposer, OllamaProposer

    if args.proposer == "mutation":
        return MutationProposer()
    if args.proposer == "claude":
        return ClaudeProposer(limits, model=args.model or "claude-opus-5-5", effort=args.effort)
    if not args.model:
        parser.error("--proposer ollama needs --model, for example --model qwen3-coder")
    return OllamaProposer(limits, model=args.model, base_url=args.ollama_url)


if __name__ == "__main__":
    raise SystemExit(main())
