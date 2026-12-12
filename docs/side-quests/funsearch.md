# Side quest: evolving a generator with FunSearch

!!! abstract "The concept, in a minute"

    **The question.** The [seed search](seed-search.md) tried one invented generator with
    billions of seeds. What if the generator itself is searched for: can a short program,
    evolved by a language model, reproduce the draws better than chance?

    **The answer so far.** No. A free run of about ten million distinct programs from a
    mutation operator (no language model) found a champion at 1.128 matching balls per draw
    on the training draws, against 0.973 by chance. On the 300 draws it never saw it scored
    0.990, and the best held-out score of any program checked, corrected for every look,
    has a p-value of 1.0.

    **Why it matters.** It is the cleanest demonstration in the project of why a search must
    be judged on data it never touched, and of how many tries a "best" result has to be
    compared against.

Code: `lotto/funsearch/` (start with `quest.py`), command `uv run lotto run funsearch`.

## The idea

[FunSearch](https://www.nature.com/articles/s41586-023-06924-6) evolves short programs. A
language model is shown a few of the best programs so far and asked for a better one; an
evaluator scores the new program; an island population keeps the search from collapsing onto
one early lucky program. Here a program is a lottery generator:

```python
def generate(n, date, past):
    """n: the draw's position since 2012; date: (year, month, day, weekday);
    past: the earlier draws, oldest first."""
    x = (n * 6364136223846793005 + 1442695040888963407) % 18446744073709551616
    return x  # an int is mapped onto the 16,273,488 tickets; (balls, strong) also works
```

That linear congruential generator is where every search starts. The score is the mean number
of matching balls.

## How it works

The archive is cut into three windows, in time order, and each one has its own job.

```mermaid
flowchart LR
  T["training draws<br/>2012 … 2024"] --> S["search:<br/>propose, score, keep the best"]
  S --> B["the best programs<br/>by training score"]
  V["held-out draws<br/>the newest 300"] --> C{"held-out check:<br/>better than the best of<br/>that many chance programs?"}
  B --> C
  C --> F["freeze one champion<br/>and a number of future draws"]
  U["future draws<br/>after the freeze"] --> X{"one look"}
  F --> X

  class T,V,U data
  class S learn
  class C,X op
  class B,F out
  classDef data fill:none,stroke:#8a8a85,stroke-width:1.5px
  classDef learn fill:#2a78d626,stroke:#2a78d6,stroke-width:2px
  classDef op fill:none,stroke:#8a8a85,stroke-width:1.5px,stroke-dasharray:4 3
  classDef out fill:#199e7026,stroke:#199e70,stroke-width:2.5px
  classDef flaw fill:#e3494826,stroke:#e34948,stroke-width:3px
```

**The search sees the training draws only.** Each program runs in a fresh child process that
is handed the training draws and nothing newer, and `past` never contains the draw being
predicted. The language model sees programs and their training scores, never a draw.

**Every look is counted.** `validate` scores the best programs on the held-out draws. Every
program whose held-out score has been looked at, across all calls, is counted as `m`, and the
best held-out total is compared with the best of `m` chance programs. Any fixed ticket matches
with the exact hypergeometric law, so these baselines are exact, not simulated; the p-value is
multiplied by `m`.

**Memorisation is capped.** A program that stores the training draws would "predict" them
perfectly and say nothing about the future. Every constant in a program is charged its size in
bits (an integer `c` costs log2(|c| + 1), a float 64, a string character 8), and the total may
not exceed 512 bits: room for a few 64-bit generator constants, while one draw alone carries
about 24 bits. A test keeps a lookup-table program as a control: rejected by the cap, and with
the cap switched off, perfect on what it stored and chance everywhere else.

**The final test is in the future.** `freeze` fixes one champion and how many future draws will
judge it. No score is computed until all of them exist, so the window cannot be peeked at, and
the result is stored once. The search cannot continue in a frozen run.

**Why the future matters here.** A language model may have read past Israeli Lotto results
during its training. Only draws held after the freeze are certainly unknown to every program
and every model.

## Run it

```bash
uv run lotto run funsearch search --iterations 500 --workers 4
uv run lotto run funsearch validate --top 10
uv run lotto run funsearch status
```

The default proposer is a mutation operator: it changes a constant, swaps an operator or
splices in a term. It needs no model and costs nothing, and 500 programs take about 15 seconds.

To let Claude write the programs (billed per call to the Anthropic API):

```bash
ant auth login   # or set ANTHROPIC_API_KEY
uv run --with anthropic lotto run funsearch search --proposer claude --iterations 200 --workers 4
```

The default model is `claude-opus-5-5`; `--model claude-haiku-5-5` is far cheaper per call. The
report records the tokens each session used.

To use a model on your own machine through [Ollama](https://ollama.com):

```bash
uv run lotto run funsearch search --proposer ollama --model qwen3-coder --iterations 200
```

When the held-out check is done:

```bash
uv run lotto run funsearch freeze --test-draws 50   # the best held-out program, judged by the next 50 draws
uv run lotto run funsearch test                     # after `lotto report` has fetched them
```

Each run lives in `results/funsearch/default/` unless `--out-dir` says otherwise; rerunning
`search` there continues the same search. The run directory holds every program ever
proposed (`candidates.jsonl`), every held-out look (`validations.jsonl`) and `report.json`.

## Result: the first dry run (11 December 2026)

Mutation proposer, 500 proposals, 477 distinct programs, archive through 14 November 2026:
1,364 training draws (January 2012 to April 2024), 300 held out.

| Measure | Value |
|---|---:|
| Best training score, mean matches | 1.066 |
| Chance for one program | 0.973 |
| The same score's p-value, if it were one program | 0.00003 |
| What the best of 469 chance programs reaches (median) | 1.041 |
| Programs looked at on the held-out draws | 10 |
| Best held-out score | 0.973 |
| What the best of 10 chance programs reaches (median) | 1.047 |
| Held-out p-value, corrected for 10 looks | 1.0 |
| Held-out score of the training champion | 0.933 |

Read as one program, the training champion would be a one-in-38,000 result. Read as the best
of 469, it is ordinary, and on draws it never saw it scored below chance.

## Result: ten million programs (12 December 2026)

Mutation proposer, about 15 million proposals over 25 hours on four cores, same archive and split.
The run's files are on the branch `claude/funsearch-10m-checkpoints`, under
`checkpoints/funsearch-10m/`.

| Measure | 800,000 proposals | Final |
|---|---:|---:|
| Distinct programs | 596,707 | 10,472,662 |
| Best training score, mean matches | 1.111 | 1.128 |
| What the best of that many chance programs reaches (95th percentile) | 1.093 | 1.105 |
| Programs looked at on the held-out draws (cumulative) | 10 | 11 |
| Best held-out score | 1.017 | 1.017 |
| What the best of that many chance programs reaches (median) | 1.047 | 1.047 |
| Held-out p-value, if it were one program | 0.19 | 0.19 |
| Held-out p-value, corrected for every look | 1.0 | 1.0 |
| Held-out score of the training champion | 1.017 | 0.990 |

Chance for one program is 0.973 throughout.

The training champion climbed above what ten million independent chance programs would reach.
Evolved programs are not independent and the search selects on these very draws, so that is
fitting the past, not foresight: on the 300 draws it never saw, the new champion scored 0.990,
a result one program in three would match by luck (p = 0.37).

The ten programs checked at 800,000 proposals all gave identical training results, so they were
one program ten times over; that is why `validate` now skips look-alikes. At the end, the top 500
new programs again shared a single set of results, so only one new program was looked at.

## Using the held-out test for other strategies

The check is not specific to evolved programs. It works for any strategy that fixes a ticket
before each draw using earlier draws only.

1. **Fix the windows before looking.** This run trains on draws up to 20 April 2024 and holds
   out the 300 draws from 23 April 2024 to 14 November 2026; `manifest.json` pins both. Tune
   the strategy on the training draws only.
2. **Score each held-out draw** with the ticket the strategy chose before it:

    ```python
    from lotto.funsearch import scoring

    per_draw = [scoring.matches(ticket, actual) for ticket, actual in zip(tickets, held_out_balls)]
    result = scoring.summarise(per_draw, strong_hits)  # mean matches, exact p for one strategy
    ```

3. **Count every look.** `m` is the number of strategies, or settings of one strategy, whose
   held-out score you have seen. Compare the best with `scoring.best_of_m_quantile(300, m, 0.5)`
   (and `0.95`), and correct its p-value with `scoring.bonferroni(p, m)`.
4. **Skip look-alikes before looking.** If a strategy's predictions on the training draws match
   one already checked, it will very likely predict the same on the held-out draws, so leave it
   out. One that has been looked at is counted, look-alike or not.
5. **Judge one champion on the future.** Freeze it with the number of future draws, and score it
   once when they exist. Every look at the held-out window uses a little of it up; only draws
   held after the freeze are untouched by every experiment.

A claim about one experiment counts that experiment's looks. A claim that anything in the project
beats chance counts every look at this window, across experiments.

## Limits

!!! note "What this cannot show"

    A search that finds nothing rules out the programs it tried, not every program. A language
    model proposes a different and much richer family than the mutation operator, and a longer
    program or a larger bit budget is a different experiment, set when the run is created.

The sandbox (restricted builtins, no imports, a child process with a timeout and a memory cap)
is a precaution for running model-written code, not a security boundary. Run the quest on a
machine you are happy to run such code on.

## Go deeper

- Tests: `tests/test_funsearch.py`.
- Romera-Paredes et al., *Mathematical discoveries from program search with large language
  models*, Nature 625 (2024).
