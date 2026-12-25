# Finishing a draw ahead

!!! abstract "The concept, in a minute"

    **The question.** Which form most often pays more than it costs?

    **The answer.** One that repeats the same six main numbers with different strong numbers.
    Six rows built this way finish an ordinary draw ahead 12.47% of the time, against 6.52%
    for six random rows. Fourteen rows finish a bonus draw ahead 18.30% of the time, against
    12.31%.

    **Why it matters.** "Win something" and "win more than you paid" are different goals, and
    the best form for one is poor at the other.

Code: `lotto/tickets/finish_ahead.py` (the exact count and the two forms),
`lotto/experiments/finish_ahead.py` (the command).

## The idea

A [coverage design](../approaches/ticket-generators.md) spreads its rows out, so it wins
something as often as possible. Most of those wins are a single 10 NIS prize, and 10 NIS back on
an 18 NIS form is a loss.

A *stacked* form does the opposite. It plays one set of main numbers on two or more rows and
changes only the strong number. When that set matches three numbers, every copy is paid:

| Six rows, 18 NIS | What three matching numbers pay | Result |
|---|---|---|
| Six different sets | 1 × 10 NIS, sometimes more | usually a loss |
| Three sets, two copies each | at least 2 × 10 = 20 NIS | always ahead |

Every row is still a different complete combination, so the chance of the first prize is exactly
the same.

## Run it

```bash
uv run lotto run finish-ahead                    # exact odds, 1,000 random forms, the replay
uv run lotto run finish-ahead --scan             # also score every repeat pattern, 2 to 14 rows
uv run lotto run finish-ahead --fetch 3400 3984  # read the prize tables again from pais.co.il
```

About 20 seconds with `--scan`. Results go to `results/finish-ahead/`.

## Exact odds

Each form is counted over all 16,273,488 complete draws. "Ahead" means the prizes, before tax,
add up to strictly more than the price of the form. The random row is the average of 1,000 random
forms of the same size.

| Draw | Form | Cost | Any prize | Finish ahead |
|---|---|---:|---:|---:|
| Ordinary | **Finish-ahead**, 2+2+2 | 18 NIS | 12.47% | **12.47%** |
| | Coverage design | 18 NIS | 24.79% | 5.35% |
| | Random | 18 NIS | 22.55% | 6.52% |
| Bonus | **Finish-ahead**, 3+3+3+3+1+1 | 42 NIS | 24.79% | **18.30%** |
| | Coverage design (the planner form) | 42 NIS | 51.01% | 12.10% |
| | Random | 42 NIS | 44.94% | 12.31% |

The best of the 1,000 random forms reached 7.33% and 12.70%. "2+2+2" means three sets of main
numbers, each played on two rows.

The three-number prize is fixed at 10 NIS, or 15 in a bonus draw. The larger prizes vary, so the
count uses their averages. The six-row result does not depend on those averages, because two
fixed prizes already beat the price.

## The best pattern for each size

`--scan` tries every way to split a form into repeated sets:

| Rows | Ordinary draw | Finish ahead | Bonus draw | Finish ahead |
|---:|---|---:|---|---:|
| 2 | 1+1 | 8.33% | 1+1 | 8.33% |
| 4 | 2+2 | 8.33% | 1+1+1+1 | 16.60% |
| 6 | 2+2+2 | **12.47%** | 2+2+2 | 12.47% |
| 8 | 3+3+1+1 | 10.04% | 2+2+2+2 | 16.60% |
| 10 | 4+4+1+1 | 10.04% | 3+3+3+1 | 13.33% |
| 12 | 4+4+4 | **12.47%** | 3+3+3+3 | 16.60% |
| 14 | 5+5+2+2 | 11.14% | 3+3+3+3+1+1 | **18.30%** |

Bigger is not always better: on an ordinary draw, 18 NIS does as well as 36 NIS. In a bonus draw,
four different rows for 12 NIS come close to the best 42 NIS form. The scan compares patterns
built on one coverage design per size, so it does not prove that no better form exists.

## Replay on official prize tables

The exact odds use average prizes. To check them against real ones, the experiment replays the
forms on every official prize table from draw 3400 (2021-10-19) to 3984 (2026-11-14). The
numbers on a form are arbitrary, so each design is replayed under 1,000 random renumberings.

| Draws finished ahead | Finish-ahead | Coverage | Random |
|---|---:|---:|---:|
| 545 ordinary draws, average | **67.8** | 29.2 | 35.3 |
| 95% of forms | 53–82 | 20–40 | 24–47 |
| 40 bonus draws, average | **7.2** | 4.8 | 5.0 |
| 95% of forms | 3–12 | 1–9 | 1–9 |
| The exact forms in the code: ordinary, bonus | 69, **0** | 22, 7 | |

The averages match the exact odds, so real prize variation does not remove the effect. An average
over renumberings must reproduce the fair odds, whatever was drawn, so this checks the *prizes*;
it is not separate evidence about the draw.

**The fixed bonus form finished ahead in none of the 40 bonus draws.** With an 18.30%
chance each time, a run that bad happens about once in 3,200. An independent count gave the same zero, and over all 1,664 modern
draws at typical bonus prizes the same form would have finished ahead 300 times against 304.5
expected. The form was kept: swapping its numbers after seeing the results would be fitting the
past.

## Limits

!!! note "What stacking does not change"

    - **Expected return.** Forms with the same number of rows have the same expected return,
      below their price. Stacking trades frequent small wins for rarer, larger ones.
    - **Large prizes.** Fewer different sets are covered, so four or more matches happen less
      often, but pay several rows when they do.
    - **First prize.** Unchanged: one chance in 16,273,488 per row.

    The [2019 rules](https://www.pais.co.il/download/files/Lotto-8306.pdf) pay each winning table
    on a form separately (section 21). No ban on repeating the same six numbers was found in
    them, but it has not been tried at a sales point.

## Go deeper

- Data: `experiments/prize_tables_2026_12_25.csv`, prizes per regular row for 585 draws.
- Tests: `tests/test_finish_ahead.py` check the counter against an independent enumeration.
- Related: [coverage](../approaches/ticket-generators.md), [which draw to play](draw-planner.md).
