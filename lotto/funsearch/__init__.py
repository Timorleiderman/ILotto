"""A side quest: FunSearch over generator programs.

FunSearch (Romera-Paredes et al., Nature 2024) evolves short programs: a
language model rewrites the best programs found so far, an evaluator scores
each new one, and an island database keeps the population diverse. Here the
programs are lottery *generators*: given a draw's number, its date and the
draws before it, a program returns a ticket. The search asks whether any short
program reproduces the draw history better than chance.

Read in this order:

    sandbox.py     what a program may contain, and how it runs (a child process)
    scoring.py     the exact chance baselines, for one program and for the best of many
    database.py    the island population that FunSearch samples from
    proposers.py   who writes new programs: a mutation operator, Claude, or a local model
    quest.py       the search loop, the held-out check, the freeze and the future-draw test

The import of this package is deliberately light (standard library only): the
sandbox's child processes import it on every candidate.
"""
