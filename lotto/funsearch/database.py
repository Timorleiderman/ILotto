"""The island population FunSearch samples from.

Programs live on separate islands that evolve independently, so one early
lucky program cannot take over the whole population. To write a new program,
an island is picked at random and a few of its programs are shown to the
proposer, better ones more often. Every so often the weaker half of the
islands is wiped and reseeded from the best program of a stronger island.

Only training scores reach this module. The held-out draws are scored after
the search, never during it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Entry:
    sha: str
    source: str
    score: float  #: mean matches on the training draws
    bits: float  #: constant bits; the tie-break prefers the shorter program


@dataclass
class Island:
    entries: list[Entry] = field(default_factory=list)

    def best(self) -> Entry | None:
        return max(self.entries, key=lambda e: (e.score, -e.bits), default=None)


class Database:
    def __init__(self, n_islands: int, max_per_island: int = 50):
        if n_islands < 1:
            raise ValueError("at least one island")
        self.islands = [Island() for _ in range(n_islands)]
        self.max_per_island = max_per_island

    def add(self, entry: Entry, island: int) -> None:
        members = self.islands[island].entries
        if any(e.sha == entry.sha for e in members):
            return
        members.append(entry)
        if len(members) > self.max_per_island:
            members.sort(key=lambda e: (e.score, -e.bits), reverse=True)
            del members[self.max_per_island:]

    def seed(self, entry: Entry) -> None:
        for index in range(len(self.islands)):
            self.add(entry, index)

    def sample(self, rng: random.Random, k: int = 2) -> tuple[int, list[Entry]]:
        """An island and up to ``k`` of its programs, worst first (the order the prompt shows them)."""
        island = rng.randrange(len(self.islands))
        ranked = sorted(self.islands[island].entries, key=lambda e: (e.score, -e.bits), reverse=True)
        if not ranked:
            raise ValueError("empty island; seed the database first")
        weights = [1.0 / (rank + 1) for rank in range(len(ranked))]
        chosen: list[Entry] = []
        pool = list(zip(ranked, weights))
        while pool and len(chosen) < k:
            pick = rng.choices(range(len(pool)), weights=[w for _, w in pool])[0]
            chosen.append(pool.pop(pick)[0])
        chosen.sort(key=lambda e: (e.score, -e.bits))
        return island, chosen

    def reset_weak_islands(self, rng: random.Random) -> list[int]:
        """Replace the weaker half of the islands with the best program of a random stronger one."""
        order = sorted(range(len(self.islands)),
                       key=lambda i: (self.islands[i].best().score if self.islands[i].entries else -1.0))
        weak, strong = order[: len(order) // 2], order[len(order) // 2:]
        for index in weak:
            donor = self.islands[rng.choice(strong)].best()
            self.islands[index] = Island([donor] if donor else [])
        return weak

    def best(self) -> Entry | None:
        return max((i.best() for i in self.islands if i.entries), key=lambda e: (e.score, -e.bits), default=None)

    def to_json(self) -> dict:
        return {"max_per_island": self.max_per_island,
                "islands": [[e.sha for e in island.entries] for island in self.islands]}

    @classmethod
    def from_json(cls, state: dict, entries: dict[str, Entry]) -> "Database":
        database = cls(len(state["islands"]), state["max_per_island"])
        for index, shas in enumerate(state["islands"]):
            database.islands[index].entries = [entries[sha] for sha in shas if sha in entries]
        return database
