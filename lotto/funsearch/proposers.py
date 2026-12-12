"""Who writes the next program.

FunSearch shows a language model a few good programs and asks for a better
one. Three proposers share one interface, ``propose(parents, rng) -> source``:

* ``MutationProposer`` needs no model and costs nothing. It changes a
  constant, swaps an operator or splices in a term. It is a weak search, but
  it exercises the whole loop, which is what the tests and a first dry run need.
* ``ClaudeProposer`` asks Claude through the Anthropic API. It needs the
  ``anthropic`` package and credentials (``ant auth login``, or
  ``ANTHROPIC_API_KEY``), and every call is billed.
* ``OllamaProposer`` asks a model served by Ollama, for example on a home
  GPU, through Ollama's own HTTP API. Free to run; slower and weaker.

The model sees programs and their training scores only, never a draw.
"""

from __future__ import annotations

import ast
import random
import re

from lotto.funsearch.database import Entry
from lotto.funsearch.sandbox import Limits


class ProposalFailed(RuntimeError):
    """The proposer gave nothing usable this time (refusal, network error, no code)."""


PROMPT = """You are helping with a research experiment on the Israeli Lotto (6 balls from 1-37, \
plus a strong number from 1-7). We search for a short Python program that reproduces past draws \
better than chance. Most likely none exists; a held-out check after the search decides.

Write a new version of the function `generate(n, date, past)` that improves on the versions below.

- `n`: the draw's position in the archive (0 is the first draw of 2012).
- `date`: (year, month, day, weekday), Monday = 0.
- `past`: a tuple of the earlier draws, oldest first, each (balls, strong), balls a sorted tuple.
- Return an int (mapped onto the 16,273,488 possible tickets) or a pair (balls, strong): \
six distinct ints in 1..37 and an int in 1..7.

Score: mean number of matching balls over the training draws. Chance is 0.973.

Rules:
- No imports. Available without import: `math`, `Random` (random.Random), \
`hash_int(*values) -> int` (SHA-256 based), `ticket_from_int(x) -> (balls, strong)`, \
`top_six(scores) -> balls` (the six highest of 37 scores).
- Deterministic: the same inputs must give the same output. Seed any Random from the inputs.
- At most {max_chars} characters. All constants together may carry at most \
{max_bits:.0f} bits (an integer c costs log2(|c|+1) bits, a float 64, a string character 8), \
so the program cannot store the draw history.
- Helper functions are allowed; names must not start with an underscore.

{versions}

Reply with the complete new program in one ```python block, defining `generate(n, date, past)`.
"""


def build_prompt(parents: list[Entry], limits: Limits) -> str:
    versions = []
    for index, entry in enumerate(parents):
        versions.append(f"Version {index} (mean matches on training draws: {entry.score:.4f}):\n"
                        f"```python\n{entry.source.strip()}\n```")
    return PROMPT.format(max_chars=limits.max_chars, max_bits=limits.max_constant_bits,
                         versions="\n\n".join(versions))


def extract_code(text: str) -> str:
    """The last fenced Python block of a reply, or the reply itself if it has none."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    code = (blocks[-1] if blocks else text).strip()
    if "def generate" not in code:
        raise ProposalFailed("the reply defines no generate function")
    return code + "\n"


# --- mutation: no model, no cost ----------------------------------------------------------

OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.BitXor)
TERMS = (
    "n", "date[0]", "date[1]", "date[2]", "date[3]", "len(past)",
    "(past[-1][1] if past else 0)", "(sum(past[-1][0]) if past else 0)",
    "hash_int(n, date)", "(n * n)",
)


def _outside_subscripts(tree: ast.AST, kind) -> list:
    """Nodes of this kind, except inside an index such as ``date[3]`` (changing it only breaks the program)."""
    inside = {id(n) for sub in ast.walk(tree) if isinstance(sub, ast.Subscript) for n in ast.walk(sub.slice)}
    return [n for n in ast.walk(tree) if isinstance(n, kind) and id(n) not in inside]


class MutationProposer:
    name = "mutation"
    usage = None  #: costs nothing, so there is no usage to report

    def config(self) -> dict:
        return {"proposer": self.name}

    def propose(self, parents: list[Entry], rng: random.Random) -> str:
        tree = ast.parse(parents[-1].source)
        for _ in range(rng.randint(1, 3)):
            rng.choice((self._constant, self._operator, self._splice))(tree, rng)
        return ast.unparse(ast.fix_missing_locations(tree)) + "\n"

    @staticmethod
    def _constant(tree: ast.AST, rng: random.Random) -> None:
        nodes = [n for n in _outside_subscripts(tree, ast.Constant)
                 if isinstance(n.value, int) and not isinstance(n.value, bool)]
        if not nodes:
            return MutationProposer._splice(tree, rng)
        node = rng.choice(nodes)
        value = node.value
        width = max(8, value.bit_length())
        node.value = rng.choice((
            value ^ (1 << rng.randrange(width)),
            max(0, value + rng.randint(-9, 9)),
            rng.getrandbits(width),
        ))

    @staticmethod
    def _operator(tree: ast.AST, rng: random.Random) -> None:
        nodes = [n for n in _outside_subscripts(tree, ast.BinOp) if isinstance(n.op, OPERATORS)]
        if not nodes:
            return MutationProposer._splice(tree, rng)
        rng.choice(nodes).op = rng.choice(OPERATORS)()

    @staticmethod
    def _splice(tree: ast.AST, rng: random.Random) -> None:
        term = ast.parse(rng.choice(TERMS), mode="eval").body
        op = rng.choice(OPERATORS)()
        nodes = _outside_subscripts(tree, ast.BinOp)
        if nodes:
            node = rng.choice(nodes)
            node.right = ast.BinOp(left=node.right, op=op, right=term)
            return
        returns = [n for n in ast.walk(tree) if isinstance(n, ast.Return) and n.value is not None]
        if returns:
            node = rng.choice(returns)
            node.value = ast.BinOp(left=node.value, op=op, right=term)


# --- Claude ----------------------------------------------------------------------------------

#: Models that take the server-side refusal fallback (see the Anthropic API docs).
FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")


class ClaudeProposer:
    name = "claude"

    def __init__(self, limits: Limits, model: str = "claude-opus-5-5", effort: str = "medium",
                 max_tokens: int = 16000):
        try:
            import anthropic
        except ImportError:
            raise SystemExit("The claude proposer needs the anthropic package. Run the command as\n"
                             "  uv run --with anthropic lotto run funsearch search --proposer claude ...\n"
                             "after `ant auth login` (or with ANTHROPIC_API_KEY set).") from None
        self.client = anthropic.Anthropic()
        self.limits, self.model, self.effort, self.max_tokens = limits, model, effort, max_tokens
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def config(self) -> dict:
        return {"proposer": self.name, "model": self.model, "effort": self.effort}

    def propose(self, parents: list[Entry], rng: random.Random) -> str:
        import anthropic

        request = {
            "model": self.model, "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
            "messages": [{"role": "user", "content": build_prompt(parents, self.limits)}],
        }
        if self.model in FALLBACK_MODELS:
            request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            response = self.client.beta.messages.create(**request)
        except anthropic.APIConnectionError as exc:
            raise ProposalFailed(f"connection error: {exc}") from None
        except anthropic.RateLimitError:
            raise ProposalFailed("rate limited") from None
        except anthropic.APIStatusError as exc:
            if exc.status_code in (401, 403, 404):
                raise SystemExit(f"Anthropic API error {exc.status_code}: {exc.message}") from None
            raise ProposalFailed(f"API error {exc.status_code}") from None
        self.usage["calls"] += 1
        self.usage["input_tokens"] += response.usage.input_tokens
        self.usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":
            raise ProposalFailed("the model declined")
        text = "".join(block.text for block in response.content if block.type == "text")
        return extract_code(text)


# --- Ollama ----------------------------------------------------------------------------------


class OllamaProposer:
    name = "ollama"

    def __init__(self, limits: Limits, model: str, base_url: str = "http://localhost:11434",
                 timeout: float = 600.0):
        self.limits, self.model, self.base_url, self.timeout = limits, model, base_url.rstrip("/"), timeout
        self.usage = {"calls": 0}

    def config(self) -> dict:
        return {"proposer": self.name, "model": self.model, "base_url": self.base_url}

    def propose(self, parents: list[Entry], rng: random.Random) -> str:
        import requests

        try:
            response = requests.post(f"{self.base_url}/api/generate", timeout=self.timeout, json={
                "model": self.model, "prompt": build_prompt(parents, self.limits), "stream": False,
                "options": {"temperature": 1.0, "seed": rng.getrandbits(31)},
            })
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ProposalFailed(f"Ollama request failed: {exc}") from None
        self.usage["calls"] += 1
        return extract_code(response.json().get("response", ""))
