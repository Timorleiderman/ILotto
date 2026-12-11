"""What a candidate program may contain, and how it runs.

A candidate is Python source that defines one function::

    def generate(n, date, past):
        ...
        return ticket

``n`` is the draw's position in the modern archive (0 is the first draw of
2012), ``date`` is ``(year, month, day, weekday)`` with Monday = 0, and
``past`` is a tuple of the draws before this one, oldest first, each
``(balls, strong)``. The function returns either an integer, which is mapped
onto the 16,273,488 possible tickets, or a ``(balls, strong)`` pair.

Two layers keep a program honest and contained:

* **A static check** (``check_program``) rejects imports, names and attributes
  that reach outside the program, and caps how much information the program
  can carry. The cap is the guard against memorisation: a program that stores
  the training draws in constants would "predict" them perfectly. Every
  constant is charged its size in bits (an integer ``c`` costs
  ``log2(|c| + 1)``, a float 64, a character of a string 8), and the total may
  not exceed ``Limits.max_constant_bits``. 512 bits is enough for a few 64-bit
  generator constants and far too little to store the history: one draw alone
  carries about 24 bits.
* **A child process** (``run_candidate``) executes it with a restricted set of
  builtins, a memory cap where the platform supports one, and a wall-clock
  timeout, after which the child is killed.
* **A pool of child processes** (``CandidatePool``) does the same for the
  search, where starting a fresh interpreter per program would cost more than
  the program itself. Each child is handed the training draws once, runs each
  program in a fresh namespace (programs cannot assign attributes, so one cannot
  change a helper for the next), and is replaced after a fixed number of
  programs, or at once after a timeout or a crash.

This is defence in depth for code written by a language model, not a security
boundary against a determined attacker. Run the quest on a machine you are
happy to run model-written code on.
"""

from __future__ import annotations

import ast
import hashlib
import math
import multiprocessing
import queue
import random
import signal
from dataclasses import asdict, dataclass

from lotto.seedsearch.generator import OUTCOMES, index_ticket

#: Builtins a program may call. Anything else raises NameError inside the child.
SAFE_BUILTINS = {
    name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset",
        "int", "isinstance", "len", "list", "map", "max", "min", "pow", "range", "reversed", "round",
        "set", "sorted", "str", "sum", "tuple", "zip", "chr", "ord", "bin", "hex",
        "ArithmeticError", "Exception", "IndexError", "KeyError", "ValueError", "ZeroDivisionError",
    )
}

#: Names the static check refuses outright (most are also absent from SAFE_BUILTINS).
FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "open", "input", "print", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "hasattr", "type", "object", "super", "breakpoint", "memoryview", "help",
    "dir", "id", "hash", "exit", "quit", "classmethod", "staticmethod", "property",
})

#: Attributes that reach frames, code objects or globals. Underscored names are refused too.
FORBIDDEN_ATTRIBUTES = frozenset({
    "gi_frame", "gi_code", "gi_yieldfrom", "gi_suspended", "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "tb_frame",
    "tb_next", "co_code", "format", "format_map", "mro", "func_globals",
})

FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef,
    ast.Await, ast.AsyncFor, ast.AsyncWith, ast.With, ast.Yield, ast.YieldFrom, ast.Delete,
)

#: Floats that cost almost nothing to write down.
CHEAP_FLOATS = frozenset({0.0, 0.5, 1.0, 2.0})

SIGNATURE = ("n", "date", "past")


@dataclass(frozen=True)
class Limits:
    """Caps on a candidate. Changing any of them starts a different experiment."""

    max_chars: int = 1500  #: normalised source, docstrings removed
    max_constant_bits: float = 512.0  #: the memorisation guard, see the module docstring
    max_collection: int = 16  #: elements in one list, tuple, set or dict literal
    timeout_seconds: float = 20.0  #: wall clock for one evaluation in the child

    def to_json(self) -> dict:
        return asdict(self)


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class ProgramStats:
    chars: int
    constant_bits: float


class RejectedProgram(ValueError):
    """The program breaks a rule of the static check; the message says which."""


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def normalise(source: str) -> str:
    """Canonical text of a program: parsed, docstrings removed, re-printed.

    Two programs that differ only in formatting, comments or docstrings
    normalise to the same text, so they count as one candidate.
    """
    return ast.unparse(_strip_docstrings(ast.parse(source)))


def program_sha(source: str) -> str:
    """SHA-256 of the normalised program; the candidate's identity everywhere."""
    return hashlib.sha256(normalise(source).encode("utf-8")).hexdigest()


def _constant_bits(value) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, int):
        return math.log2(abs(value) + 1)
    if isinstance(value, float):
        return 1.0 if value in CHEAP_FLOATS else 64.0
    if isinstance(value, str):
        return 8.0 * len(value)
    raise RejectedProgram(f"constants of type {type(value).__name__} are not allowed")


def check_program(source: str, limits: Limits = DEFAULT_LIMITS) -> ProgramStats:
    """Validate a candidate statically; raise RejectedProgram with the reason, or return its size."""
    try:
        tree = _strip_docstrings(ast.parse(source))
    except SyntaxError as exc:
        raise RejectedProgram(f"syntax error: {exc.msg} (line {exc.lineno})") from None
    if not tree.body or not all(isinstance(node, ast.FunctionDef) for node in tree.body):
        raise RejectedProgram("only function definitions are allowed at the top level")
    functions = {node.name: node for node in tree.body}
    if "generate" not in functions:
        raise RejectedProgram("the program must define generate(n, date, past)")
    for function in tree.body:
        args = function.args
        if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults:
            raise RejectedProgram(f"{function.name}: plain positional arguments only, without defaults")
        if function.decorator_list:
            raise RejectedProgram(f"{function.name}: decorators are not allowed")
    if tuple(a.arg for a in functions["generate"].args.args) != SIGNATURE:
        raise RejectedProgram("the signature must be exactly generate(n, date, past)")
    bits = 0.0
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise RejectedProgram(f"{type(node).__name__} statements are not allowed")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in FORBIDDEN_NAMES):
            raise RejectedProgram(f"the name {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES):
            raise RejectedProgram(f"the attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            # A program could otherwise change a helper (math.floor = ...) for the programs after it.
            raise RejectedProgram(f"assigning to the attribute {node.attr!r} is not allowed")
        if isinstance(node, (ast.FunctionDef, ast.arg)):
            name = node.name if isinstance(node, ast.FunctionDef) else node.arg
            if name.startswith("_"):
                raise RejectedProgram(f"the name {name!r} is not allowed")
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) > limits.max_collection:
            raise RejectedProgram(f"a literal with {len(node.elts)} elements exceeds {limits.max_collection}")
        if isinstance(node, ast.Dict) and len(node.keys) > limits.max_collection:
            raise RejectedProgram(f"a literal with {len(node.keys)} entries exceeds {limits.max_collection}")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and "__" in node.value:
                raise RejectedProgram("strings may not contain double underscores")
            bits += _constant_bits(node.value)
    if bits > limits.max_constant_bits:
        raise RejectedProgram(
            f"constants carry {bits:.0f} bits, over the limit of {limits.max_constant_bits:.0f} "
            "(the memorisation guard)")
    chars = len(ast.unparse(tree))
    if chars > limits.max_chars:
        raise RejectedProgram(f"{chars} characters exceeds the limit of {limits.max_chars}")
    return ProgramStats(chars=chars, constant_bits=round(bits, 2))


# --- what a program can call --------------------------------------------------------------


def hash_int(*values) -> int:
    """A 256-bit integer from SHA-256 of the values' repr; the same on every machine."""
    return int.from_bytes(hashlib.sha256(repr(values).encode("utf-8")).digest(), "big")


def ticket_from_int(x: int) -> tuple[tuple[int, ...], int]:
    """Any integer, mapped onto one of the 16,273,488 tickets."""
    ticket = index_ticket(int(x) % OUTCOMES)
    return tuple(ticket["balls"]), ticket["strong"]


def top_six(scores) -> tuple[int, ...]:
    """The six numbers (1..37) with the highest of 37 scores; ties go to the lower number."""
    scores = list(scores)
    if len(scores) != 37:
        raise ValueError("top_six needs exactly 37 scores")
    order = sorted(range(37), key=lambda i: (-scores[i], i))
    return tuple(sorted(i + 1 for i in order[:6]))


HELPERS = {"math": math, "Random": random.Random, "hash_int": hash_int,
           "ticket_from_int": ticket_from_int, "top_six": top_six}


def as_ticket(value) -> tuple[tuple[int, ...], int]:
    """A program's return value as ``(balls, strong)``; ValueError if it is not a ticket."""
    if isinstance(value, int) and not isinstance(value, bool):
        return ticket_from_int(value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        balls, strong = value
        try:
            balls = tuple(sorted(int(b) for b in balls))
        except (TypeError, ValueError):
            raise ValueError("balls must be integers") from None
        if (len(balls) != 6 or len(set(balls)) != 6 or not all(1 <= b <= 37 for b in balls)
                or isinstance(strong, bool) or not isinstance(strong, int) or not 1 <= strong <= 7):
            raise ValueError("expected six distinct balls in 1..37 and a strong number in 1..7")
        return balls, strong
    raise ValueError("generate must return an int or a (balls, strong) pair")


# --- running a program ----------------------------------------------------------------------

#: One draw as the child sees it: ((year, month, day, weekday), balls, strong).
Draw = tuple[tuple[int, int, int, int], tuple[int, ...], int]


def predict(source: str, draws: list[Draw], targets: list[int], repeat_check: int = 32) -> list:
    """Run ``generate`` for each target index, in this process. Used by the child.

    ``past`` for target ``i`` is ``draws[:i]`` only, so no program can see the
    draw it is predicting or any later one. The first ``repeat_check`` targets
    are run twice; a program whose answers differ is rejected as
    non-deterministic, because its score could not be reproduced.
    """
    namespace = {"__builtins__": SAFE_BUILTINS, **HELPERS}
    exec(compile(source, "<candidate>", "exec"), namespace)  # noqa: S102 - checked by check_program
    generate = namespace["generate"]
    history = tuple((balls, strong) for _, balls, strong in draws)
    predictions = []
    for i in targets:
        predictions.append(as_ticket(generate(i, draws[i][0], history[:i])))
    for k, i in enumerate(targets[:repeat_check]):
        if as_ticket(generate(i, draws[i][0], history[:i])) != predictions[k]:
            raise ValueError("generate gave a different answer for the same inputs (non-deterministic)")
    return predictions


def _limit_resources(seconds: float) -> None:
    try:
        import resource

        memory = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        cpu = int(seconds) + 10  # a backstop; the parent's wall-clock timeout normally fires first
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    except (ImportError, ValueError, OSError):  # not every platform supports every limit
        pass


def _child(connection, source: str, draws: list[Draw], targets: list[int], seconds: float) -> None:
    _limit_resources(seconds)
    try:
        connection.send({"status": "ok", "predictions": predict(source, draws, targets)})
    except MemoryError:
        connection.send({"status": "error", "reason": "MemoryError"})
    except BaseException as exc:  # the program's own failure, reported, not raised
        connection.send({"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]})
    finally:
        connection.close()


def run_candidate(source: str, draws: list[Draw], targets: list[int], timeout: float) -> dict:
    """Evaluate a checked program in a fresh child process.

    Returns ``{"status": "ok", "predictions": [...]}``, or ``{"status":
    "error" | "timeout", "reason": ...}``. The ``spawn`` start method is used
    on every platform: it is the macOS default, and forking a process that
    runs worker threads is unsafe.
    """
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(child, source, draws, targets, timeout), daemon=True)
    process.start()
    child.close()
    try:
        # The child needs a moment to start an interpreter before the program's own clock starts.
        if parent.poll(timeout + 5):
            try:
                result = parent.recv()
            except EOFError:
                result = {"status": "error", "reason": "the child process died (resource limit?)"}
        else:
            result = {"status": "timeout", "reason": f"no answer within {timeout:g} s"}
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
        process.join(5)
    return result


# --- a pool of children for the search ------------------------------------------------------


class _SoftTimeout(BaseException):
    """Raised inside a pooled child when one program runs past its time."""


def _on_alarm(signum, frame):
    raise _SoftTimeout


def _pool_child(connection, draws: list[Draw], seconds: float) -> None:
    try:
        import resource

        memory = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except (ImportError, ValueError, OSError):
        pass
    signal.signal(signal.SIGALRM, _on_alarm)
    while True:
        try:
            message = connection.recv()
        except EOFError:
            break
        if message is None:
            break
        source, targets = message
        try:
            signal.setitimer(signal.ITIMER_REAL, seconds)
            result = {"status": "ok", "predictions": predict(source, draws, targets)}
        except _SoftTimeout:
            result = {"status": "timeout", "reason": f"no answer within {seconds:g} s"}
        except MemoryError:
            result = {"status": "error", "reason": "MemoryError"}
        except BaseException as exc:  # the program's own failure, reported, not raised
            result = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]}
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        connection.send(result)
    connection.close()


class CandidatePool:
    """Long-lived children that evaluate checked programs on one fixed set of draws.

    ``run`` has the same contract as ``run_candidate`` and is safe to call from
    several threads at once; each call borrows one idle child. The children only
    ever hold ``draws``, so a pool built on the training draws cannot leak a
    held-out draw to any program.
    """

    def __init__(self, draws: list[Draw], workers: int, timeout: float, recycle_every: int = 200):
        self.draws = list(draws)
        self.timeout = timeout
        self.recycle_every = recycle_every
        self._context = multiprocessing.get_context("spawn")
        self._idle: queue.Queue = queue.Queue()
        self._all: list = []
        for _ in range(max(1, workers)):
            self._idle.put(self._start())

    def _start(self) -> list:
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_pool_child, args=(child, self.draws, self.timeout), daemon=True)
        process.start()
        child.close()
        worker = [process, parent, 0]
        self._all.append(worker)
        return worker

    def _stop(self, worker: list, kill: bool) -> None:
        process, connection, _ = worker
        if not kill:
            try:
                connection.send(None)
            except OSError:
                kill = True
        connection.close()
        if kill and process.is_alive():
            process.kill()
        process.join(5)
        if process.is_alive():
            process.kill()
        if worker in self._all:
            self._all.remove(worker)

    def run(self, source: str, targets: list[int]) -> dict:
        if max(targets) >= len(self.draws):
            raise ValueError("a target lies beyond the draws this pool holds")
        worker = self._idle.get()
        process, connection, _ = worker
        dead = False
        try:
            connection.send((source, targets))
            if connection.poll(self.timeout + 5):
                try:
                    result = connection.recv()
                except EOFError:
                    result, dead = {"status": "error", "reason": "the child process died (resource limit?)"}, True
            else:
                result, dead = {"status": "timeout", "reason": f"no answer within {self.timeout:g} s"}, True
        except OSError:
            result, dead = {"status": "error", "reason": "the child process died (resource limit?)"}, True
        worker[2] += 1
        if dead or result["status"] == "timeout" or worker[2] >= self.recycle_every:
            self._stop(worker, kill=dead)
            worker = self._start()
        self._idle.put(worker)
        return result

    def close(self) -> None:
        for worker in list(self._all):
            self._stop(worker, kill=False)

    def __enter__(self) -> CandidatePool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
