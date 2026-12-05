"""Checkpointed exploration (Prime-Agent-Explore) inside the verifiers env.

One explore run is up to `attempts` attempts at one game (one seed). Each
attempt is one agent rollout with its own game box. Attempt 0 plays from turn 1;
while any attempt plays, the game saves checkpoints (every `checkpoint_every`
calls, on the first entry to a Dlvl, on an XL gain; never while a prompt is
open), which the tool server copies to the run's archive on the host. After each
attempt a chooser reads the leaderboard of every checkpoint so far and picks the
one the next attempt starts from, with a short directive for its player, or
ends the run. A restored game gets everything back except its RNG, so the
random stream restarts from the seed. Each attempt keeps its own `balrog_min`
reward; the run's best is reported as the `explore_run_score` metric.

With `parallel` above 1, attempts run in rounds of that many at once: the
chooser picks one checkpoint and directive per player of the next round (a
checkpoint may be picked more than once), and reads every outcome of the
round before. A run of `attempts` attempts then takes about attempts/parallel
rounds of wall time instead of attempts. The Hub's machine runs one at a time
(`max_parallel: 1`); `parallel = 1` is that.

The algorithm is NetHack-Hub's explore machine (`skills/explore`); this module
follows its leaderboard, directive rules, A2 rule and blind arm. Where it
differs: a resumed player starts with fresh memory (no conversation copy), the
chooser reads the previous attempt's outcome as the environment measured it
(the reference reads the player's own one-line summary), and when no
checkpoint exists yet the next attempt starts again from turn 1.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DIRECTIVE_BLOCK = "[Strategy: {directive}]"
BLIND_DIRECTIVE = "Continue playing."
RESUME_NOTE = (
    "The game was restored to an earlier save. Request the current observation first and play from what you see."
)
#: Chooser replies that fail the rules get the problems back this many times before the A2 rule decides.
CHOOSER_RETRIES = 2
OUTCOMES = ("died", "censored", "budget", "alive")

#: The score keys the leaderboard shows, in order, with their column titles (NetHack-Hub's `ledger.py`).
LEADERBOARD_COLUMNS = (
    ("dlvl", "Dlvl"),
    ("xl", "XL"),
    ("hp", "HP"),
    ("max_hp", "maxHP"),
    ("hunger_state", "hunger"),
    ("score", "score"),
    ("gameturn", "turn"),
)

CHOOSER_PROMPT = """\
This is a checkpointed exploration run of one NetHack game. Each attempt is one player with its own copy \
of the game. While a player plays, the environment saves checkpoints. {ended}

Below is the checkpoint leaderboard. Each row is one checkpoint. The numbers come from the environment. \
The `tried` and `ended` columns say how many attempts started there and how they ended. The label is how \
the checkpoint was taken.

{pick} Write each directive as strategy only, at most two sentences, at most 300 characters, no key names. \
A player sees only its directive and its restored game, never this leaderboard or another attempt. Do not \
write numbers into a directive as facts.

End your answer with a fenced json block, either {answer} or, if the run must end, {{"stop": "<reason>"}}.

{outcome}

{leaderboard}
"""
CHOOSE_ONE = (
    "An attempt just ended.",
    "Pick the one checkpoint the next player must start from, and write a directive for that player.",
    '{"select": "<checkpoint id>", "directive": "<directive>"}',
)
CHOOSE_MANY = (
    "A round of attempts just ended.",
    "The next {n} players play at the same time. Pick the checkpoint each one must start from (a checkpoint "
    "may be picked more than once), and write a directive for each.",
    '{{"selections": [{{"select": "<checkpoint id>", "directive": "<directive>"}}, ...]}} with exactly {n} entries',
)


def chooser_prompt(n: int, outcomes: str, leaderboard: str) -> str:
    ended, pick, answer = CHOOSE_ONE if n == 1 else (part.format(n=n) for part in CHOOSE_MANY)
    return CHOOSER_PROMPT.format(ended=ended, pick=pick, answer=answer, outcome=outcomes, leaderboard=leaderboard)


_KEY_TOKEN = re.compile(
    r"\b(press|key|keys|keystroke|type the letter|action:)\b|ctrl-[a-z]|<esc>|'[^']'",
    re.IGNORECASE,
)
#: The chooser is the player's own model, which is never told a limit: a directive carries no
#: number and no word for the run's bounds, whatever the chooser has inferred.
_LIMIT_TOKEN = re.compile(
    r"\d|\b(budget|calls?|attempts?|checkpoints?|saves?|limits?|remaining|left|rounds?|parallel|timeouts?)\b",
    re.IGNORECASE,
)
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def validate_directive(directive: str, max_sentences: int = 2, max_chars: int = 300) -> list[str]:
    """Directives are strategy, never keystrokes: the problems with one, empty when it is acceptable."""
    problems = []
    text = directive.strip()
    if not text:
        problems.append("the directive is empty")
    if len(text) > max_chars:
        problems.append(f"directive has {len(text)} characters; the limit is {max_chars}")
    sentences = [part for part in re.split(r"[.!?]+(?:\s|$)", text) if part.strip()]
    if len(sentences) > max_sentences:
        problems.append(f"directive has {len(sentences)} sentences; the limit is {max_sentences}")
    if match := _KEY_TOKEN.search(text):
        problems.append(f"directive names a key or action ({match.group(0)!r}); give strategy, not keystrokes")
    if match := _LIMIT_TOKEN.search(text):
        problems.append(f"directive has {match.group(0)!r}; write strategy for the game only, with no numbers")
    return problems


@dataclass
class Checkpoint:
    id: str
    attempt: int
    call: int
    parent: str | None
    tar: str
    score: dict[str, int]
    lineage: dict[str, int]
    """The best `max_dlvl` and `max_xl` reached up to this checkpoint, the attempts before included."""
    label: str


@dataclass
class Outcome:
    attempt: int
    result: str
    checkpoint_from: str | None
    reason: str
    max_dlvl: int
    max_xl: int
    calls: int
    balrog_min: float


@dataclass
class Ledger:
    """One explore run's checkpoints, outcomes and selections, kept on disk as `ledger.jsonl`."""

    path: Path
    checkpoints: list[Checkpoint] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)

    def append(self, kind: str, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as handle:
            handle.write(json.dumps({"kind": kind, "at": time.time(), **record}, sort_keys=True) + "\n")

    def add_checkpoint(self, checkpoint: Checkpoint) -> None:
        self.checkpoints.append(checkpoint)
        self.append("checkpoint", asdict(checkpoint))

    def add_outcome(self, outcome: Outcome) -> None:
        if outcome.result not in OUTCOMES:
            raise ValueError(f"result must be one of {OUTCOMES}, got {outcome.result!r}")
        self.outcomes.append(outcome)
        self.append("outcome", asdict(outcome))

    def checkpoint(self, checkpoint_id: str) -> Checkpoint | None:
        return next((c for c in self.checkpoints if c.id == checkpoint_id), None)

    def leaderboard(self, limit: int = 30) -> str:
        if not self.checkpoints:
            return "No checkpoints yet."
        columns = [(key, title) for key, title in LEADERBOARD_COLUMNS if any(key in c.score for c in self.checkpoints)]
        # No attempt or call column, and no counts: from those a model could work out the run's bounds.
        header = ["id", "parent", *(title for _, title in columns), "tried", "ended", "label"]
        lines = [" | ".join(header)]
        for c in self.checkpoints[-limit:]:
            ended = sorted(shown_result(o) for o in self.outcomes if o.checkpoint_from == c.id)
            cells = [c.id, c.parent or "-"]
            cells += ["-" if c.score.get(key) is None else str(c.score[key]) for key, _ in columns]
            cells += [str(len(ended)), ",".join(ended) or "-", c.label[:40]]
            lines.append(" | ".join(cells))
        return "\n".join(lines)

    def latest_of(self, attempt: int) -> Checkpoint | None:
        """The A2 rule: the last checkpoint `attempt` wrote, else the last overall."""
        own = [c for c in self.checkpoints if c.attempt == attempt]
        return (own or self.checkpoints or [None])[-1]


def shown_result(outcome: Outcome) -> str:
    """How an outcome reads to the chooser: a stop for a budget or a timeout is just `stopped`."""
    if outcome.reason == "ascended":
        return "ascended"
    return "died" if outcome.result == "died" else "stopped"


def outcome_line(outcome: Outcome) -> str:
    start = f"from checkpoint {outcome.checkpoint_from}" if outcome.checkpoint_from else "from the start"
    return f"A player {start} {shown_result(outcome)}. Its best: Dlvl {outcome.max_dlvl}, XL {outcome.max_xl}."


@dataclass
class Choice:
    checkpoint: Checkpoint | None
    """None: the next attempt starts from turn 1 (no checkpoint exists yet)."""
    directive: str
    stop: str | None = None
    how: str = "model"
    """`model`, `rule`, `blind`, `fallback` (the model's replies failed the rules), or `start`."""
    problems: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    """The chooser's replies (or provider errors) that led to this choice."""
    usage: list = field(default_factory=list)
    """Their token usage, which joins the attempt's trace."""


def parse_choices(text: str, ledger: Ledger, n: int) -> tuple[list[Choice] | None, list[str]]:
    """The chooser's `n` choices from its reply (one stop when it ends the run), or the problems with it."""
    blocks = _JSON_BLOCK.findall(text)
    # Models often send the object without the fence; the answer's last {...} is then the decision.
    candidate = blocks[-1] if blocks else text[text.find("{") : text.rfind("}") + 1]
    if not candidate:
        return None, ["no json block; end with the decision as a fenced json block"]
    try:
        decision = json.loads(candidate)
    except json.JSONDecodeError as error:
        return None, [f"the json block does not parse: {error}"]
    if not isinstance(decision, dict):
        return None, ["the json block is not an object"]
    if "stop" in decision:
        return [Choice(checkpoint=None, directive="", stop=str(decision["stop"] or "stopped"))], []
    selections = decision.get("selections") if n > 1 else [decision]
    if not isinstance(selections, list) or len(selections) != n:
        return None, [f'give exactly {n} selections under "selections"']
    choices, problems = [], []
    for index, selection in enumerate(selections):
        where = f"selection {index + 1}: " if n > 1 else ""
        if not isinstance(selection, dict):
            problems.append(f"{where}not an object")
            continue
        checkpoint = ledger.checkpoint(str(selection.get("select")))
        if checkpoint is None:
            known = ", ".join(c.id for c in ledger.checkpoints)
            problems.append(f"{where}unknown checkpoint {selection.get('select')!r}; the leaderboard has: {known}")
            continue
        directive = str(selection.get("directive") or "").strip()
        problems += [where + problem for problem in validate_directive(directive)]
        choices.append(Choice(checkpoint=checkpoint, directive=directive))
    return (None, problems) if problems else (choices, [])


__all__ = [
    "BLIND_DIRECTIVE",
    "chooser_prompt",
    "CHOOSER_RETRIES",
    "DIRECTIVE_BLOCK",
    "RESUME_NOTE",
    "Checkpoint",
    "Choice",
    "Ledger",
    "Outcome",
    "outcome_line",
    "shown_result",
    "parse_choices",
    "validate_directive",
]
