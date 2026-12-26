"""Verifiers v1 taskset for deterministic SEC Form 8-K extraction."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import verifiers.v1 as vf

from .scorer import SYSTEM_PROMPT, score_completion

__all__ = ["Edgar8KTask", "Edgar8KTaskData", "Edgar8KTaskset"]

DATASET_PATH = Path(__file__).with_name("tasks.jsonl")


def _load_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with DATASET_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


class Edgar8KTaskData(vf.TaskData):
    answer_json: str
    """Serialized ground-truth JSON object derived from the SEC filing metadata."""


class Edgar8KTask(vf.Task[Edgar8KTaskData]):
    @property
    def key(self) -> str:
        return self.data.name or self.data.id or "edgar-8k"

    def _scores(self, trace: vf.Trace) -> dict[str, float]:
        if "edgar_scores" not in trace.info:
            answer = json.loads(self.data.answer_json)
            reply = trace.root_reply or ""
            trace.info["edgar_scores"] = score_completion(reply, answer)
        return trace.info["edgar_scores"]

    @vf.metric
    async def json_valid(self, trace: vf.Trace) -> float:
        return self._scores(trace)["json_valid"]

    @vf.metric
    async def item_exact(self, trace: vf.Trace) -> float:
        return self._scores(trace)["item_exact"]

    @vf.metric
    async def category_exact(self, trace: vf.Trace) -> float:
        return self._scores(trace)["category_exact"]

    @vf.metric
    async def exhibit_exact(self, trace: vf.Trace) -> float:
        return self._scores(trace)["exhibit_exact"]

    @vf.metric
    async def entity_f1(self, trace: vf.Trace) -> float:
        return self._scores(trace)["entity_f1"]

    @vf.reward
    async def composite_score(self, trace: vf.Trace) -> float:
        return self._scores(trace)["reward"]

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free check: gold JSON scores 1.0, malformed text scores 0.0, wrong item scores < 0.5."""
        answer = json.loads(self.data.answer_json)
        gold_score = score_completion(json.dumps(answer), answer)["reward"]
        malformed_score = score_completion("not valid json at all", answer)["reward"]
        wrong_payload = {
            "primary_item": "9.99",
            "event_category": "nonexistent_category",
            "has_exhibit_10_1": not bool(answer["has_exhibit_10_1"]),
            "dollar_amounts": [],
            "key_signals": ["unmatched_signal_token"],
        }
        wrong_score = score_completion(json.dumps(wrong_payload), answer)["reward"]
        return gold_score == 1.0 and malformed_score == 0.0 and wrong_score < 0.5


class Edgar8KTaskset(vf.Taskset[Edgar8KTask, vf.TasksetConfig]):
    def load(self) -> Iterator[Edgar8KTask]:
        for idx, rec in enumerate(_load_records()):
            task_id = str(rec.get("id") or f"edgar-8k-{idx:04d}")
            data = Edgar8KTaskData(
                idx=idx,
                id=task_id,
                name=task_id,
                system_prompt=SYSTEM_PROMPT,
                prompt=str(rec["prompt_text"]),
                answer_json=json.dumps(rec["answer"], sort_keys=True),
            )
            yield Edgar8KTask(data, self.config.task)
