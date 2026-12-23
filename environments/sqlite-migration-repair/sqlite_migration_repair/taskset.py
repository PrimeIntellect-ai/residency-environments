"""SQLite migration repair taskset (Verifiers v1).

Each task gives a SQLite schema, the required final state of one destination table and a migration script that
gets it wrong. The model replies with a replacement script. The grader applies the reply to four starting databases
the model never sees, then applies the same script again to each one. The reward is 1 only when the destination
table is correct after both runs on all four.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf

from .grader import extract_sql, grade

__all__ = ["MigrationRepairData", "MigrationRepairTask", "MigrationRepairTaskset"]

TASKS = json.loads((Path(__file__).with_name("tasks.json")).read_text())
"""Per task: destination table, schema, contract, the broken script shown to the model, and graded controls
(`reference`, an `alt_reference` for one task, and a `retry_defect` that is correct only on the first run)."""

PROMPT = """Repair the SQLite data migration below. All tables already exist.

{schema}

Required final state: {contract}
The identical script may run twice on the same database. Both runs must succeed with the required state. \
Do not change the schema or write outside {target}; use only SQLite data manipulation SQL (optional explicit \
transactions are fine). No helper tables. Foreign keys are enabled. Return just the complete replacement SQL.

Current incorrect script:
{broken}"""


class MigrationRepairData(vf.TaskData):
    target: str
    """The destination table, the only one the script may write."""


class MigrationRepairTask(vf.Task[MigrationRepairData]):
    @property
    def key(self) -> str:
        return self.data.name

    def results(self, trace: vf.Trace) -> list[dict]:
        """One result per starting database, cached on the trace so the reward and metrics grade once."""
        if "fixtures" not in trace.info:
            sql = extract_sql(trace.last_reply or "")
            trace.info["fixtures"] = grade(self.data.name, TASKS[self.data.name], sql)
        return trace.info["fixtures"]

    @vf.metric
    async def first_run_pass_rate(self, trace: vf.Trace) -> float:
        """Share of starting databases left correct by the first run."""
        results = self.results(trace)
        return sum(result["first_run"] for result in results) / len(results)

    @vf.metric
    async def both_runs_pass_rate(self, trace: vf.Trace) -> float:
        """Share of starting databases still correct after the same script runs a second time."""
        results = self.results(trace)
        return sum(result["both_runs"] for result in results) / len(results)

    @vf.reward
    async def correct_after_both_runs(self, trace: vf.Trace) -> float:
        """1 when the destination is correct after both runs on every starting database, else 0."""
        return float(all(result["both_runs"] for result in self.results(trace)))

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free: the reference (and any alternative correct script) passes every database twice; the empty
        and supplied broken scripts do not; and the retry-unsafe script passes some first run but no second run."""
        spec = TASKS[self.data.name]

        def results(sql: str) -> list[dict]:
            return grade(self.data.name, spec, sql)

        correct = [spec["reference"], *([spec["alt_reference"]] if "alt_reference" in spec else [])]
        accepts_correct = all(result["both_runs"] for sql in correct for result in results(sql))
        rejects_empty = not any(result["first_run"] for result in results(""))
        rejects_broken = not all(result["both_runs"] for result in results(spec["broken"]))
        retry_unsafe = results(spec["retry_defect"])
        catches_retry = any(result["first_run"] for result in retry_unsafe) and not any(
            result["both_runs"] for result in retry_unsafe
        )
        return accepts_correct and rejects_empty and rejects_broken and catches_retry


class MigrationRepairTaskset(vf.Taskset[MigrationRepairTask, vf.TasksetConfig]):
    def load(self) -> Iterator[MigrationRepairTask]:
        for name, spec in TASKS.items():
            data = MigrationRepairData(
                id=name,
                name=name,
                prompt=PROMPT.format(**spec),
                target=spec["target"],
            )
            yield MigrationRepairTask(data, self.config.task)
