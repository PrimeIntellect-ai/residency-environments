"""The grader: after the reviewer saves a review, a second agent grades it against the task's criteria.

The grader gets a sandbox of its own with the review, the original figure, caption, paper and supplements, the
reviewer's working files, and each criterion with the comparison images prepared for it. It must open every
comparison image and quote the review text behind every score above 0. Its own run is never trained on.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import verifiers.v1 as vf
from pydantic import BaseModel, field_validator, model_validator

from .submission import Concern, parse_review, render
from .taskset import REWARD, FigureSleuthData

TESTS = "/tests"
REVIEW_FILE = f"{TESTS}/review.md"
CRITERIA_FILE = f"{TESTS}/criteria.json"
SOURCE = f"{TESTS}/source"
WORK_PARENT = "/app"
VERDICT_FILE = "/tmp/verdict.json"
# Only there to catch a hung run.
GRADER_LIMIT_MINUTES = 40

PROMPT = (Path(__file__).resolve().parent / "grader.md").read_text()
SCORES = (0.0, 0.5, 1.0)


class Grade(BaseModel):
    criterion_id: str
    reason: str
    quotes: list[str] = []
    score: float | None = None
    defect: str | None = None

    @field_validator("score")
    @classmethod
    def known_score(cls, score: float | None) -> float | None:
        if score is not None and score not in SCORES:
            raise ValueError(f"score {score} is not one of {SCORES}")
        return score

    @model_validator(mode="after")
    def score_or_defect(self) -> Grade:
        if (self.score is None) == (self.defect is None):
            raise ValueError(f"{self.criterion_id}: needs exactly one of a score or a defect")
        if not self.reason.strip():
            raise ValueError(f"{self.criterion_id}: no reason")
        return self


class Grades(BaseModel):
    criteria: list[Grade]


def squash(value: str) -> str:
    return " ".join(value.split())


def check_grades(grades: Grades, criterion_ids: list[str], concerns: list[Concern]) -> None:
    """A grading that names other criteria, or credits text the review does not contain, is a grader failure."""
    graded = [grade.criterion_id for grade in grades.criteria]
    if sorted(graded) != sorted(criterion_ids):
        raise ValueError(f"grader answered criteria {sorted(graded)}, expected {sorted(criterion_ids)}")
    explanations = [squash(concern.explanation) for concern in concerns]
    for grade in grades.criteria:
        if grade.score and not grade.quotes:
            raise ValueError(f"{grade.criterion_id}: credit without a supporting quotation")
        for quote in grade.quotes:
            if not squash(quote) or not any(squash(quote) in explanation for explanation in explanations):
                raise ValueError(f"{grade.criterion_id}: quotation is not in any explanation: {quote!r}")


def unopened(trace: vf.Trace, paths: list[str]) -> list[str]:
    """The comparison images that no tool call of the grader names."""
    called = " ".join(
        str(call.arguments) for node in trace.nodes for call in getattr(node.message, "tool_calls", None) or []
    )
    return [path for path in paths if path not in called and Path(path).name not in called]


class GradeData(vf.TaskData):
    review: str
    """The review as the reviewer saved it."""
    criterion_ids: list[str]
    evidence: list[str]
    """Sandbox paths of every comparison image the grader must open."""


class GradeTask(vf.Task[GradeData]):
    NEEDS_CONTAINER = True

    def __init__(self, data: GradeData, files: dict[str, bytes], work: bytes | None) -> None:
        super().__init__(data)
        self.files = files
        self.work = work

    @classmethod
    def from_review(cls, solved: FigureSleuthData, review: str, work: bytes | None) -> GradeTask:
        task_dir = Path(solved.task_dir)
        files = {f"{SOURCE}/{name}": (task_dir / "input" / name).read_bytes() for name in solved.inputs}
        criteria = []
        for criterion in solved.criteria:
            paths = [f"{TESTS}/{path}" for path in criterion.evidence]
            files |= {f"{TESTS}/{path}": (task_dir / path).read_bytes() for path in criterion.evidence}
            criteria.append({"id": criterion.id, "text": criterion.text, "evidence": paths})
        files[CRITERIA_FILE] = json.dumps({"criteria": criteria}, indent=1).encode()
        files[REVIEW_FILE] = render(parse_review(review)).encode()
        data = GradeData(
            idx=solved.idx,
            name=solved.name,
            prompt=PROMPT,
            image=solved.image,
            workdir=TESTS,
            resources=solved.resources,
            # The grader needs no internet either. The framework keeps its route to the model.
            network=vf.NetworkPolicyConfig(allow=[]),
            timeout=vf.TaskTimeout(agent=GRADER_LIMIT_MINUTES * 60),
            review=review,
            criterion_ids=[criterion.id for criterion in solved.criteria],
            evidence=[path for criterion in criteria for path in criterion["evidence"]],
        )
        return cls(data, files, work)

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        folders = sorted({str(Path(path).parent) for path in self.files} | {f"{WORK_PARENT}/work", "/tmp/grading"})
        await runtime.run(["mkdir", "-p", *folders], {})
        for path, content in self.files.items():
            await runtime.write(path, content)
        if self.work is not None:
            await runtime.write("/tmp/work.tgz", self.work)
            await runtime.run(["tar", "-xzf", "/tmp/work.tgz", "-C", WORK_PARENT], {})
            await runtime.run(["rm", "/tmp/work.tgz"], {})

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        if (await runtime.run(["test", "-e", VERDICT_FILE], {})).exit_code != 0:
            failed = trace.calls[-1].error if trace.calls else None
            # A harness can end its turn when a model call fails, so the grader stops before writing its grades.
            # Raising that call's error lets the grader's ProviderError retry rule run it again.
            if failed is not None and failed.type == "ProviderError":
                raise vf.ProviderError(failed.message, status_code=failed.status_code or 502)
            raise RuntimeError(f"the grader ended without writing {VERDICT_FILE}")
        grades = Grades.model_validate_json(await runtime.read(VERDICT_FILE))
        check_grades(grades, self.data.criterion_ids, parse_review(self.data.review))
        if missed := unopened(trace, self.data.evidence):
            raise RuntimeError(f"the grader did not open: {', '.join(missed)}")
        trace.info["grades"] = [grade.model_dump() for grade in grades.criteria]


def rollout_failed(trace: vf.Trace) -> bool:
    """A harness can end its turn normally after a provider or connection error: on a call that failed, or right
    after the model asked for a tool. Scoring that would count an unfinished review as the model's work."""
    if not trace.ok or not trace.calls:
        return True
    last = trace.calls[-1]
    return last.error is not None or (trace.stop_condition == "agent_completed" and last.finish_reason == "tool_calls")


def work_archive(state: vf.State) -> bytes | None:
    """The reviewer's working files, if the archive is one tar can read."""
    work = getattr(state, "work", None)
    if work is None:
        return None
    try:
        with tarfile.open(fileobj=io.BytesIO(work)) as archive:
            archive.getmembers()
    except tarfile.TarError:
        return None
    return work


class FigureSleuthJudgeEnvConfig(vf.EnvConfig):
    solver: vf.AgentConfig = vf.AgentConfig()
    """The agent reviewing the figure, the policy under evaluation or training."""
    judge: vf.AgentConfig = vf.AgentConfig()
    """The agent grading the review. Its model must be pinned. It runs in a sandbox of its own."""


class FigureSleuthJudgeEnv(vf.Env[FigureSleuthJudgeEnvConfig]):
    def __init__(self, config: FigureSleuthJudgeEnvConfig) -> None:
        if config.judge.model is None:
            raise ValueError("set env.judge.model: left unset, the policy under evaluation would grade itself")
        super().__init__(config)

    async def setup(self, agents: vf.Agents) -> None:
        agents.judge.trainable = False

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        solution = await agents.solver.run(task)
        if rollout_failed(solution) and not solution.is_timeout:
            raise RuntimeError("the reviewer's rollout failed, so the grader never ran")
        # A review outside the format, or an empty one, already scores 0.
        if solution.metrics.get("concerns_submitted"):
            review = solution.info["submitted"]
            await agents.judge.run(GradeTask.from_review(task.data, review, work_archive(solution.state)))

    async def finalize(self, task: vf.Task, episode: vf.Episode) -> None:
        by_agent = {trace.agent.name: trace for trace in episode.traces}
        solution, judge = by_agent["solver"], by_agent.get("judge")
        if not solution.metrics.get("concerns_submitted"):
            return
        if judge is None or not judge.ok or "grades" not in judge.info:
            solution.drop("the grader failed, so the review has no score")
            return
        grades = [Grade.model_validate(grade) for grade in judge.info["grades"]]
        solution.info["grades"] = judge.info["grades"]
        if defects := [grade.criterion_id for grade in grades if grade.defect is not None]:
            # A defective criterion leaves the review without a valid score.
            solution.drop(f"grader reported a defect in: {', '.join(defects)}")
            return
        scores = {grade.criterion_id: grade.score for grade in grades}
        solution.record_metrics({f"criterion/{name}": score for name, score in scores.items()})
        solution.record_metric("coverage", sum(scores.values()) / len(scores))
        solution.rewards[REWARD].score = float(all(score == 1 for score in scores.values()))
