"""FigureSleuth taskset (Verifiers v1).

Each task is one figure from a retracted paper, with the complete paper and its supplements.
The prompt asks for any problems with the figure that the files support, and does not say how
many there are. The agent inspects the files in a sandbox without network and saves
`/app/review.json`, a list of concerns that may be empty. A review outside the stated format
scores 0 without grading. Otherwise a grader agent scores every expert criterion 0, 0.5 or 1
(see `judge.py`); the reward is 1 only when every criterion scores 1.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf
from huggingface_hub import snapshot_download
from pydantic import BaseModel

from .submission import Concern, parse_review

__all__ = ["FigureSleuthConfig", "FigureSleuthData", "FigureSleuthTask", "FigureSleuthTaskset"]

DATASET = "degtrdg/figuresleuth"
"""Hugging Face dataset with the tasks."""
REVISION = "301ffa2306739667d1ec9f79859db644d2fb29eb"

SANDBOX_IMAGE = "prime/cmx49ij7h0001eiq9qoedag9q/figuresleuth:v1"
"""Built from scripts/figuresleuth/Dockerfile: Python image and PDF libraries, ImageMagick and Poppler.

The Prime registry gives this image no digest to pin. The tag points at Prime image id za9jmm9o649ydu1e0s3puza4
(617,135,690 bytes, pushed 2026-12-01). A rebuild gets a new tag.
"""

WORKDIR = "/app"
REVIEW = f"{WORKDIR}/review.json"
MAX_REVIEW_BYTES = 1024 * 1024
WORK_ARCHIVE = "/tmp/work.tgz"
MAX_WORK_BYTES = 512 * 1024 * 1024
READ_TIMEOUT_S = 30
REWARD = "all_concerns_found"

TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=60 * 60)
"""One hour for the agent."""

RESOURCES = vf.TaskResources(cpu=2, memory=8, disk=10)
"""Enough memory to load the full-resolution figures and render PDF pages."""


class Criterion(BaseModel):
    id: str
    text: str
    """The concern an expert selected, as one complete observation."""
    evidence: list[str]
    """Comparison images for the grader, as paths under the task's data directory."""


class FigureSleuthData(vf.TaskData):
    inputs: list[str]
    """Files written to the sandbox workspace before the agent starts."""
    figures: list[str]
    """The figure and caption images under review, among `inputs`."""
    criteria: list[Criterion]
    task_dir: str
    """Host path of the task's data."""


class FigureSleuthState(vf.State):
    work: bytes | None = None
    """The agent's `/app/work` as a gzipped tar, for the grader to check its method and not only its answer."""


class FigureSleuthTaskConfig(vf.TaskConfig):
    work_dir: Path | None = None
    """If set, each rollout's `/app/work` is also saved here as `<trace id>.tgz`."""


class FigureSleuthTask(vf.Task[FigureSleuthData, FigureSleuthState, FigureSleuthTaskConfig]):
    NEEDS_CONTAINER = True

    @property
    def key(self) -> str:
        """The task's name: its data holds a host path, which differs between machines."""
        return self.data.name

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        for name in self.data.inputs:
            await runtime.write(f"{WORKDIR}/{name}", (Path(self.data.task_dir) / "input" / name).read_bytes())

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """The saved review, read through the runtime's file API after the agent stops. A review that
        is missing, too large or not UTF-8 is recorded as absent, with the reason."""
        try:
            raw = await asyncio.wait_for(runtime.read(REVIEW, max_bytes=MAX_REVIEW_BYTES), READ_TIMEOUT_S)
            trace.info["submitted"] = raw.decode("utf-8")
        except (FileNotFoundError, asyncio.TimeoutError, UnicodeDecodeError, vf.SandboxError) as error:
            trace.info["submitted"] = None
            trace.info["submission_error"] = f"{type(error).__name__}: {error}"
        try:
            await runtime.run(["tar", "-czf", WORK_ARCHIVE, "-C", WORKDIR, "work"], env={})
            trace.state.work = await asyncio.wait_for(runtime.read(WORK_ARCHIVE, max_bytes=MAX_WORK_BYTES), 300)
        except (FileNotFoundError, asyncio.TimeoutError, vf.SandboxError) as error:
            trace.info["work_error"] = f"{type(error).__name__}: {error}"
        if self.config.work_dir is not None and trace.state.work is not None:
            target = self.config.work_dir / f"{trace.id}.tgz"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(trace.state.work)
            trace.info["work_archive"] = str(target)

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free: the workspace holds every input, and the sandbox has its image and PDF tools."""
        tools = "python3 -c 'import cv2, fitz, numpy, PIL, scipy' && command -v convert pdftotext pdftoppm"
        files = " && ".join(f"test -s {WORKDIR}/{name}" for name in self.data.inputs)
        result = await runtime.run(["sh", "-c", f"{tools} && {files} && test -d {WORKDIR}/work"], env={})
        return result.exit_code == 0

    def accepted(self, trace: vf.Trace) -> list[Concern] | None:
        """The review's concerns when it follows the stated format, else None with the reason recorded."""
        submitted = trace.info.get("submitted")
        if submitted is None:
            return None
        try:
            return parse_review(submitted)
        except ValueError as error:
            trace.info["submission_error"] = str(error)
            return None

    @vf.metric
    async def format_valid(self, trace: vf.Trace) -> float:
        return float(self.accepted(trace) is not None)

    @vf.reward
    async def all_concerns_found(self, trace: vf.Trace) -> float:
        """1 when every criterion scores 1, else 0. This records 0 and the number of concerns submitted; for a
        review that follows the format and lists a concern, `FigureSleuthJudgeEnv` then runs the grader and sets
        the reward and the per-criterion metrics. Concerns outside the criteria are not graded."""
        concerns = self.accepted(trace)
        trace.record_metric("concerns_submitted", float(len(concerns or [])))
        trace.record_metric("coverage", 0.0)
        return 0.0


class FigureSleuthConfig(vf.TasksetConfig):
    task: FigureSleuthTaskConfig = FigureSleuthTaskConfig()
    data_dir: Path | None = None
    """Local copy of the dataset, in place of the Hugging Face one."""


class FigureSleuthTaskset(vf.Taskset[FigureSleuthTask, FigureSleuthConfig]):
    def load(self) -> Iterator[FigureSleuthTask]:
        root = self.config.data_dir
        if root is None:
            root = Path(snapshot_download(DATASET, repo_type="dataset", revision=REVISION))
        for line in (root / "tasks.jsonl").read_text().splitlines():
            row = json.loads(line)
            data = FigureSleuthData(
                id=row["name"],
                name=row["name"],
                prompt=row["prompt"],
                image=SANDBOX_IMAGE,
                workdir=WORKDIR,
                network=vf.NetworkPolicyConfig(allow=[]),
                timeout=TIMEOUT,
                resources=RESOURCES,
                inputs=row["inputs"],
                figures=row["figures"],
                criteria=row["criteria"],
                task_dir=str((root / "tasks" / row["name"]).resolve()),
            )
            yield FigureSleuthTask(data, self.config.task)
