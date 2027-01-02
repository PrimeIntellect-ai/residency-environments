"""The lean-bump taskset. The agent repairs a Lean project so it builds on a newer Mathlib
without changing what the target theorems say. A grader in a fresh sandbox decides the reward."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1 import NetworkPolicyConfig

from lean_bump.bundle import grader_bundle
from lean_bump.prompt import HISTORY, PROMPT
from lean_bump.sandbox import AGENT_USER, HARDEN, REAP, WORKDIR

GRADER = "/opt/lean-bump/grade.sh"
RESULT = "/opt/lean-bump/result.json"
GRADER_PY = "/opt/lean-bump/grade_project.py"
ARTIFACT_DIR = "/logs/artifacts"
ARTIFACT = f"{ARTIFACT_DIR}/lean-src.tar"
SUBMISSION = "/var/tmp/lean-bump-submission"
TRANSFER = Path(__file__).with_name("transfer.py").read_text()


class LeanBumpData(vf.TaskData):
    agent_user: str | None = AGENT_USER
    network: NetworkPolicyConfig = Field(default_factory=lambda: NetworkPolicyConfig(allow=[]))
    scoring: vf.ScoringConfig = vf.ScoringConfig(mode="isolated")
    project: str
    commit: str
    mathlib_old: str
    mathlib_new: str
    toolchain: str
    lake_flags: str = ""
    targets_total: int = 0
    tier: str | None = None


def last_json(text: str) -> dict:
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    try:
        return json.loads(lines[-1]) if lines else {}
    except ValueError:
        return {}


class LeanBumpTask(vf.Task[LeanBumpData]):
    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        result = await runtime.run(["sh", "-c", HARDEN], {"LEAN_BUMP_OLD": self.data.mathlib_old})
        if result.exit_code != 0:
            raise RuntimeError(f"hardening failed (exit {result.exit_code}): {result.stderr[-500:]}")

    async def stage_verifier(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        bundle = grader_bundle()
        await runtime.write(GRADER_PY, bundle)
        await runtime.run(["chmod", "700", GRADER_PY], {})
        trace.info["grader_sha256"] = hashlib.sha256(bundle).hexdigest()

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        reaped = (await runtime.run(["sh", "-c", REAP], {})).exit_code == 0
        transfer: dict = {"reaped": reaped}
        if reaped:
            await runtime.run(["sh", "-c", f"rm -rf {ARTIFACT_DIR} && mkdir -p -m 700 {ARTIFACT_DIR}"], {})
            pack = await runtime.run(["python3", "-c", TRANSFER, "pack", WORKDIR, ARTIFACT], {})
            transfer.update(pack_exit=pack.exit_code, pack=last_json(pack.stdout))
        trace.info["transfer"] = transfer

    @vf.reward
    async def passes_grader(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        transfer = trace.info.get("transfer") or {}
        if not transfer.get("reaped"):
            trace.info["grader"] = {"error": f"processes of {AGENT_USER} survived SIGKILL; not graded"}
            return 0.0
        if transfer.get("pack_exit") != 0:
            trace.info["grader"] = {"error": f"the agent's files could not be packed: {transfer.get('pack')}"}
            return 0.0
        unpack = await runtime.run(["python3", "-c", TRANSFER, "unpack", ARTIFACT, SUBMISSION], {})
        if unpack.exit_code != 0:
            trace.info["grader"] = {"error": f"the packed files were rejected: {last_json(unpack.stdout)}"}
            return 0.0
        run = await runtime.run([GRADER, SUBMISSION, RESULT], {})
        try:
            result = json.loads((await runtime.read(RESULT)).decode())
        except (ValueError, OSError):
            return 0.0
        steps = result.get("steps", {})
        decl = steps.get("declarations", {})
        trace.metrics.update(
            {
                "targets_proved": float(result.get("metrics", {}).get("targets_proved", 0)),
                "modules_built": float(result.get("metrics", {}).get("modules_built", 0)),
                "agent_processes_reaped": 1.0,
                "files_packed": float(transfer.get("pack", {}).get("files", 0)),
                "files_not_packed": float(sum(transfer.get("pack", {}).get("skipped", {}).values())),
                "files_rejected_on_unpack": float(last_json(unpack.stdout).get("rejected_total", 0)),
                "grader_exit": float(run.exit_code),
                "build_failed": float(steps.get("build", {}).get("exit", 0) != 0),
                "new_modules": float(len(steps.get("new_modules", []))),
                "declaration_violations": float(decl.get("violations_total", 0)),
                "trusted_tree_modified": float(len(steps.get("trusted_tree_modified", []))),
                "ungraded_restored": float(steps.get("ungraded_restored", {}).get("total", 0)),
            }
        )
        trace.info["grader"] = {
            "failed_targets": dict(list(result.get("failed_targets", {}).items())[:25]),
            "failed_targets_total": result.get("failed_targets_total"),
            "build_first_errors": steps.get("build", {}).get("first_errors", [])[:5],
            "new_modules": steps.get("new_modules", [])[:10],
            "new_modules_exported": steps.get("new_modules_exported", {}),
            "declaration_violations": decl.get("violations", [])[:10],
            "removed_declarations": decl.get("removed_total", 0),
            "second_kernel": steps.get("second_kernel", {}),
            "ungraded_restored": steps.get("ungraded_restored", {}),
            "error": result.get("error"),
        }
        return float(result.get("reward", 0))


class LeanBumpConfig(vf.TasksetConfig):
    dataset: str = "final50.jsonl"
    """Path to a JSONL file of rows, the name of a file shipped in `lean_bump/data`, or a Hugging Face dataset id."""
    image_template: str = "prime/primeintellect/{image}"
    """Task image tag; `{task}` is the row's task id and `{image}` the row's `image` column (`lean-bump:<task>`)."""


def read_rows(source: str) -> list[dict]:
    path = Path(source)
    if not path.exists():
        packaged = Path(__file__).parent / "data" / path.name
        if packaged.exists():
            path = packaged
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    from datasets import load_dataset

    return [dict(r) for r in load_dataset(source, split="train")]


class LeanBumpTaskset(vf.Taskset[LeanBumpTask, LeanBumpConfig]):
    def load(self) -> Iterator[LeanBumpTask]:
        for row in read_rows(self.config.dataset):
            if "image" in row and not row["image"]:
                continue
            versions = {"workdir": WORKDIR, "old": row["mathlib_old"][:10], "new": row["mathlib_new"][:10]}
            history = HISTORY["log" if row.get("mathlib_history") == "log" else "full"].format(**versions)
            prompt = PROMPT.format(
                **versions, toolchain=row["toolchain"], flags=row.get("lake_flags") or "", history=history
            ).replace("`lake build `", "`lake build`")
            yield LeanBumpTask(
                LeanBumpData(
                    id=row["task"],
                    name=f"{row['project']}-{row['commit'][:8]}",
                    prompt=prompt,
                    image=self.config.image_template.format(
                        task=row["task"], image=row.get("image") or f"lean-bump:{row['task']}"
                    ),
                    workdir=WORKDIR,
                    project=row["project"],
                    commit=row["commit"],
                    mathlib_old=row["mathlib_old"],
                    mathlib_new=row["mathlib_new"],
                    toolchain=row["toolchain"],
                    lake_flags=row.get("lake_flags") or "",
                    targets_total=row.get("target_count", 0),
                    tier=row.get("tier"),
                ),
                self.config.task,
            )


__all__ = ["LeanBumpConfig", "LeanBumpData", "LeanBumpTask", "LeanBumpTaskset"]
