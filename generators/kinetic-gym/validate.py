"""Model-free checks against native Verifiers lifecycle and optional CPU physics."""

import argparse
import asyncio
import base64
import json
import os
import subprocess
import tarfile
import uuid
from pathlib import Path
from unittest.mock import patch

import verifiers.v1 as vf
from kinetic_gym_workshop import workshop as w
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.graph import prepare_turn
from verifiers.v1.harness import Harness
from verifiers.v1.runtimes import DockerConfig, provision_runtime
from verifiers.v1.trace import AgentInfo, ModelCall, TraceTask
from verifiers.v1.utils.artifacts import restore


class FixtureTask(w.WorkspaceTask):
    fail_setup = False
    fail_video = False
    large_video_manifest = False

    async def setup(self, trace, runtime):
        if self.budget is not None:
            self.budget.track(trace)
        result = await runtime.run(["mkdir", "-p", w.CANDIDATE, w.INSPECTION], {})
        assert result.exit_code == 0
        if self.data.snapshot:
            await restore(runtime, {w.CANDIDATE: base64.b64decode(self.data.snapshot)})
        if self.data.research is not None:
            await runtime.write(w.WORKSPACE + "/research.json", self.data.research.model_dump_json().encode())
        await runtime.write(w.CANDIDATE + "/sentinel.txt", b"retain partial work")
        await runtime.write(w.WORKSPACE + "/research/probe.py", b"probe = 'retain research'\n")
        await runtime.write(
            w.WORKSPACE + "/foundation/ready.json",
            json.dumps(
                {
                    "mujoco_version": "4.0.0",
                    "renderer": "filament",
                }
            ).encode(),
        )
        linked = await runtime.run(
            ["sh", "-ec", f"mkdir -p {w.WORKSPACE}/foundation; ln -s /usr/local {w.WORKSPACE}/foundation/python-env"],
            {},
        )
        assert linked.exit_code == 0
        video = b"synthetic video-export fixture"
        metadata = {
            "id": "record-00",
            "frames": 1,
            "fps": 25.0,
            "width": 1280,
            "height": 720,
            "renderer": "filament",
            "camera": "agentview",
            "scene_sha256": "0" * 64,
            "sim_times": [0.02],
            "truncated": False,
            "simulation_error": None,
            "mujoco_version": "4.0.0",
            "bytes": len(video),
        }
        if self.large_video_manifest:
            metadata["simulation_error"] = "x" * (600 * 1024)
        await runtime.write(w.WORKSPACE + "/videos/record-00/video.mp4", video)
        encoder = (
            "raise RuntimeError('Injected video failure')"
            if self.fail_video
            else "print(" + repr(json.dumps([metadata])) + ")"
        )
        await runtime.write(w.WORKSPACE + "/foundation/kinetic_mujoco.py", encoder.encode())
        if self.fail_setup:
            raise RuntimeError("Injected setup failure")


class FixtureHarness(Harness[vf.HarnessConfig]):
    SUPPORTS_RESUME = True
    case: str

    def emit(self, trace):
        prepare_turn(trace, [vf.UserMessage(content="synthetic fixture")]).commit(
            vf.Response(
                id="fixture",
                created=0,
                model="fixture",
                message=vf.AssistantMessage(content="fixture reply"),
                finish_reason="stop",
                usage=vf.Usage(prompt_tokens=1, completion_tokens=1),
            )
        )

    def boundary(self, trace):
        self.capped = True
        trace.info["acp_lifecycle"] = {
            w.LIFECYCLE_META_NAMESPACE: [
                {
                    "stop_reason": "max_turn_requests",
                    "infrastructure_status": "ok",
                    "terminal_quiescence_observed": True,
                }
            ]
        }
        trace.stop("max_turns")

    async def candidate(self, runtime):
        manifest = {
            "engine": "mujoco",
            "taskset_id": "workshop-fixture",
            "instructions": "Fixture",
            "success_criteria": "Fixture",
            "clock_mode": "stepped",
            "control_dt_s": 0.02,
            "max_steps": 600,
            "wall_clock_s": 60,
        }
        await runtime.write(w.CANDIDATE + "/manifest.json", json.dumps(manifest).encode())
        await runtime.write(w.CANDIDATE + "/pyproject.toml", b'[project]\nname="workshop-fixture"\n')
        await runtime.write(w.CANDIDATE + "/eval.toml", b"dry_run=true\n")

    async def review(self, runtime):
        await runtime.write(w.INSPECTION + "/partial.txt", b"retain independent inspection work")
        check = {"status": "pass", "details": "Synthetic fixture", "evidence": ["inspection/partial.txt"]}
        await runtime.write(
            w.INSPECTION + "/review.json",
            json.dumps(
                {
                    "summary": "Synthetic boundary lifecycle, not physics validation",
                    **dict.fromkeys(w.CHECKS, check),
                }
            ).encode(),
        )

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        if self.case == "complete_boundary" and data.prompt_text.startswith(w.prompts.CONTINUE):
            raise AssertionError("A valid completed phase must advance instead of restarting")
        if self.case == "ready_checkpoint" and data.name == "Architect":
            raise AssertionError("An existing candidate ready for inspection must not be rebuilt")
        if self.case in ("complete_boundary", "ready_checkpoint") and data.name == "Inspector":
            self.emit(trace)
            await self.review(runtime)
            if self.case == "complete_boundary":
                self.boundary(trace)
            return vf.ProgramResult(0, "", "")
        if self.case in ("boundary", "boundary_mutation") and data.name == "Inspector":
            self.emit(trace)
            if not getattr(self, "capped", False):
                await runtime.write(w.INSPECTION + "/partial.txt", b"retain independent inspection work")
                if self.case == "boundary_mutation":
                    await runtime.write(w.CANDIDATE + "/sentinel.txt", b"tampered")
                self.boundary(trace)
            else:
                assert await runtime.read(w.INSPECTION + "/partial.txt") == b"retain independent inspection work"
                await self.review(runtime)
            return vf.ProgramResult(0, "", "")
        if self.case in ("boundary", "boundary_mutation") and data.prompt.startswith(w.prompts.CONTINUE):
            assert await runtime.read(w.WORKSPACE + "/research/boundary-step.txt") == b"retain in-flight build"
            await self.candidate(runtime)
            self.emit(trace)
            return vf.ProgramResult(0, "", "")
        if data.name == "Inspector":
            raise RuntimeError("Injected Inspector failure")
        if self.case == "error":
            raise ValueError("Injected agent failure")
        if self.case in ("resume", "resume_workspace"):
            expected = "Continue your interrupted BUILD" if self.case == "resume_workspace" else "Now implement"
            assert data.prompt.startswith(expected), "Resumed model was asked to repeat research"
            if self.case == "resume_workspace":
                assert await runtime.read(w.WORKSPACE + "/research/previous-step.txt") == b"previous agent work"
                assert "phase deliverable is missing or invalid" in data.prompt
                assert "/app/workshop/schemas" in data.prompt
            assert json.loads(await runtime.read(w.WORKSPACE + "/research.json")) == data.research.model_dump()
            self.emit(trace)
            trace.stop("max_total_tokens")
            return vf.ProgramResult(0, "", "")
        if self.case == "budget":
            await runtime.write(w.WORKSPACE + "/research/previous-step.txt", b"previous agent work")
        research = {} if self.case == "validation" else {"plan": "Fixture", "assumptions": [], "sources": []}
        await runtime.write(w.WORKSPACE + "/research.json", json.dumps(research).encode())
        self.emit(trace)
        return vf.ProgramResult(0, "", "")

    async def resume(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, messages, tool_interception_url=None):
        self.emit(trace)
        if self.case in ("boundary", "boundary_mutation", "boundary_money", "complete_boundary"):
            if self.case == "complete_boundary":
                await self.candidate(runtime)
            if self.case == "boundary_money":
                trace.calls.append(
                    ModelCall(finish_reason="stop", usage=vf.Usage(prompt_tokens=1, completion_tokens=1, cost=0.1))
                )
            await runtime.write(w.WORKSPACE + "/research/boundary-step.txt", b"retain in-flight build")
            self.boundary(trace)
            return vf.ProgramResult(0, "", "")
        if self.case == "validation" and not getattr(self, "repaired", False):
            assert "phase deliverable is missing or invalid" in messages[-1].content
            await runtime.write(
                w.WORKSPACE + "/research.json", b'{"plan":"Corrected report","assumptions":[],"sources":[]}'
            )
            self.repaired = True
            return vf.ProgramResult(0, "", "")
        if self.case in ("cancel", "money_cancel"):
            raise asyncio.CancelledError()
        if self.case == "deadline":
            await asyncio.sleep(60)
        if self.case == "inspector":
            await self.candidate(runtime)
        else:
            trace.stop("max_total_tokens")
        return vf.ProgramResult(0, "", "")


def owned(scope):
    return subprocess.check_output(
        ["docker", "ps", "-aq", "--filter", f"label=verifiers.run={scope}"],
        text=True,
        timeout=20,
    ).split()


def cleanup(scope):
    for container in owned(scope):
        subprocess.run(["docker", "rm", "-f", container], check=True, stdout=subprocess.DEVNULL, timeout=30)


async def lifecycle(case, directory):
    scope = "workshop-check-" + uuid.uuid4().hex
    os.environ["VF_RUN_ID"] = scope
    cfg = w.WorkshopConfig(
        request="Synthetic lifecycle check",
        execute=True,
        max_rounds=1,
        budget_usd=5.0
        if case
        in ("money_cancel", "boundary", "boundary_mutation", "boundary_money", "complete_boundary", "ready_checkpoint")
        else None,
        spent_usd=4.7
        if case == "boundary_money"
        else 0.25
        if case in ("money_cancel", "boundary", "boundary_mutation", "complete_boundary", "ready_checkpoint")
        else 0.0,
    )
    cfg.agent.runtime.memory = 1
    if case == "resume_workspace":
        cfg.resume_from = directory / "budget"
    if case == "ready_checkpoint":
        cfg.resume_from = directory / "complete_boundary"
    if case == "deadline":
        cfg.timeout_s = 3
    cfg.agent.client = EvalClientConfig(base_url="http://127.0.0.1:1/v1", api_key_var="WORKSHOP_UNUSED_KEY")
    original_make, original_task, original_collect = vf.make_agent, w._task, w.collect

    def make(spec):
        agent = original_make(spec)
        agent.harness = FixtureHarness(vf.HarnessConfig(id="fixture"))
        agent.harness.case = case
        return agent

    def task(*args, **kwargs):
        value = original_task(*args, **kwargs)
        result = FixtureTask(value.data, value.config)
        result.fail_setup = case == "setup"
        result.budget = value.budget
        result.fail_video = case == "video_error"
        result.large_video_manifest = case == "video_manifest_bound"
        return result

    async def collect(*args, **kwargs):
        if case == "archive_error":
            raise ValueError("Injected archive failure")
        return await original_collect(*args, **kwargs)

    output = directory / case
    try:
        with (
            patch.object(w.vf, "make_agent", make),
            patch.object(w, "_task", task),
            patch.object(w, "collect", collect),
        ):
            try:
                if case == "resume":
                    await w.run_workshop(
                        cfg, output, research=w.ResearchReport(plan="Saved agent design", assumptions=[], sources=[])
                    )
                else:
                    await w.run_workshop(cfg, output)
            except (w.BudgetExhausted, asyncio.CancelledError, RuntimeError, ValueError, TimeoutError, vf.TaskError):
                pass
            else:
                if case not in ("boundary", "complete_boundary", "ready_checkpoint"):
                    raise AssertionError("Expected injected failure")
        state = json.loads((output / "run.json").read_text())
        expected = {
            "budget": "budget_exhausted",
            "boundary": "reviewed",
            "complete_boundary": "reviewed",
            "ready_checkpoint": "reviewed",
            "boundary_mutation": "failed",
            "boundary_money": "budget_exhausted",
            "resume": "budget_exhausted",
            "resume_workspace": "budget_exhausted",
            "validation": "budget_exhausted",
            "cancel": "cancelled",
            "money_cancel": "cancelled",
            "error": "failed",
            "inspector": "failed",
            "archive_error": "budget_exhausted",
            "setup": "failed",
            "deadline": "timed_out",
            "video_error": "budget_exhausted",
            "video_manifest_bound": "budget_exhausted",
        }[case]
        assert state["status"] == expected, state
        if case == "boundary":
            assert state["continuations"] == 2 and state["qualified"] is False
            usage = json.loads((output / "usage.json").read_text())
            assert usage["accounted_usd"] == 0.25 and len(usage["roles"]) == 4
            for index in (1, 3):
                old = json.loads((output / f"trace-{index}.json").read_text())
                assert old["stop_condition"] == "max_turns" and not old["errors"], old
        if case in ("complete_boundary", "ready_checkpoint"):
            assert state["continuations"] == 0 and state["qualified"] is False
            first = json.loads((output / "trace-1.json").read_text())
            if case == "ready_checkpoint":
                assert not first["nodes"], "Existing work was unnecessarily rebuilt"
            else:
                assert first["info"]["workshop_phase_delivered"] is True and not first["errors"]
        if case == "boundary_mutation":
            assert state["continuations"] == 1 and "modified the candidate" in state["error"]
        if case == "boundary_money":
            assert state["continuations"] == 0 and state["stop_reason"] == "monetary_budget"
            usage = json.loads((output / "usage.json").read_text())
            assert abs(usage["accounted_usd"] - 4.8) < 1e-9 and len(usage["roles"]) == 1
        if case == "money_cancel":
            usage = json.loads((output / "usage.json").read_text())
            assert usage["accounted_usd"] == 0.25 and len(usage["roles"]) == 1
        if case in ("budget", "resume", "resume_workspace", "validation"):
            trace = json.loads((output / "trace-1.json").read_text())
            replies = sum(node["message"]["role"] == "assistant" for node in trace["nodes"])
            expected_replies = 3 if case == "validation" else 2 if case == "budget" else 1
            assert replies == expected_replies, "Unexpected phase or repeated research"
        if case == "resume_workspace":
            assert json.loads((output / "resume.json").read_text())["source"] == str((directory / "budget").resolve())
        if case == "validation":
            assert json.loads((output / "research.json").read_text())["plan"] == "Corrected report"
        if case == "resume":
            assert json.loads((output / "research.json").read_text())["plan"] == "Saved agent design"
            assert json.loads((output / "plan.json").read_text())["research_resumed"] is True
        if case in ("video_error", "video_manifest_bound"):
            assert state.get("video_errors", {}).get("architect"), "Untrusted video export did not enforce its bounds"
        else:
            assert state.get("videos", {}).get("architect"), "Owner videos were not exported"
            for paths in state["videos"].values():
                for path in paths:
                    assert (output / path).read_bytes() == b"synthetic video-export fixture"
        archives = list(output.glob("*-workspace.tar"))
        if case == "archive_error":
            assert state["archive_errors"], state
        else:
            assert len(archives) == (
                2
                if case in ("inspector", "boundary", "boundary_mutation", "complete_boundary", "ready_checkpoint")
                else 1
            ), archives
            for path in archives:
                with tarfile.open(path, mode="r:") as archive:
                    assert not any("python-env" in member.name or "/videos/" in member.name for member in archive)
                    sentinel = next(member for member in archive if member.name.endswith("/sentinel.txt"))
                    expected_sentinel = (
                        b"tampered"
                        if case == "boundary_mutation" and path.name.startswith("inspector")
                        else b"retain partial work"
                    )
                    assert archive.extractfile(sentinel).read() == expected_sentinel
                    probe = next(member for member in archive if member.name.endswith("/research/probe.py"))
                    assert archive.extractfile(probe).read() == b"probe = 'retain research'\n"
        assert not owned(scope), "Native owner cleanup leaked a container"
        print(f"PASS: native {case}; original status, bounded archives, owner cleanup", flush=True)
    finally:
        cleanup(scope)


async def physics(directory):
    scope = "workshop-physics-" + uuid.uuid4().hex
    os.environ["VF_RUN_ID"] = scope
    task = w._task(w.WorkshopConfig(request="No model"), "Architect", "No model")
    try:
        async with provision_runtime(DockerConfig(image="python:3.12-slim", cpu=2, memory=3)) as runtime:
            runtime = runtime.with_env({**runtime.env, **task.runtime_env()})
            trace = vf.Trace(
                task=TraceTask(type="WorkspaceTask", data=task.data), agent=AgentInfo(config=vf.AgentConfig())
            )
            await task.setup(trace, runtime)
            ready = trace.info["workshop_foundation"]
            assert ready["mujoco_version"] == "4.0.0", ready
            assert ready["renderer"] == "filament", ready
            assert "visual meshes" in ready["visualization"], ready
            assert ready["status"] == "physics_ready" and ready["gravity_advanced"] and ready["robot_moved"]
            (directory / "physics.json").write_text(json.dumps(ready, indent=2))
            for camera in ready["cameras"]:
                pixels = await runtime.read(w.WORKSPACE + f"/foundation/{camera}.png")
                assert pixels.startswith(b"\x89PNG")
                (directory / f"{camera}.png").write_bytes(pixels)
            script = """
import io,sys,numpy as np,mujoco
from pathlib import Path
from PIL import Image
sys.path.insert(0,'/app/workshop/foundation')
from kinetic_mujoco import Simulation,scene_xml
import xml.etree.ElementTree as ET
from unittest.mock import patch
assets=Path('/app/workshop/foundation/panda')
scenes=[
 '<body name="ball" pos="0.55 0.4 0.5"><freejoint/><geom type="sphere" size="0.03" mass="0.02"/></body>',
 '<body name="door" pos="0.6 0.3 0.3"><joint type="hinge" axis="0 1 0"/><geom type="box" pos="0.05 0 0" size="0.02 0.08 0.18" mass="0.2"/></body>',
]
for body in scenes:
 with Simulation(scene_xml(body,assets),assets,max_steps=100) as sim:
  before=sim.data.qpos.copy()
  for _ in range(30): sim.step(sim.data.ctrl.tolist())
  assert np.isfinite(sim.data.qpos).all() and np.linalg.norm(sim.data.qpos-before)>0.01
  assert not any('ball' in key or 'door' in key for key in sim.state())
  for kwargs in ({'control_dt':True},{'wall_seconds':True},{'max_steps':False}):
   try: Simulation(scene_xml(body,assets),assets,**kwargs)
   except ValueError: pass
   else: raise AssertionError('Boolean budget accepted')
  for invalid in ([False]*8,[float('nan')]*8,[float('inf')]*8,[10**400]*8,[-10**400]*8,[1e20]*8,[0]*7):
   try: sim.step(invalid)
   except ValueError: pass
   else: raise AssertionError('Invalid control accepted')
  try: sim.camera('unknown')
  except ValueError: pass
  else: raise AssertionError('Invalid camera accepted')
  for camera in ('agentview','robot0_eye_in_hand'):
   before_time=float(sim.data.time)
   assert Image.open(io.BytesIO(sim.camera(camera,1024))).size==(1024,1024)
   assert float(sim.data.time)==before_time
for _ in range(5):
 with Simulation(scene_xml('',assets),assets,max_steps=2) as sim:
  sim.step(sim.data.ctrl.tolist())
with Simulation(scene_xml('',assets),assets,max_steps=2) as sim:
 sim.step(sim.data.ctrl.tolist())
 assert sim._video is None,'The recording slot bound was exceeded'
table='<geom name="table" type="box" pos=".5 0 .15" size=".3 .35 .15"/>'
for seed in (1000,1099,2000,2019,3000,3019):
 with Simulation(scene_xml(table,assets),assets,max_steps=600) as sim:
  for _ in range(25): sim.step(sim.data.ctrl.tolist())
  original_step=mujoco.mj_step
  penetration=[0.]
  def measured_step(model,data,nstep=1):
   for _ in range(nstep):
    original_step(model,data)
    if data.ncon:
     penetration[0]=max(penetration[0],max(0.,-min(c.dist for c in data.contact[:data.ncon])))
  mujoco.mj_step=measured_step
  try:
   bounds=sim.model.actuator_ctrlrange
   rng=np.random.default_rng(seed)
   for _ in range(50):
    action=rng.uniform(bounds[:,0],bounds[:,1]).tolist()
    for _ in range(10): sim.step(action)
   assert penetration[0]<=0.001,(seed,penetration[0])
   assert not np.any(sim.data.warning.number),sim.data.warning.number
  finally: mujoco.mj_step=original_step

import unittest
class IntegrityChecks(unittest.TestCase):
 def test_visual_meshes_preserve_physics(self):
  xml=scene_xml('',assets)
  full=mujoco.MjModel.from_xml_string(xml)
  stripped=ET.fromstring(xml)
  for parent in stripped.iter():
   for child in list(parent):
    if child.tag=='geom' and child.get('class')=='visual': parent.remove(child)
  old=mujoco.MjModel.from_xml_string(ET.tostring(stripped,encoding='unicode'))
  self.assertGreater(full.ngeom,old.ngeom)
  for name in ('body_mass','body_inertia','body_ipos','body_iquat','dof_damping','jnt_range','actuator_ctrlrange','actuator_forcerange'):
   np.testing.assert_array_equal(getattr(full,name),getattr(old,name))
  for name in ('geom_type','geom_size','geom_pos','geom_quat','geom_friction','geom_contype','geom_conaffinity'):
   a=(full.geom_contype!=0)|(full.geom_conaffinity!=0)
   b=(old.geom_contype!=0)|(old.geom_conaffinity!=0)
   np.testing.assert_array_equal(getattr(full,name)[a],getattr(old,name)[b])
 def test_filament_failure_does_not_fall_back(self):
  with Simulation(scene_xml('',assets),assets,max_steps=2) as sim:
   before=float(sim.data.time)
   with patch('kinetic_mujoco.mjrf.Context',side_effect=RuntimeError('Injected Filament failure')):
    with self.assertRaisesRegex(RuntimeError,'Injected Filament failure'): sim.camera('agentview')
   self.assertEqual(float(sim.data.time),before)
 def test_spinning_free_body_keeps_its_clock(self):
  body='<body name="spin" pos="0.55 0.4 10"><freejoint name="spin_free"/><geom type="ellipsoid" size=".02 .03 .05" mass=".1"/></body>'
  with Simulation(scene_xml(body,assets),assets,max_steps=100) as sim:
   adr=int(sim.model.joint('spin_free').dofadr[0])
   sim.data.qvel[adr+3:adr+6]=[4000,5000,6000]
   for _ in range(50):
    before=float(sim.data.time)
    sim.step(sim.data.ctrl.tolist())
    self.assertAlmostEqual(float(sim.data.time),before+sim.control_dt,places=8)
   self.assertFalse(np.any(sim.data.warning.number))
 def test_numerical_failures_latch(self):
  for fault in ('reset','warning','exception'):
   with self.subTest(fault=fault),Simulation(scene_xml('',assets),assets,max_steps=100) as sim:
    sim.step(sim.data.ctrl.tolist())
    original=mujoco.mj_step
    def faulty(model,data,**kwargs):
     if fault=='exception': raise RuntimeError('Injected engine failure')
     original(model,data,**kwargs)
     if fault=='reset': mujoco.mj_resetData(model,data)
     else: data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number+=1
    mujoco.mj_step=faulty
    try:
     with self.assertRaises(RuntimeError): sim.step(sim.data.ctrl.tolist())
    finally: mujoco.mj_step=original
    before=float(sim.data.time)
    for operation in (sim.state,lambda:sim.camera('agentview'),lambda:sim.step(sim.data.ctrl.tolist())):
     with self.assertRaises(RuntimeError): operation()
    self.assertEqual(float(sim.data.time),before)
result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(IntegrityChecks))
assert result.wasSuccessful()
"""
            await runtime.write("/tmp/check_scenes.py", script.encode())
            result = await runtime.run([runtime.env["WORKSHOP_PYTHON"], "/tmp/check_scenes.py"], {})
            (directory / "physics-stdout.log").write_text(result.stdout)
            (directory / "physics-stderr.log").write_text(result.stderr)
            assert result.exit_code == 0, result.stderr
            copied = await runtime.run(["cp", "-r", w.WORKSPACE + "/foundation/panda", w.CANDIDATE + "/panda"], {})
            assert copied.exit_code == 0, copied.stderr
            snapshot = await w._snapshot(runtime)
            signature = w.snapshot_signature(snapshot)
            await restore(runtime, {w.CANDIDATE: snapshot})
            assert w.snapshot_signature(await w._snapshot(runtime)) == signature
            workspace = await w.collect(
                runtime,
                [w.Artifact(source=w.WORKSPACE, exclude=["python-env", "videos", "__pycache__", "*.pyc"])],
                max_bytes=w.MAX_WORKSPACE_BYTES,
                sweep=False,
            )
            archive_bytes = len(workspace[w.WORKSPACE])
            assert w.MAX_ARTIFACT_BYTES < archive_bytes <= w.MAX_WORKSPACE_BYTES
            (directory / "archive-check.json").write_text(
                json.dumps(
                    {
                        "candidate_bytes": len(snapshot),
                        "workspace_bytes": archive_bytes,
                        "restored_signature_matches": True,
                    },
                    indent=2,
                )
            )
            videos = await w._export_videos(runtime, directory, "physics")
            assert len(videos) == 8, "Recording must respect its eight-clip workspace bound"
            moving = False
            for path in videos:
                metadata = json.loads((directory / path).with_suffix(".json").read_text())
                assert metadata["frames"] == len(metadata["sim_times"]) > 0
                assert (metadata["width"], metadata["height"], metadata["fps"]) == (1280, 720, 25.0)
                assert metadata["renderer"] == "filament"
                assert (directory / path).read_bytes()[4:8] == b"ftyp"
                source = w.VIDEOS + "/" + metadata["id"] + "/video.mp4"
                probe = await runtime.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-count_frames",
                        "-show_entries",
                        "stream=width,height,nb_read_frames",
                        "-of",
                        "json",
                        source,
                    ],
                    {},
                )
                assert probe.exit_code == 0, probe.stderr
                stream = json.loads(probe.stdout)["streams"][0]
                assert (stream["width"], stream["height"]) == (1280, 720)
                assert int(stream["nb_read_frames"]) == metadata["frames"]
                decoded = await runtime.run(["ffmpeg", "-v", "error", "-i", source, "-f", "framemd5", "-"], {})
                assert decoded.exit_code == 0, decoded.stderr
                hashes = {
                    line.rsplit(",", 1)[-1].strip() for line in decoded.stdout.splitlines() if not line.startswith("#")
                }
                moving |= len(hashes) > 1
            assert moving, "Decoded videos show no changing pixels"
        assert not owned(scope)
        print(
            "PASS: real MuJoCo, Panda actuation, two cameras, two scene topologies, numeric validation, six contact stress traces",
            flush=True,
        )
    finally:
        cleanup(scope)


def video_manifest_checks(directory):
    valid = json.loads((directory / "budget/architect-videos/record-00.json").read_text())
    for invalid in (
        {"id": "../../escape"},
        {"frames": 1501},
        {"renderer": "classic"},
        {"width": 512},
        {"frames": True},
        {"fps": float("inf")},
        {"fps": True},
        {"bytes": 8 * 1024 * 1024 + 1},
        {"frames": 2, "sim_times": [1.0, 0.5]},
        {"sim_times": []},
        {"extra": "untrusted"},
    ):
        try:
            w.VideoClip.model_validate({**valid, **invalid})
        except ValueError:
            pass
        else:
            raise AssertionError(f"Unsafe video metadata accepted: {invalid}")
    print("PASS: strict video metadata, paths, clocks and byte bounds", flush=True)


async def engine(directory):
    fixture = Path(__file__).resolve().parent / "fixtures/paddle_catch"
    scope = "workshop-engine-" + uuid.uuid4().hex
    os.environ["VF_RUN_ID"] = scope
    config = w.WorkshopConfig(request="Model-free family contract validation", foundation="mujoco")
    task = w._task(config, "Architect", "No model")
    try:
        async with provision_runtime(DockerConfig(image="python:3.12-slim", cpu=2, memory=3)) as runtime:
            runtime = runtime.with_env(task.runtime_env())
            trace = vf.Trace(
                task=TraceTask(type="WorkspaceTask", data=task.data), agent=AgentInfo(config=vf.AgentConfig())
            )
            await task.setup(trace, runtime)
            ready = trace.info["workshop_foundation"]
            assert ready["status"] == "engine_ready" and ready["foundation"] == "mujoco", ready
            assert ready["mujoco_version"] == "4.0.0" and ready["renderer"] == "filament", ready
            assert ready["task_physics_supplied"] is False and ready["qualified"] is False, ready
            empty = await runtime.run(["sh", "-c", f'test -z "$(ls -A {w.CANDIDATE})"'], {})
            assert empty.exit_code == 0, "Engine preparation supplied a task"
            for path in fixture.rglob("*"):
                if path.is_file():
                    await runtime.write(w.CANDIDATE + "/" + str(path.relative_to(fixture)), path.read_bytes())
            manifest = await w._candidate(runtime, "mujoco")
            assert manifest.module == "paddle_catch", manifest
            (directory / "engine.json").write_text(json.dumps(ready, indent=2))
            (directory / "engine.png").write_bytes(await runtime.read(w.WORKSPACE + "/foundation/engine.png"))
        print(
            "PASS: MuJoCo 4/Filament engine-only preparation and stepped family contract; no qualification", flush=True
        )
    finally:
        cleanup(scope)


async def main(include_physics, include_engine=False):
    directory = Path("outputs/kinetic-gym") / ("workshop-check-" + uuid.uuid4().hex[:10])
    directory.mkdir(parents=True)
    for case in (
        "budget",
        "boundary",
        "complete_boundary",
        "ready_checkpoint",
        "boundary_mutation",
        "boundary_money",
        "resume",
        "resume_workspace",
        "validation",
        "cancel",
        "money_cancel",
        "error",
        "inspector",
        "archive_error",
        "setup",
        "deadline",
        "video_error",
        "video_manifest_bound",
    ):
        await lifecycle(case, directory)
    video_manifest_checks(directory)
    if include_physics:
        await physics(directory)
    if include_engine:
        await engine(directory)
    print(f"Evidence: {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--physics", action="store_true", help="Also prepare and render the real CPU MuJoCo/Panda foundation."
    )
    parser.add_argument(
        "--engine", action="store_true", help="Also verify engine-only preparation and the family plugin contract."
    )
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(main(args.physics, args.engine), timeout=900))
