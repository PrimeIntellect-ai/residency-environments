# Kinetic Gym

Coding agents write their own control programs from RGB cameras and robot sensors while MuJoCo keeps running in real time. The trusted simulator verdict is the binary reward: 1 for success, 0 for failure. No perception modules, motion skills, controllers or reference policies are supplied.

Task families are built by agents in Workshop (Architect, Adversary, Inspector) and accepted level by level by a model-free owner gate. Evaluation and training use a frozen candidate whose digest matches its gate report.

![Kinetic Gym architecture](assets/kinetic-gym-workshop-architecture.png)

## Install and evaluate

Run commands from this repository's root. Python 3.12+ and a Prime account with sandbox and inference access are required for live runs. Both the environment and generator need `verifiers>=0.4.1,<0.5`. Evaluations run with [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)'s `eval`, which brings a newer verifiers; a CPU-only install is enough:

```sh
git clone https://github.com/PrimeIntellect-ai/prime-rl && (cd prime-rl && git submodule update --init && uv sync)
uv pip install --python prime-rl/.venv/bin/python --no-deps -e ./environments/kinetic-gym
uv run --no-sync --project prime-rl eval @ configs/kinetic-gym/eval.toml -m <model> --run.name <name> --dry-run
```

[`eval.toml`](../../configs/kinetic-gym/eval.toml) runs pass@5 over the published release, with three rehearsals. The five families live on Hugging Face ([`semioz/kinetic-gym-tasks`](https://huggingface.co/datasets/semioz/kinetic-gym-tasks)), one folder per family under `families/`, with `release.json` mapping each of the 40 levels to the code that serves it. `env.taskset.release = { revision = "<commit>" }` downloads that dataset commit, checks every family's digest and loads every level, so nothing local is needed; a branch or tag is rejected, so results always name the code they ran on. A config that names no task source loads the published release (`REVISION` in `kinetic_gym/release.py`), so the environment also runs from its id alone. Each task is one (family, level, seed) episode on held-out seeds. Solver sandboxes have no network egress beyond the framework's own traffic, so solvers can't fetch their own family or install packages. The published GPT-6.1 Sol, DeepSeek V4.1 Flash and Gemini Neon results were measured with only Hugging Face and GitHub blocked (no episode tried to fetch family code; the egress used was mostly installing scipy), and with a prompt that also recommended writing solution.py and looking at a camera frame before starting. For families still in development, `families` lists gate outputs under `candidates/`, each a directory with `candidate/` and `qualification.json`, and loads every qualified level of each (`gated_only = false` loads every declared level). A single gate output can be given as `candidate` and `qualification` instead, with `levels` to narrow it; its digest must match the one the gate qualified. `--select.limit` and `--select.include.ids` run a subset; live runs are billable.

Only gate-qualified levels load by default; `--env.taskset.unqualified-levels '[2, 7]'` loads gate-rejected levels instead, for a separately reported run. `env.taskset.budget` sets the solver's turns, tokens, minutes and optionally `usd` of model spend. The prompt states it, every tool result ends with a `[budget]` line showing what is used, and the session stops (`budget_exhausted`) before the model call that would exceed it. The agent's `max_turns`, `max_total_tokens` and rollout timeout stay as outer caps at least as large. For RL, `budget_min_fraction` below 1 scales each task's budget by a fraction drawn from its id, so every rollout of a task shares one budget while the run covers many.

Each episode runs on its own Prime VM. The simulator, hidden parameters and admin token are root-only; the agent runs as the unprivileged `solver` user and reaches the robot API over loopback, so realtime control keeps millisecond latency. Verifiers 0.4.1 places Compose services on separate VMs with ~195 ms round trips, which rules out 20 Hz control.

## Independent pass@k reports

Summarize a saved prime-rl or `vf-run` evaluation without starting agents or simulators; results are split by family and level:

```sh
uv run --no-sync --project prime-rl kinetic-eval-report outputs/kinetic-gym/eval/<name> --k 1 5
```

Every episode logs the actions its physics loop applied, so chosen episodes can be recorded afterwards. The replay runs the same seed and actions in stepped time on one Prime VM, writes a 1280x720 video and reports whether its verdict matches the realtime one:

```sh
uv run --no-sync python scripts/kinetic-gym/replay.py outputs/kinetic-gym/eval/<run-directory> <task-id> [<task-id> ...]
```

With n complete attempts and c native successes, the per-instance estimator is `1 - C(n-c, k) / C(n, k)`; the headline and the per-family and per-level breakdowns are instance-weighted means. Episode retries are allowed only for `ProviderError` and `SandboxError`, which end an episode before it is scored; other agent, episode and verifier retries must be disabled. Provider errors, other error types, budget exhaustion and missing rollouts are reported separately; if any instance lacks its planned valid verdicts, aggregates are `null` and the CLI exits 1. Native verdicts must match binary rewards; duplicate episodes or traces, excess attempts, mixed runs and development traces are rejected.

## Observation and scoring boundary

The agent receives `robot.py` (`spec()`, `state()`, `image(camera)`, `act(action)`, `start()`) and `run_controller.py`, which calls its `act(obs)` every control period. Before `start()` the scene is frozen; afterwards physics runs whether or not the agent acts, and there is exactly one scored episode. With `rehearsals = N` (up to 5), the agent may first run `python run_controller.py solution.py --rehearse` up to N times: each rehearsal plays another train seed of the same level and prints its verdict, never the hidden parameters. Results with and without rehearsals are reported separately. If the session ends before the scored episode starts, the owner runs the agent's last `solution.py` once as the `solver` user (the `auto_started` metric records it); without one the episode scores zero. The agent never receives simulator files, hidden parameters, reference solutions or administrative credentials. Overruns and contract faults are infrastructure errors, never native failures. Physics catches up after a late tick, so a single tick may finish up to 0.5 s late: Prime VMs pause for up to ~0.1 s at random, several sandboxes at once. Physics that stays behind real time for more than 0.5 s is an overrun.

## Sandbox image

The simulator, the owner gate and each evaluation episode run `prime/semih/kinetic-gym.x86.workshop-sim:v4`, a public build of [`scripts/kinetic-gym/images/workshop-sim`](../../scripts/kinetic-gym/images/workshop-sim/Dockerfile) (MuJoCo 4, Filament with CPU Mesa/Xvfb, ffmpeg and Docker for the gate's solver container). It is the default for `env.taskset.image`, `kinetic-qualify --image` and Workshop's `sim_image`.

A tag can be repushed over different content, so the registry row that produced reported results is recorded here and as `SIM_IMAGE_*` in `kinetic_gym/qualify.py`, from `prime images list --search workshop-sim`:

| field         | value                                                                       |
| ------------- | --------------------------------------------------------------------------- |
| id            | `mmd8oh5h41smjfeubd7z9e3f`                                                  |
| fullImagePath | `cmdvs1jhv002q4abyu4k3abdb/we9o8cp63hogtsva9lo4uzr2/linux-amd64/rootfs-cas` |
| sizeBytes     | 513,968,266                                                                 |
| pushedAt      | 2026-11-09T18:12:11Z                                                        |

Neither the id nor the path is known to be a content hash; they identify this registry row. The image is in a personal namespace because the author has no Prime team yet; it moves to a team namespace once one is available.

## Workshop: experimental task generation

Workshop is a separate generation workflow under [`generators/kinetic-gym/`](../../generators/kinetic-gym/), not part of the taskset wheel. Install both local packages from the repository root:

```sh
uv pip install -e ./environments/kinetic-gym -e ./generators/kinetic-gym
uv run --no-sync kinetic-workshop @ configs/kinetic-gym/workshop.toml
```

The default is plan-only: it prints the request, model, roles, runtime and budgets without provisioning containers or making model calls. [`workshop.toml`](../../configs/kinetic-gym/workshop.toml) retains the Panda pilot; the family configs ([conveyor](../../configs/kinetic-gym/workshop-conveyor.toml), [pinball](../../configs/kinetic-gym/workshop-pinball.toml), [marble maze](../../configs/kinetic-gym/workshop-marble-maze.toml), [humanoid step-catch](../../configs/kinetic-gym/workshop-humanoid-step-catch.toml) and [swinging crane hook](../../configs/kinetic-gym/workshop-swinging-crane-hook.toml)) select the engine-only family workflow. Adding `--execute` starts billable inference and one CPU Prime sandbox per role on the workshop-sim image (`agent.runtime.type = "docker"` keeps the local option). For `foundation = "mujoco"`, it also runs an owner qualification gate on billable Prime VMs using `sim_image` (the recorded image by default). Creator/reviewer workspaces cannot launch cloud/GPU jobs or nested containers. The coordinator's owner gate is a separate authorized deployment; model spending limits do not cap its VM charges. Training clients and automatic infrastructure retries are rejected. `roles.architect`, `roles.adversary` and `roles.inspector` can override the model, sampling and harness per role. Claude roles use `dialect = "anthropic_messages"`: Workshop proxies model calls, and only that dialect sends prompt-cache markers, which cuts their repeated context to cache-read prices. `robots` supplies prepared Menagerie robots (assets and scene recipe only) to engine-only runs: `franka_emika_panda`, and `unitree_g1` with an added head camera, which stands on its own position servos at its stand keyframe. Contact stiffness is per robot: the Panda keeps a stiff profile, the G1 uses Menagerie's contacts.

The crane request mirrors the [HF proposal catalog at `2e2a5c8`](https://huggingface.co/datasets/semioz/kinetic-gym-tasks/tree/2e2a5c88d61f4489114aa862deda1b0d58270b9f). Robot preparation and execution budgets are local profiles, not qualification evidence.

With `foundation = "mujoco"`, the Architect writes a small family plugin rather than a taskset, server or actor SDK: `SPEC`, `sample(level, seed)`, `instruction(params)` and `Episode(params)` with `apply`, `advance`, `sensors` and `verdict`. Levels are parameter ranges over one mechanism, robot and action/observation interface. Only implemented levels enter `SPEC`. Kinetic Gym supplies the clock, action bounds, cameras, controller runner, protected verdict channel and owner gate through the environment package; generation orchestration remains in `kinetic_gym_workshop`.

The family pipeline is **Architect → Adversary → owner gate → Inspector → bounded repair**. Adversary writes camera-free policies in a fresh workspace. The owner gate runs the camera-based reference and the null/Adversary policies on the same qualification seeds, by default 20 per level. Reference success must be at least 90%, each blind policy at most 5%; duplicate fingerprints, leaks and physics/clock faults reject qualification. The simulator runs on a Prime VM and the solver in a Docker container on that VM, with separate filesystems and PID namespaces and only the robot API shared. This avoids the inter-VM latency of separate Prime services. The solver cannot obtain owner verdicts through the actor token.

The Inspector receives the gate report and an immutable candidate snapshot. It checks physics, evidence and task semantics that the gate cannot establish. Passing checks require evidence files; changing the candidate invalidates the review. The Panda foundation retains the earlier Architect/Inspector task-package workflow.

Engine-only preparation provides MuJoCo 4.0.0, Filament, a generic gravity/render probe and the shared family development runner, but no robot, task mechanism, reward or successful controller. The Architect chooses task-specific mechanics and assets and verifies them through physical probes. For `foundation = "panda"`, Workshop instead prepares MuJoCo 4.0.0 with `mujoco-core[rendering]` and `mujoco-studio`, CPU Mesa software OpenGL under an owned Xvfb display, and a pinned MuJoCo Menagerie Panda with full visual meshes and PBR lighting. Filament shader resources are registered before context creation. Both robot cameras and recordings use Filament, with no silent classic-renderer fallback; public camera resolutions remain 256 and 1024. Original collision geometry, inertias and actuator limits are preserved. It supplies no perception or task-solving controller. The Architect must build the task-specific scene, instances, completion checks and native v1 package, and include the foundation/assets and their license. The numerical contact profile uses MuJoCo's `implicit` integrator, 0.125 ms physics substeps and a 0.25 ms contact time constant; the default control step remains 20 ms, with unchanged native actuator bounds/forces, geometry and inertias. Numerical instability, engine errors and unexpected simulation-clock changes permanently invalidate that simulation; callers cannot continue stepping or obtain healthy observations after failure. Foundation health is not task-solvability evidence; the rendering and physics are not engineering-calibrated.

Artifacts go to a unique directory under `outputs/kinetic-gym/workshop/`: structured status, research, candidate/reviewer archives, Adversary policies, owner gate reports, manifest and development traces. `budget_usd` enables shared model-cost supervision across roles and verified continuations; `spent_usd` carries earlier known spending. It is an application-side boundary stop, not a provider billing cap. Unknown completed-call costs stop further inference. `resume_from` restores a matching request/model/foundation checkpoint without restarting completed research; checkpoints must already use MuJoCo 4/Filament. Failures and cancellations retain bounded partial-workspace archives even when native finalization is skipped. Archive failures are reported without replacing the original failure, and native immutable runtime bindings keep execution views separate from backend ownership. Archives contain untrusted generated code; do not extract them into the repository or install candidate packages on the host without review. A restored candidate is checked once the session has prepared the foundation, and the result goes to `resume-check.json`; when it passes, the Architect is skipped. At a Prime Agent turn boundary the phase reopens in a fresh session, bounded by budget and time. A call rejected before billing (for example HTTP 429) does not count as an unknown cost.

The Panda foundation automatically records owner-side `agentview` during stepping and exports MP4s separately under `architect-videos/` or `inspector-N-videos/`. The owner gate also records one 1280x720 reference video per level. Videos are 1280×720 at at most 25 FPS (25 FPS at the default 20 ms control step), with renderer/version/scene hashes, simulation timestamps, truncation and latched simulation-error metadata. Recording is bounded to eight clips per workspace, 1500 frames and 128 MiB of high-quality JPEG frames per clip; encoded exports are limited to 8 MiB per clip and 32 MiB per role. Recording frames are not extra solver observations. Video export failures do not replace an original run failure or prevent workspace export. Workspace/candidate archive bounds are 128 MiB to retain full meshes; inspection evidence remains bounded to 32 MiB. Software rendering is not a real-time guarantee. Saved candidates are not automatically upgraded or qualified.

### Running on Prime

`kinetic-remote` runs any command on a Prime coordinator VM, so nothing depends on the launching machine staying up:

```sh
uv run --no-sync kinetic-remote run conveyor -- python generators/kinetic-gym/drive.py configs/kinetic-gym/workshop-conveyor.toml
uv run --no-sync kinetic-remote status conveyor
uv run --no-sync kinetic-remote fetch conveyor outputs/kinetic-gym/workshop-conveyor
```

It uploads Kinetic Gym's slice of this checkout, installs both packages and runs the command in the background. Each run has its own Prime volume for `outputs/`, published every 10 minutes and before the coordinator deletes itself; `fetch` reads it after the VM is gone. `generators/kinetic-gym/drive.py` resumes a build from its Architect workspace when the 4 h run deadline expires, carrying spend so `budget_usd` caps the whole build. Commands are billable. `stop` deletes the coordinator but not sandboxes it started; they end at their own idle timeout.

Run the generator's model-free native lifecycle and CPU physics validation separately:

```sh
uv run --no-sync python generators/kinetic-gym/validate.py --physics --engine
```

This command starts disposable local CPU Docker containers, exercises 18 failure/cleanup/continuation paths and checks real MuJoCo/Panda actuation, both cameras at 256/1024, two scene topologies, strict video metadata and eight decoded Filament MP4s. `--engine` also verifies engine-only preparation and runs the small fixture family through the stepped plugin contract; the fixture is validation data and is not supplied to generation agents. It also verifies full-asset snapshot/restore signatures and archive bounds, rejects oversized numeric actions and checks six seeded legal-control stress traces for at most 1 mm penetration at every physics substep. Four integrity checks cover unchanged physical parameters with visual meshes, explicit renderer failure, a rapidly spinning free body and permanent failure after numerical warnings, clock resets or engine errors. It makes no model calls and does not validate a generated task.

An engine-only run sets `qualified=true` only when both the owner gate and Inspector pass; Panda runs remain unqualified. The gate can also be run separately with `kinetic-qualify --candidate PATH`, with optional `--adversary PATH`, `--levels` and `--videos-only`; results are saved level by level. This rents Prime VMs and needs separate approval. The image recipe is under [`scripts/kinetic-gym/images/workshop-sim`](../../scripts/kinetic-gym/images/workshop-sim). No generated family is automatically published, installed on the host or used for training.

Fingerprints include sampled parameters, so different hashes alone do not prove physically different initial states. Generation traces are not solver training trajectories. This port does not establish successful generation or qualification of a real task, and Docker isolation is not a hardened multi-tenant security guarantee.

## Validation scope

Qualification is sampled validation, not proof of physical fidelity or freedom from exploits. No RL gain has been demonstrated. Local package, lifecycle and dry-run checks do not establish a live rollout or training compatibility.
