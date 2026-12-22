# AerialSim

**A simulation environment for training and evaluating vision-language agents on autonomous drone missions.**

AerialSim is built on [Cosys-AirSim](https://github.com/Cosys-Lab/Cosys-AirSim) and Unreal Engine 5.5. It provides a photorealistic urban park where agents use visual observations, spatial reasoning, planning, and flight controls to complete drone missions.

Agents navigate toward landing pads, identify obstacles, inspect locations, and respond to changes in the environment. Missions are evaluated using recorded flight trajectories and verifiable outcomes.

AerialSim supports two primary control modes: **AerialSim-Coding** and **AerialSim-Visual**. Both share the same simulator, scenario families, and trajectory-based evaluation framework.

## Environment modes

### AerialSim-Coding

In AerialSim-Coding, the agent writes a Python program to control the drone. It can execute practice flights, inspect simulator feedback, and revise its program before submitting a final solution.

The final program is executed in a fresh simulator instance and evaluated against the mission requirements.

This mode supports code generation, visual grounding, planning, and learning from simulator feedback.

### AerialSim-Visual

In AerialSim-Visual, the agent controls the drone one action at a time.

At each step, the agent receives a camera frame and selects its next flight action. The simulator executes the action and returns a new observation.

This mode supports closed-loop control, where the agent continuously updates its decisions based on visual feedback.

### Available environments

| Environment ID     | Description                                                               |
| ------------------ | ------------------------------------------------------------------------- |
| `aerialsim-coding` | Python flight programs with simulator feedback and revision               |
| `aerialsim-visual` | Interactive flight control using sequential visual observations           |
| `aerialsim-flight` | Original environment for basic navigation, hovering, and landing missions |

The original `aerialsim-flight` environment uses Python programs to complete predefined flight objectives. It remains available alongside the two visual scenario environments.

## Visual scenario families

AerialSim includes seven scenario families that evaluate different aspects of visual perception, spatial reasoning, planning, and control.

| Scenario            | Objective                                                                 | Capability evaluated                     |
| ------------------- | ------------------------------------------------------------------------- | ---------------------------------------- |
| `land_or_hold`      | Approach a landing pad and decide whether landing is safe.                | Visual decision-making                   |
| `find_pad`          | Locate a landing pad without being given its coordinates.                 | Visual grounding and exploration         |
| `obstacle_bypass`   | Identify and navigate through an unobstructed corridor.                   | Obstacle perception and route planning   |
| `alternate_pad`     | Choose a usable landing pad, or abort when neither is usable.             | Goal selection and replanning            |
| `patrol_inspection` | Carry a visual cue seen early in the route to a decision made at the end. | Visual memory and sequential planning    |
| `go_around`         | Respond to a timed route closure during flight.                           | Adaptive control and replanning          |
| `compound`          | Complete missions involving multiple conditions and possible outcomes.    | Multi-step reasoning and decision-making |

## The 36-mission suite

The seven families above are part of a suite of 36 missions. The suite adds two course families, `approach_check` and `patrol_route`, and five long missions: `multi_stop_delivery`, `two_trip`, `changed_orders`, `inspection_triage` and `search_recovery`.

| Role        | Missions | What it is                                                              |
| ----------- | -------- | ----------------------------------------------------------------------- |
| Seeing      | 25       | Something is hidden from the mission text and only the camera shows it. |
| Control     | 8        | One fixed answer is always right. It tests flying that answer.          |
| Flight goal | 3        | Nothing is hidden. A program flies to a target it is given.             |

The full list is `catalog.json` in the `suite` folder. It gives each mission's family, setting, role and guess rate. The guess rate is the share of a mission's scenes that one fixed answer passes, and a result means something only beside it.

Two tools read the list:

- `suite.py list` prints the missions, and `suite.py commands --mode commands` prints the command that flies each one.
- `suite_report.py` turns saved flights into a table with one row per mission.

Three models flew 448 test scenes turn by turn, one flight a scene. A flight passes or fails as a whole.

| Missions            | Flights | Qwen3.5-9B | Claude Haiku 4.5 | Claude Opus 5.5 |
| ------------------- | ------- | ---------- | ---------------- | --------------- |
| Land or hold        | 168     | 107        | 138              | 166             |
| Pass a wall         | 48      | 1          | 46               | 48              |
| Find the pad        | 24      | 0          | 5                | 24              |
| Six course missions | 148     | 32         | 97               | 148             |
| Five long missions  | 60      | 4          | 25               | 58              |
| All                 | 448     | 144        | 311              | 444             |

Landing every time passes 96 of the 168 land or hold flights. A scripted pilot that knows each answer passed 264 of 264 sample flights across every scene type and outcome.

## Flight evaluation

AerialSim records the drone's trajectory throughout each mission. The recorder samples flight state at 10 Hz, including position, velocity, altitude, collision state, and landing status.

Mission outcomes are evaluated against explicit success criteria.

Depending on the scenario, evaluation includes:

- **Mission completion:** Whether the agent achieved the required objective.
- **Flight safety:** Whether the drone avoided collisions.
- **Spatial accuracy:** Whether the drone reached the required position or landing area.
- **Route compliance:** Whether the flight satisfied checkpoints, corridors, and altitude constraints.
- **Decision correctness:** Whether the agent selected the appropriate action for the observed scene.

The visual evaluation framework also reports correct decisions separately from completed missions. This helps distinguish decision-making performance from execution failures.

### Program isolation

In AerialSim-Coding the agent's own box has no simulator. The environment flies practice programs in a separate simulator box and returns what it recorded.

Inside that box the program runs as its own user and reaches the simulator through a proxy that passes only the calls the drone API makes. Calls that would move the drone by hand, reset the world, or change it are refused, and each call is forwarded on its own so a forbidden call cannot ride behind an allowed one. That user is also blocked from the simulator port, and grading refuses to score when the block is not in place; docker practice runs turn that check off with `strict_port` false.

The program gets only a reviewed list of Python builtins. Scene textures, the simulator's logs and the flight's own records are closed to that user. The simulator box's network is closed once the simulator is up, and the agent's box reaches only the model.

These were checked from the program user's side on Prime H100 sandboxes on 2026-12-19. They were not checked on a docker runtime.

### Reproducibility and validation

Scenarios are generated from predefined seeds, allowing missions to be reproduced across training and evaluation runs.

The environment includes scripted reference pilots and control policies to validate scenario reachability and grading behavior. Held-out evaluation splits are available for testing generalization.

## Drone API

AerialSim-Coding and the original flight environment provide a Python interface for controlling the simulated drone.

```python
from aerialsim_flight.drone import connect

drone = connect()

# Take off to 8 meters
drone.takeoff(height=8)

# Navigate to a position
drone.goto(20, -5, -8, speed=3)

# Observe the environment
frame = drone.camera()

# Inspect the current flight state
state = drone.state()

# Land
drone.land()

# Retrieve the flight result
result = drone.result()
```

The API also supports velocity control, attitude control, angular rates, waypoint navigation, hovering, and camera orientation.

Positions use North-East-Down (NED) coordinates. Flight commands execute synchronously.

## Getting started

Run a basic flight evaluation:

```bash
uv run vf-run aerialsim-flight -n 3 -r 1 --max-concurrent 1
```

The default card is `H100_80GB`, which is what a Prime sandbox is asked for. Prime GPU sandboxes are asked for as spot ones; set `AERIALSIM_PRIME_SPOT=0` for on-demand. On a docker runtime pass a count instead, `--env.taskset.gpu 1`, since docker refuses a card name the machine does not carry. In `aerialsim-coding` the agent's own shell box runs where the simulator does, a Prime sandbox on a Prime run and a local container on a docker run, unless `coder.runtime` is set.

The environment starts the simulator, initializes the drone, and executes the selected missions.

AerialSim currently supports one active drone per simulator instance. Use `--max-concurrent 1` when running evaluations.

To select a visual scenario family, use:

```bash
--env.taskset.family obstacle_bypass
```

For held-out evaluation scenarios:

```bash
--env.taskset.split evaluation
```

## Sandbox image

AerialSim uses a container image containing the Cosys-AirSim City Park build, Python dependencies, and drone control interface.

```text
prime/nahidalam/aerialsim-city-park:v4
```

At startup, the container installs the NVIDIA userspace components matching the host driver and launches the simulator in headless mode.

Build scripts are located in `scripts/aerialsim_flight/`.

### Simulator scene

The City Park scene is distributed through the public Hugging Face dataset `nahidalam/aerialsim-scenes`. Building the image does not require a Hugging Face access token.

The build uses a pinned dataset revision and verifies the downloaded archive using SHA-256.

The archive is a packaged Unreal Engine 5.5 build with the Cosys-AirSim plugin. Its park scene is [City Park Environment Collection LITE](https://www.fab.com/listings/e08aa2af-ade4-4b57-9a5d-06ffd6fe0916) from Fab, used under the [Fab Standard License](https://www.fab.com/eula). The listing allows usage with AI. The build holds no editable project files, and the scene's assets may not be taken out of it and shared on their own. The engine runtime is under the [Unreal Engine EULA](https://www.unrealengine.com/eula) and Cosys-AirSim under the MIT license in its repository. The dataset card states the same terms.

| Field            | Value                                                              |
| ---------------- | ------------------------------------------------------------------ |
| Dataset revision | `f474f85f3d1b367965ebc77b9b3fa2f88b6f92b0`                         |
| Archive          | `CityParkLite_Linux.tar.gz`                                        |
| Archive size     | 1,372,278,892 bytes                                                |
| SHA-256          | `e84669d338303c180dd3777adb108406248a9f0a774eb102ff3b066a3c1a1772` |

The `build_image.sh` script downloads the specified revision, validates the checksum, and builds the simulator image. A checksum mismatch causes the build to fail.

### Image registry metadata

The following metadata identifies the published image used for the environment.

| Field      | Value                                                                       |
| ---------- | --------------------------------------------------------------------------- |
| Image ID   | `ov1vu1inu0nnnjmupzwgvz5f`                                                  |
| Image path | `cmowyasi8001x12c336jqujs6/tyubizbabbzxkqkfxks5vhb3/linux-amd64/rootfs-cas` |
| Image size | 3,456,186,777 bytes                                                         |
| Published  | 2026-12-19 18:48:30 UTC                                                     |

These values are also recorded in `aerialsim_flight/taskset.py`.

The registry metadata identifies the published image entry. The image tag is mutable and the registry identifiers have not been verified as content hashes. The pinned scene revision and archive checksum provide reproducibility for the simulator scene used during the build.

### Compute requirements

The default task configuration uses:

- 1 NVIDIA H100 80 GB GPU on Prime, as a spot sandbox
- 8 CPUs
- 16 GB system memory

The checks for this release used 16 CPUs for the simulator box on Prime. The A100 is too slow to fly.

The taskset image can be overridden using `--env.taskset.image <ref>`.

## Research applications

AerialSim supports research on:

- Vision-language models for autonomous control
- Reinforcement learning with verifiable mission outcomes
- Visual grounding and spatial reasoning
- Closed-loop planning and decision-making
- Code generation with simulator feedback
- Counterfactual evaluation and failure diagnosis

The environment provides reproducible scenarios, multiple control modes, and trajectory-based verification for evaluating autonomous agents.
