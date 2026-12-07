"""Training-only partial credit for conveyor_sort; the benchmark verdict never reads it.

Each of the two selected objects earns the best it reached during the episode: the gripper getting close (0.1),
the object rising off the belt while the gripper is at it (0.4) and the object resting in its bin (0.5).
"""

import numpy as np

REACH_M = 0.30  # gripper-to-object distance at which reaching starts to count
LIFT_M = 0.08  # rise above the belt that counts as a full lift
WEIGHTS = np.array([0.1, 0.4, 0.5])


def progress(episode, memory):
    best = memory.setdefault("best", np.zeros((2, 3)))
    rest = memory.setdefault("rest", episode._object_positions()[:, 2])
    tcp = episode.servo.tcp(episode.data)
    for row, (index, tag) in enumerate(((episode.t0, episode.bin0), (episode.t1, episode.bin1))):
        position = episode.data.xpos[episode.obj_bids[index]]
        distance = float(np.linalg.norm(position - tcp))
        held = distance < 0.08
        now = (
            1 - distance / REACH_M,
            (position[2] - rest[index]) / LIFT_M if held else 0.0,
            float(episode._in_bin(index, tag)),
        )
        best[row] = np.maximum(best[row], np.clip(now, 0, 1))
    return float((best @ WEIGHTS).mean())
