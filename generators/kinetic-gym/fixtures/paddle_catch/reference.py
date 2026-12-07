import math

import numpy as np

FOCAL = 60 / math.tan(math.radians(22.5))
target = None


def act(obs):
    global target
    image = obs["images"].get("front")
    if image is not None:
        red = (image[..., 0] > 150) & (image[..., 1] < 80) & (image[..., 2] < 80)
        if red.sum() >= 3:
            column = np.nonzero(red)[1].mean()
            target = (column - 79.5) / FOCAL * 2.2
    return None if target is None else [target]
