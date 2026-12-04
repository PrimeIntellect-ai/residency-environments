"""The skill worker's runtime: what a skill's code runs on, in its own sealed process.

It ships in the game image, outside the agent's skill files: the frame protocol
(`wire`), the `game` object skills receive (`game`), the NetPlay runner the
seeded skills use (`netcore`), and the process entry (`worker`). It never sees
the engine; the game process (`nethack_toolset.skillhost`) steps it.
"""
