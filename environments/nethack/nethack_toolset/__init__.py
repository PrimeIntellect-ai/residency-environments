"""NetHack's game server, split across the boundary the agent cannot cross.

`toolset` is the per-rollout MCP tool server the agent plays through; it runs
outside the agent's box. `game` is the live game it drives, run in the game's
own box from the image built in scripts/nethack, which carries a copy of this
package. Nothing is imported here, so the game box needs only `game`'s imports.
"""
