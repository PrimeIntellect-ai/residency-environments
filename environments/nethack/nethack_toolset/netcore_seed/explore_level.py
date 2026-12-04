"""explore_level(): explore the current level to find new rooms, as well as hidden doors and corridors."""

from netplay.nethack_agent import skills


def main(game):
    return game.run_netplay(skills.explore_level)
