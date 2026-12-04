"""move_to(x, y): move to the map position (x, y) using pathfinding."""

from netplay.nethack_agent import skills


def main(game, x, y):
    return game.run_netplay(skills.move_to, x=int(x), y=int(y))
