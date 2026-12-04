"""kick(x, y): walk next to (x, y) and kick it (a door, a monster, a box)."""

from netplay.nethack_agent import skills


def main(game, x, y):
    return game.run_netplay(skills.kick, x=int(x), y=int(y))
