"""melee_attack(x, y): pursue the monster at (x, y) and attack it in melee until it is dead."""

from netplay.nethack_agent import skills


def main(game, x, y):
    return game.run_netplay(skills.melee_attack, x=int(x), y=int(y))
