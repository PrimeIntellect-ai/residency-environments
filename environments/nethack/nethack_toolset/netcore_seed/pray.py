"""pray(): pray to the gods for help."""

from netplay.nethack_agent import skills


def main(game):
    return game.run_netplay(skills.pray)
