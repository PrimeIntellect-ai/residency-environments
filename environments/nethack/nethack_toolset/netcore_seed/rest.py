"""rest(count=None): rest `count` moves (5 if not given), doing nothing, or until something happens."""

from netplay.nethack_agent import skills


def main(game, count=None):
    if count is None:
        return game.run_netplay(skills.rest)
    return game.run_netplay(skills.rest, count=int(count))
