"""apply(item_letter=None): apply (use) a tool; with item_letter, the item with that inventory letter."""

from netplay.nethack_agent import skills


def main(game, item_letter=None):
    if item_letter is None:
        return game.run_netplay(skills.apply)
    return game.run_netplay(skills.apply, item_letter=str(item_letter))
