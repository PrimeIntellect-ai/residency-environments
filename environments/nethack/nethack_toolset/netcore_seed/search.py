"""search(times=1): search the squares around you for hidden passages and traps.

Hidden passages typically need 5-10 searches from the same square to show up.
Searches `times` times (1-20), stopping if the game ends.
"""


def main(game, times=1):
    try:
        n = int(times)
    except (TypeError, ValueError):
        n = 1
    n = max(1, min(20, n))
    for _ in range(n):
        state = game.act("s")
        if state.terminated or state.truncated:
            break
    return f"Searched x{n}." if n > 1 else "Searched."
