"""The skills in this directory, with an example of running each one.

    python3 catalog.py

prints them. When you add a skill, add it here too.
"""

#: name -> (file, function, example args, what it does)
SKILLS = {
    "explore_level": ("explore_level.py", "main", {}, "Explore the level: new rooms, hidden doors and corridors."),
    "move_to": ("move_to.py", "main", {"x": 40, "y": 10}, "Walk to the map position (x, y)."),
    "melee_attack": ("melee_attack.py", "main", {"x": 41, "y": 10}, "Fight the monster at (x, y) until it dies."),
    "kick": ("kick.py", "main", {"x": 41, "y": 10}, "Walk next to (x, y) and kick it."),
    "press_key": ("press_key.py", "main", {"key": "i"}, "Type keys as on the keyboard, e.g. 'E-Elbereth<ENTER>'."),
    "apply": ("apply.py", "main", {"item_letter": "f"}, "Apply (use) a tool from your inventory."),
    "rest": ("rest.py", "main", {"count": 5}, "Rest for `count` moves, or until something happens."),
    "pray": ("pray.py", "main", {}, "Pray to the gods for help."),
    "search": ("search.py", "main", {"times": 5}, "Search around you for hidden passages and traps."),
    "observe": ("observe.py", "main", {}, "Show the full map in the game state after the run."),
}

if __name__ == "__main__":
    for name, (file, function, example, about) in SKILLS.items():
        print(f"{name:14} run(file={file!r}, function={function!r}, args={example})\n{'':14} {about}")
