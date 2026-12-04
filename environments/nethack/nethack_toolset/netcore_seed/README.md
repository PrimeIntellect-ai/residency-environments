# Skills

A skill is a Python function that plays NetHack through a `game` object. The
`run` tool runs one, next to the game, and shows you what it returned, then
anything it printed, then the game as it stands afterwards:

    run(file="explore_level.py")                         # function defaults to "main"
    run(file="move_to.py", args={"x": 40, "y": 10})
    run(file="my_skills.py", function="go", args={"n": 3})

`file` is relative to /workspace/skills, and `run` uses the files as they are at
that moment: an edit takes effect on the next run. If the function raises, you
see its traceback.

## The `game` object

- `game.state` is what you see now. It is read-only; every key gives a new one.
  - `status`: dict with hp, max_hp, dlvl (= depth, the Dlvl on the status line),
    turn, xl, exp, gold, ac, pos (x, y), energy, max_energy, hunger, str, dex,
    con, int, wis, cha.
  - `chars`, `colors`, `glyphs`: the map as numpy arrays, 21 rows by 79 columns,
    indexed `[y, x]`. An object's glyph only tells its class (boulders excepted).
  - `message`, `tty` (the 24 lines of the screen), `cursor` (row, column).
  - `yn`, `getline`, `more`: which kind of prompt is waiting for a key.
  - `inventory`: list of (letter, description).
  - `monsters`: list of `{"x", "y", "char", "peaceful", "text"}` for the monsters on
    the map. `text` is the game's description of that square from when it was
    last drawn, kept when it reads as being about the monster (it names the
    species, says peaceful or tame, or is a proper name), else None. It can still
    describe something else there, such as "a newt corpse" under a newt.
  - `terminated`: the game has ended.
  - `obs`: the same arrays as a dict under NLE's names, which is what NetPlay reads.
- `game.act(keys)` presses one key or a sequence, written as for press_key
  (`"s"`, `"E-Elbereth<ENTER>"`, `"<ESC>"`), or as int key codes; it returns the
  new `game.state`.
- `game.agent` is NetPlay's `NetHackAgent`, bound to this game. Its memory of
  the levels it has seen carries over from one run to the next, except that the
  skills here, run as they are, use the memory as they last left it: what your
  own code changes in `game.agent` does not reach them, and once one of them
  uses the memory again, your code's next run starts from theirs.
- `game.run_netplay(skill, **kwargs)` runs a NetPlay skill such as
  `netplay.nethack_agent.skills.explore_level` the way the skills here do: it
  stops early if HP drops sharply, a hostile monster comes near, or food you
  carry is about to spoil, and returns its report.

Map coordinates are (x, y): column x from 0 to 78, row y from 0 to 20, as in
`game.state.status["pos"]`.

## The skills here

`python3 catalog.py` lists them. Each `<name>.py` has a `main(game, ...)` and is
built on NetCore, the NetPlay library in `netplay/`:

- `netplay/nethack_agent/skills.py`: the skills themselves.
- `netplay/nethack_agent/agent.py`: the agent, and when a skill is interrupted.
- `netplay/nethack_agent/tracking.py`: what the agent remembers about each level.
- `netplay/nethack_agent/pathfinding.py`: how it finds its way.

`observe.py` shows the full map, with what is next to you and the monsters
in view, in the game state after it runs. The map comes from the game when the
file runs as it is here (see its docstring); your own code sees the map in
`game.state`.

## Adding a skill

Write a function whose first argument is `game`, in a new file or an existing
one, then run it. For example, `rest_until_healed.py`:

    def main(game, turns=20):
        for _ in range(turns):
            status = game.state.status
            hostile = [m for m in game.state.monsters if not m["peaceful"]]
            if status["hp"] >= status["max_hp"] or hostile:
                break
            game.act("s")
        status = game.state.status
        return f"HP {status['hp']}/{status['max_hp']}"

and `run(file="rest_until_healed.py")`. Skill files can import each other, the
`netplay` package and numpy. numpy and `nle` (the tables NetPlay reads) are
importable only inside a skill run through `run`, not from the bash tool's
`python3`. Add new skills to `catalog.py` so you can find them again.
