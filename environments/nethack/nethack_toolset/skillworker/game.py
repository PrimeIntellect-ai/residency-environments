"""The `game` object a skill receives: what the player sees, and the keyboard.

Skill code never touches the engine. Every key goes to the game process, which
steps the engine, records the key, and answers with what the player sees next.
"""

from __future__ import annotations

import pickle
import re
import zlib

from .wire import arrays_of, blob_of


class RunEnded(BaseException):
    """The game process ended this run: no key goes through after it. Not an Exception,
    so code that catches every Exception (NetPlay's skills do) lets it pass."""


_NAMED_KEYS = {"esc": 27, "enter": 13, "space": 32, "tab": 9, "backspace": 8, "lt": ord("<"), "gt": ord(">")}


def parse_keys(keys) -> list[int]:
    """Key codes for `keys`: an int, a list of keys, or a string as press_key reads it.

    A single character is that key; ESC, ENTER, SPACE, TAB or BACKSPACE alone is
    that key; in a longer string every character is one key, and <ESC> <ENTER>
    <SPACE> <TAB> <BACKSPACE> <LT> <GT> <C-x> are special keys.
    """
    if isinstance(keys, bool):
        raise TypeError("a key is a string or an int")
    if isinstance(keys, int):
        if not 0 <= keys <= 255:
            raise ValueError(f"{keys} is not a key code (0-255)")
        return [keys]
    if isinstance(keys, (list, tuple)):
        return [code for key in keys for code in parse_keys(key)]
    if not isinstance(keys, str) or not keys:
        raise ValueError("no key given")
    if len(keys) == 1:
        return [_char_code(keys)]
    if keys.strip().lower() in ("esc", "enter", "space", "tab", "backspace"):
        return [_NAMED_KEYS[keys.strip().lower()]]
    codes, i = [], 0
    while i < len(keys):
        match = re.match(r"<([A-Za-z][A-Za-z0-9_-]*|[Cc]-.)>", keys[i:]) if keys[i] == "<" else None
        if match is None:
            codes.append(_char_code(keys[i]))
            i += 1
            continue
        name = match.group(1).lower()
        if name.startswith("c-") and len(name) == 3 and "a" <= name[2] <= "z":
            codes.append(ord(name[2]) & 0x1F)
        elif name in _NAMED_KEYS:
            codes.append(_NAMED_KEYS[name])
        else:
            raise ValueError(f"unknown special key <{match.group(1)}>")
        i += match.end()
    return codes


def _char_code(char: str) -> int:
    code = ord(char)
    if not (32 <= code < 127 or code in (8, 9, 10, 13, 27)):
        raise ValueError(f"{char!r} is not a key")
    return code


def _text(row) -> str:
    return bytes(row).split(b"\0", 1)[0].decode("latin-1")


class GameState:
    """What the player sees after the last key. Read-only; `game.act` returns the next one.

    `obs` holds the same arrays NetPlay reads (NLE names): glyphs, chars, colors,
    blstats, message, inv_strs, inv_letters, tty_chars, tty_colors, tty_cursor,
    misc. Glyphs of objects show only the object's class (boulders excepted).
    """

    def __init__(self, header: dict, arrays: dict) -> None:
        self.obs = arrays
        self.terminated = bool(header.get("terminated"))
        self.truncated = bool(header.get("truncated"))
        #: Monsters on the map other than you: {"x", "y", "char", "peaceful", "text"}, `text`
        #: being the game's description of the square from when it was last drawn, when it
        #: reads as being about the monster (as NetPlay reads it), else None.
        self.monsters = [dict(m) for m in header.get("monsters", ())]
        #: Carried corpses about to spoil, as text (empty when there are none).
        self.spoiling = list(header.get("spoiling", ()))

    @property
    def blstats(self):
        return self.obs["blstats"]

    @property
    def status(self) -> dict:
        b = [int(v) for v in self.obs["blstats"]]
        return {
            "hp": b[10],
            "max_hp": b[11],
            "dlvl": b[12],
            "depth": b[12],
            "turn": b[20],
            "xl": b[18],
            "exp": b[19],
            "gold": b[13],
            "ac": b[16],
            "pos": (b[0], b[1]),
            "energy": b[14],
            "max_energy": b[15],
            "hunger": b[21],
            "str": b[3],
            "dex": b[4],
            "con": b[5],
            "int": b[6],
            "wis": b[7],
            "cha": b[8],
        }

    @property
    def glyphs(self):
        return self.obs["glyphs"]

    @property
    def chars(self):
        return self.obs["chars"]

    @property
    def colors(self):
        return self.obs["colors"]

    @property
    def message(self) -> str:
        return _text(self.obs["message"])

    @property
    def tty(self) -> list[str]:
        return [bytes(row).decode("latin-1") for row in self.obs["tty_chars"]]

    @property
    def cursor(self) -> tuple[int, int]:
        row, col = (int(v) for v in self.obs["tty_cursor"])
        return row, col

    @property
    def yn(self) -> bool:
        return bool(self.obs["misc"][0])

    @property
    def getline(self) -> bool:
        return bool(self.obs["misc"][1])

    @property
    def more(self) -> bool:
        return bool(self.obs["misc"][2])

    @property
    def inventory(self) -> list[tuple[str, str]]:
        return [
            (chr(int(letter)), _text(line))
            for letter, line in zip(self.obs["inv_letters"], self.obs["inv_strs"])
            if int(letter)
        ]

    def map_text(self) -> str:
        return "\n".join(bytes(row).decode("latin-1") for row in self.obs["chars"])


class ProxyEnv:
    """The gym-like surface NetPlay's agent drives, over `game`'s keyboard."""

    def __init__(self, game: Game) -> None:
        self._game = game

    @property
    def unwrapped(self):
        return self

    @property
    def last_raw(self):
        return self._game.state.obs

    def reset(self, *args, **kwargs):
        return self._game.state.obs, {}

    def step(self, action):
        state = self._game._step(int(action))
        # NetPlay's own step reads this observation next.
        self._game._behind = False
        return state.obs, 0.0, state.terminated, state.truncated, {}

    def close(self) -> None:
        pass

    @property
    def waiting_for_yn(self) -> bool:
        return self._game.state.yn

    @property
    def waiting_for_line(self) -> bool:
        return self._game.state.getline

    @property
    def waiting_for_space(self) -> bool:
        return self._game.state.more


class Game:
    """One game, for the length of one skill run."""

    def __init__(self, channel, header: dict, tail: bytes) -> None:
        self._channel = channel
        self._state = GameState(header, arrays_of(header, tail))
        self._memory = blob_of(header, tail)
        self._agent = None
        #: Keys reached the game that NetPlay did not send, so its memory is behind the game.
        self._behind = bool(header.get("resync"))
        #: Keys sent to the game in this run.
        self._sent = 0

    @property
    def state(self) -> GameState:
        return self._state

    def act(self, keys) -> GameState:
        """Press one key or a key sequence (press_key syntax); returns the state that follows."""
        for code in parse_keys(keys):
            self.press(code)
        return self._state

    def press(self, code: int) -> GameState:
        """Press one key, as an int key code; returns the state that follows."""
        self._behind = True
        return self._step(code)

    def _step(self, code: int) -> GameState:
        self._sent += 1
        header, tail = self._channel.request({"op": "key", "key": int(code)})
        if header.get("op") == "end":
            raise RunEnded
        self._state = GameState(header, arrays_of(header, tail))
        return self._state

    @property
    def agent(self):
        """NetPlay's agent bound to this game, with its memory from this game's last run,
        brought up to date with any keys pressed since NetPlay last stepped."""
        if self._agent is None:
            agent = self._restored_agent()
            if agent is None:
                from netplay.nethack_agent.agent import NetHackAgent

                agent = NetHackAgent(env=ProxyEnv(self), log_folder="", render=False)
                agent.init()
                self._behind = False
            agent.describe_tile = self._describe_tile
            self._agent = agent
        if self._behind:
            _catch_up(self._agent, self._state.obs)
            self._behind = False
        return self._agent

    def run_netplay(self, skill, **kwargs) -> str:
        """Run a NetPlay skill (e.g. `netplay.nethack_agent.skills.explore_level`) to
        its end, with the interrupts the shipped skills use; returns its report."""
        from .netcore import run_netplay_skill

        return run_netplay_skill(self, skill, kwargs)

    def _restored_agent(self):
        if not self._memory:
            return None
        try:
            agent = pickle.loads(zlib.decompress(self._memory))
        except Exception as exc:
            print(f"[NetPlay's memory of this game could not be loaded ({type(exc).__name__}: {exc}); starting afresh]")
            return None
        agent.env = ProxyEnv(self)
        # As in fixed mode: the view is refreshed, the level memory is kept.
        agent.last_observation = agent.env.reset()[0]
        return agent

    def _describe_tile(self, x: int, y: int):
        """For NetPlay's monster interrupt: the square's description as fixed mode hands it
        to NetPlay, or None when it does not read as being about the monster."""
        for monster in self._state.monsters:
            if (monster["x"], monster["y"]) == (x, y):
                return monster.get("text")
        return None

    def memory_out(self) -> bytes | None:
        """NetPlay's memory for the next run: None if this run never used it, empty if it
        cannot be kept (the next run then starts it afresh)."""
        agent = self._agent
        if agent is None:
            return None
        env, describe = agent.env, agent.describe_tile
        agent.env = agent.describe_tile = None
        try:
            return zlib.compress(pickle.dumps(agent, protocol=pickle.HIGHEST_PROTOCOL), 1)
        except Exception:
            return b""
        finally:
            agent.env, agent.describe_tile = env, describe


def _catch_up(agent, obs) -> None:
    """Update NetPlay's picture of the game to `obs` as its own step does, without the
    events (the keys were not NetPlay's): where the hero is, the level, the inventory."""
    try:
        from netplay.nethack_agent.pathfinding import LevelPathfinder

        agent.data.update(None, obs)
        agent.last_observation = obs
        x, y = agent.blstats.x, agent.blstats.y
        agent.last_bfs_results = LevelPathfinder.from_level(x, y, agent.current_level, agent.can_squeeze)
        agent.current_room_id = agent.current_level.graph.get_first_room_at(x, y, prefer_id=agent.current_room_id)
    except Exception:
        agent.last_observation = obs
