"""press_key(key): type keys at the NetHack prompt, exactly as if typed on the keyboard.

`key` is one key or a sequence sent in order, e.g. 'i', 'qf' (quaff item f),
'E-Elbereth<ENTER>' (engrave Elbereth with fingers) or '<ESC>'. Special keys go
in angle brackets: <ESC> <ENTER> <SPACE> <TAB> <BACKSPACE> <C-d> <LT> <GT>.
--More-- prompts between keys are dismissed. The full description is press_key's
in netplay/nethack_agent/skills.py.
"""

from netplay.nethack_agent import skills


def main(game, key):
    return game.run_netplay(skills.press_key, key=str(key))
