"""Learner names in figures: 'DP-LR(e=1)' is drawn as 'DP-LR(ε=1)', matching the manuscript's notation.
Imported (for its side effect) by ddprof.profiles, which every figure script imports."""
import re
import matplotlib.text

_PAT = re.compile(r"\((e)=([0-9.]+)\)")
if not getattr(matplotlib.text.Text, "_ddprof_patched", False):
    _orig = matplotlib.text.Text.set_text

    def _set_text(self, s):
        if isinstance(s, str) and "(e=" in s:
            s = _PAT.sub(lambda m: "($\\varepsilon$=" + m.group(2) + ")", s)
        return _orig(self, s)

    matplotlib.text.Text.set_text = _set_text
    matplotlib.text.Text._ddprof_patched = True
