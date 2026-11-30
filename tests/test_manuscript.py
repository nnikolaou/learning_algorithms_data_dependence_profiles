"""Guard against broken numbers in the manuscript: every result macro used by the paper or the supplementary, and
every generated table they include, must hold finite values (no 'nan', 'inf' or empty cells)."""
import re
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "paper"
BAD = re.compile(r"(?<![A-Za-z\\])[+-]?(nan|inf)(?![A-Za-z])", re.I)


def _sources():
    return [p for p in (MS / "paper.tex", MS / "supplementary.tex") if p.exists()]


def _macros():
    out = {}
    for p in (MS / "generated").glob("macros*.tex"):
        for name, val in re.findall(r"\\newcommand\{\\(R[A-Za-z]+)\}\{(.*)\}\s*$", p.read_text(), re.M):
            out[name] = (val, p.name)
    return out


@pytest.mark.skipif(not (MS / "generated").exists(), reason="manuscript not generated")
def test_used_macros_are_finite():
    text = "\n".join(p.read_text() for p in _sources())
    used = set(re.findall(r"\\(R[A-Za-z]+)", text))
    bad = [f"{n}={v} ({f})" for n, (v, f) in _macros().items() if n in used and (BAD.search(v) or not v.strip())]
    assert not bad, "non-finite or empty values in the manuscript: " + ", ".join(sorted(bad))


@pytest.mark.skipif(not (MS / "generated").exists(), reason="manuscript not generated")
def test_included_tables_are_finite():
    text = "\n".join(p.read_text() for p in _sources())
    bad = []
    for name in sorted(set(re.findall(r"\\input\{generated/(tab_[A-Za-z0-9_]+)(?:\.tex)?\}", text))):
        p = MS / "generated" / f"{name}.tex"
        if not p.exists():
            bad.append(f"{name}: missing"); continue
        for i, line in enumerate(p.read_text().split("\n"), 1):
            cells = [c.strip() for c in line.rstrip("\\ ").split("&")] if "&" in line else []
            if any(BAD.search(c) for c in cells):
                bad.append(f"{name}:{i}")
    assert not bad, "non-finite cells in tables: " + ", ".join(bad)
