"""Copy build/generated/ to paper/generated/ and, in the comparison tables, set the best value(s)
per metric and comparison in bold (and the corresponding method name), and mark quantities proposed in the paper
with a dagger. The original generated tables are left untouched (they are used by the older manuscript).

Rules: per table, either column-wise ('col': {column index: 'min'|'max'}; the method in column 0 of a row holding a
best value is set in bold too), row-wise ('row': [([column indices], 'min'|'max'), ...]), or 'closest'
([candidate columns], target column): the candidate closest to the target in log ratio."""
import re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "build" / "generated", ROOT / "paper" / "generated"
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

RULES = {
    "tab_headline_raw": {"col": {1: "max", 2: "min", 3: "min", 4: "min", 5: "min", 6: "min", 7: "min"}},
    "tab_bounds": {"col": {1: "min", 2: "min", 3: "min", 4: "min", 5: "min", 6: "min", 7: "min"}, "name": False},
    "tab_tuning8": {"col": {1: "min", 2: "min", 3: "min", 4: "min"}},
    "tab_tuning_gains8": {"col": {1: "max", 2: "min", 3: "max", 4: "min"}},
    "tab_drift12": {"row": [([4, 5, 6], "max")]},
    "tab_inflation": {"closest": ([3, 4], 5)},
    "tab_mi_validation": {"closest": ([5, 6], 4)},
    "tab_rank_vectors": {"col": {**{i: "min" for i in range(1, 12)}, 13: "min"}},
    "tab_raw_medians": {"col": {**{i: "min" for i in range(1, 14)}, 14: "max"}},
    "tab_condition_ranks": {"col": {i: "min" for i in range(1, 7)}},
    "tab_tuned_dependency": {"row": [([1, 2, 3, 4], "min"), ([5, 6, 7, 8], "min"), ([9, 10, 11, 12], "min")]},
    "tab_private": {"col": {2: "min", 3: "min", 4: "min", 5: "min", 6: "min", 7: "max"}},
    "tab_rs": {"row": [([1, 2, 3], "max"), ([4, 5, 6], "max")]},
    "tab_noise_dial": {"col": {2: "max", 3: "min", 4: "min", 5: "min", 6: "min"}},
    "tab_effect_profiles": {"col": {i: "min" for i in range(1, 11)}},
    "tab_stream": {"col": {i: "max" for i in range(1, 7)}},
    "tab_unlearning": {"col": {1: "min", 2: "min", 3: "max", 5: "min"}},
    "tab_reg_headline": {"col": {1: "max", **{i: "min" for i in range(2, 9)}}},
    "tab_reg_dials": {"col": {2: "max", 3: "min", 4: "min", 5: "min", 6: "min", 7: "min"}, "blocks": True, "name": False},
    "tab_reg_unlearning": {"col": {1: "min", 2: "min", 4: "min"}},
    "tab_reg_tuning": {"col": {1: "min", 2: "min", 3: "min"}},
    "tab_reg_drift": {"row": [([4, 5, 6], "max")]},
    "tab_nn_dials": {"col": {2: "max", 3: "min", 4: "min", 5: "min", 6: "min", 7: "min", 8: "min"}, "blocks": True, "name": False},
}
# quantities proposed in this paper (dagger) -- header replacements
DAGGER = {
    "tab_inflation": [("variance & risk-weighted", "variance$^\\dagger$ & risk-weighted$^\\dagger$")],
    "tab_mi_validation": [("f-CMI est. (s.d.)", "f-CMI est.$^\\dagger$ (s.d.)")],
    "tab_effect_profiles": [("Learner &", "Learner (effect size$^\\dagger$) &")],
    "tab_unlearning": [("UNL, memorised", "UNL$^\\dagger$, memorised")],
    "tab_reg_unlearning": [("UNL, memorised", "UNL$^\\dagger$, memorised")],
}


def val(cell):
    c = cell.replace("\\textbf{", "").replace("}", "").replace("$", "").replace("\\%", "").strip()
    if c.startswith("\\multicolumn") or c in ("--", "", "nan") or "nan" in c:
        return None
    m = NUM.search(c)
    return float(m.group()) if m else None


def bold(cell):
    c = cell.strip()
    return c if c.startswith("\\textbf{") else "\\textbf{" + c + "}"


def unbold(line):
    return re.sub(r"\\textbf\{([^{}]*)\}", r"\1", line)


def process(text, rule):
    lines = text.split("\n")
    start = next((i for i, l in enumerate(lines) if "\\midrule" in l), 0) + 1
    rows = {}
    for i in range(start, len(lines)):
        l = lines[i]
        if "&" in l and l.rstrip().endswith("\\\\") and "\\multicolumn" not in l:
            rows[i] = [c for c in unbold(l).rstrip()[:-2].split("&")]
    best = {i: set() for i in rows}
    # comparisons: the whole body, or (rule 'blocks') each group of rows separated by \midrule
    groups, cur = [], []
    for i in range(start, len(lines)):
        if i in rows:
            cur.append(i)
        elif rule.get("blocks") and "\\midrule" in lines[i] and cur:
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    if "col" in rule:
        for grp in groups:
            for j, how in rule["col"].items():
                vals = {i: val(rows[i][j]) for i in grp if j < len(rows[i]) and val(rows[i][j]) is not None}
                if not vals:
                    continue
                b = min(vals.values()) if how == "min" else max(vals.values())
                for i, v in vals.items():
                    if abs(v - b) < 1e-12:
                        best[i].add(j)
    for cols, how in rule.get("row", []):
        for i, r in rows.items():
            vals = {j: val(r[j]) for j in cols if j < len(r) and val(r[j]) is not None}
            if vals:
                b = min(vals.values()) if how == "min" else max(vals.values())
                best[i] |= {j for j, v in vals.items() if abs(v - b) < 1e-12}
    if "closest" in rule:
        import math
        cands, tgt = rule["closest"]
        for i, r in rows.items():
            t = val(r[tgt])
            vals = {j: val(r[j]) for j in cands if val(r[j]) is not None}
            if t is None or not vals:
                continue
            d = {j: abs(math.log(max(v, 1e-6) / max(t, 1e-6))) for j, v in vals.items()}
            b = min(d.values())
            best[i] |= {j for j, x in d.items() if abs(x - b) < 1e-12}
    for i, r in rows.items():
        if best[i]:
            for j in best[i]:
                r[j] = " " + bold(r[j]) + " "
            if rule.get("name", True) and "col" in rule:
                r[0] = bold(r[0])
        lines[i] = "&".join(r) + "\\\\"
    return "\n".join(lines)


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    for name, rule in RULES.items():
        p = DST / f"{name}.tex"
        if p.exists():
            p.write_text(process(p.read_text(), rule))
    # notation (v1.1): upright 'lb', one name for the membership proxy (MIA), learner names with epsilon, and
    # K_c for the number of classes (K is the number of supersample selections)
    for p in list(DST.glob("tab_*.tex")) + list(DST.glob("macros*.tex")):
        t = p.read_text(); t0 = t
        t = t.replace("\\hat\\varepsilon_{lb}", "\\hat\\varepsilon_{\\mathrm{lb}}")
        t = re.sub(r"\((e)=([0-9.]+)\)", r"($\\varepsilon{=}\2$)", t)
        if p.name.startswith("tab_"):
            t = t.replace("LiRA adv.\\ (\\%)", "MIA (\\%)").replace("LiRA adv.", "MIA").replace("LiRA advantage", "MIA (LiRA advantage)")
        if p.name in ("tab_lower_bound.tex", "tab_lower_bound_reg.tex"):
            t = t.replace("$a-1/K$", "$a-1/K_c$").replace("$\\psi_K(a)$", "$\\psi_{K_c}(a)$")
        if t != t0:
            p.write_text(t)
    for p in DST.glob("tab_*.tex"):          # undefined cells (e.g. no noise-to-signal ratio for label noise) -> dash
        t = p.read_text(); t2 = re.sub(r"(?<=&)\s*nan\s*(?=&|\\\\)", " -- ", t)
        if t2 != t:
            p.write_text(t2)
    for name, reps in DAGGER.items():
        p = DST / f"{name}.tex"
        if p.exists():
            t = p.read_text()
            for a, b in reps:
                t = t.replace(a, b)
            p.write_text(t)
    print("formatted", len(RULES), "tables into", DST)


if __name__ == "__main__":
    sys.exit(main())
