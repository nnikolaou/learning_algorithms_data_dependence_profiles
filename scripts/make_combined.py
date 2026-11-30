"""Merge paper/paper.tex and paper/supplementary.tex into one LaTeX document for arXiv (main paper, its appendices, then the supplementary
material with S-numbered sections, tables and figures and one shared reference list)."""
import re, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])  # e.g. paper/ and build/arxiv/paper.tex
P = (src / "paper.tex").read_text(); S = (src / "supplementary.tex").read_text()
# main paper: no external document any more
P = P.replace("\\usepackage{xr-hyper}\n", "").replace("\\externaldocument[S-]{supplementary}\n", "")
# supplementary body
body = S[S.index("\\begin{document}") + len("\\begin{document}"):S.rindex("\\end{document}")]
body = body.replace("\\maketitle\n", "").replace("\\tableofcontents\n", "")
body = re.sub(r"\\bibliographystyle\{plainnat\}\s*\{\\small\\bibliography\{refs\}\}\s*", "", body)
body = body.replace("\\appendix\n", "").replace("and the appendix contains additional figures and tables", "and the last section (Additional results) contains additional figures and tables")
body = re.sub(r"\\label\{(?!S-)([^}]*)\}", r"\\label{S-\1}", body)
def fixref(m):
    cmd, key = m.group(1), m.group(2)
    key = key[2:] if key.startswith("M-") else ("S-" + key if not key.startswith("S-") else key)
    return f"\\{cmd}{{{key}}}"
body = re.sub(r"\\(ref|eqref|pageref|autoref)\{([^}]*)\}", fixref, body)
body = re.sub(r"\\Mref\{([^}]*)\}", r"Sect.~\\ref{\1} of the main paper", body)
supp_head = r"""
% ===================================================================================================== supplementary
\clearpage
\setcounter{section}{0}\setcounter{table}{0}\setcounter{figure}{0}\setcounter{equation}{0}
\renewcommand{\thesection}{S\arabic{section}}\renewcommand{\thetable}{S\arabic{table}}\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\theequation}{S\arabic{equation}}
\renewcommand{\theHsection}{supp.\arabic{section}}\renewcommand{\theHtable}{supp.\arabic{table}}\renewcommand{\theHfigure}{supp.\arabic{figure}}\renewcommand{\theHequation}{supp.\arabic{equation}}
\begin{center}{\LARGE Supplementary Material}\\[6pt]{\large Data-dependency profiles of learning algorithms and two ways to forget your training set}\end{center}
\vspace{1em}
\noindent References cited in the Supplementary Material are listed in the reference list of the main paper.
"""
# extra preamble lines the supplementary needs that the paper may lack
extra = []
for line in S[:S.index("\\begin{document}")].split("\n"):
    m = re.match(r"\\newcommand\{\\(\w+)\}", line)
    if m and m.group(1) not in ("Mref",) and f"\\newcommand{{\\{m.group(1)}}}" not in P:
        extra.append(line)
if extra:
    P = P.replace("\\begin{document}", "\n".join(extra) + "\n\\begin{document}", 1)
k = P.rindex("\\end{document}")
out.write_text(P[:k] + supp_head + body + "\n\\end{document}\n")
print("wrote", out, "extra preamble:", extra)
