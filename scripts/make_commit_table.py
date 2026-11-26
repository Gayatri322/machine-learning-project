"""Writes the commit history (short hash, full hash, UTC timestamp, author, message) to
COMMITS.md and report/commit_table.tex.  Run from the repository root AFTER you have committed:
    python scripts/make_commit_table.py
(needs git installed and this folder to be a git repository)."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fmt = "%h|%H|%aI|%an|%s"
out = subprocess.run(["git", "log", "--reverse", f"--pretty=format:{fmt}", "--date=iso-strict"],
                     cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()
rows = [l.split("|", 4) for l in out]

def esc(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}")):
        s = s.replace(a, b)
    return s

md = ["# Commit history", "", "| # | Short hash | Full hash | Timestamp | Author | Message |", "|---|---|---|---|---|---|"]
tex = ["\\begin{tabular}{@{}cll@{}}", "\\toprule", "\\# & Hash / timestamp & Message\\\\", "\\midrule"]
for i, (sh, full, ts, an, msg) in enumerate(rows, 1):
    md.append(f"| {i} | `{sh}` | `{full}` | {ts} | {an} | {msg} |")
    tex.append(f"{i} & \\texttt{{{sh}}}~{esc(ts.replace('T', ' ')[:19])} & {esc(msg)}\\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "COMMITS.md").write_text("\n".join(md) + "\n")
(ROOT / "report" / "commit_table.tex").write_text("\n".join(tex) + "\n")
print(f"{len(rows)} commits written to COMMITS.md and report/commit_table.tex")
