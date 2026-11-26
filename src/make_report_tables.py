"""Builds every LaTeX table of the report directly from the result files (no numbers are typed by hand).
Output: report/tables/*.tex   Run after reproduce.py steps 1-6."""
import re
import numpy as np
import pandas as pd
from common import *

T = REPORT / "tables"; T.mkdir(exist_ok=True)
NAMES = ["microstrip_z0", "patch_fr"]
LAB = {"Polynomial regression": "Polynomial", "Linear regression": "Linear regression"}
lab = lambda m: LAB.get(m, m)
rd = lambda f: pd.read_csv(RESULTS / f, index_col=0, keep_default_na=False)

def fmt(v, kind):
    if kind in ("mae", "max"):
        return f"{v:.3f}" if v < 1 else (f"{v:.2f}" if v < 100 else (f"{v:.1f}" if v < 1000 else f"{v:.0f}"))
    if kind == "mean":
        return f"{v:.3f}" if v < 0.1 else (f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}"))
    if kind == "r2":
        return f"{v:.5f}" if v > 0.5 else (f"{v:.3f}" if v > -1 else f"{v:.1f}")
    if kind == "w":
        return f"{v:.1f}"

def best_bold(df, spec):
    cols = []
    for col, kind, better in spec:
        s = df.loc[MODEL_NAMES, col].astype(float); b = s.min() if better == "low" else s.max()
        cols.append([("\\textbf{%s}" if abs(v - b) < 1e-12 else "%s") % fmt(v, kind) for v in s])
    return cols

def write(name, text):
    (T / name).write_text(text)

# ---------------------------------------------------------------- Table: interpolation results
spec = [("MAE", "mae", "low"), ("Max error", "max", "low"), ("Mean %err", "mean", "low"), ("R2", "r2", "high"), ("Within 1% (%)", "w", "high")]
A, B = [best_bold(rd(f"results_{n}.csv"), spec) for n in NAMES]
rows = "".join(f"{lab(m)} & " + " & ".join(x[i] for x in A) + " & " + " & ".join(x[i] for x in B) + "\\\\\n" for i, m in enumerate(MODEL_NAMES))
write("t_interp.tex", r"""\begin{tabular}{@{}lccccc@{\hspace{1.2em}}ccccc@{}}
\toprule
 & \multicolumn{5}{c}{Microstrip line $Z_0$} & \multicolumn{5}{c}{Patch antenna $f_r$}\\
\cmidrule(r{1.0em}){2-6}\cmidrule(l){7-11}
Model & MAE & Max err & Mean err & $R^2$ & $\le$1\% & MAE & Max err & Mean err & $R^2$ & $\le$1\%\\
 & ($\Omega$) & ($\Omega$) & (\%) & & (\%) & (MHz) & (MHz) & (\%) & & (\%)\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: extrapolation
spec = [("MAE", "mae", "low"), ("Mean %err", "mean", "low"), ("R2", "r2", "high"), ("Within 5% (%)", "w", "high")]
C, D = [best_bold(rd(f"results_extrapolation_{n}.csv"), spec) for n in NAMES]
rows = "".join(f"{lab(m)} & " + " & ".join(x[i] for x in C) + " & " + " & ".join(x[i] for x in D) + "\\\\\n" for i, m in enumerate(MODEL_NAMES))
write("t_extrap.tex", r"""\begin{tabular}{@{}lcccc@{\hspace{1.4em}}cccc@{}}
\toprule
 & \multicolumn{4}{c}{Microstrip line $Z_0$} & \multicolumn{4}{c}{Patch antenna $f_r$}\\
\cmidrule(r{1.2em}){2-5}\cmidrule(l){6-9}
Model & MAE ($\Omega$) & Mean err (\%) & $R^2$ & $\le$5\% (\%) & MAE (MHz) & Mean err (\%) & $R^2$ & $\le$5\% (\%)\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: repeated runs (mean +- std)
rr = [pd.read_csv(RESULTS / f"repeated_runs_{n}.csv", index_col=0) for n in NAMES]
def ms(df, m, col, d):
    return f"{df.loc[m, col + ' mean']:.{d}f}$\\pm${df.loc[m, col + ' std']:.{d}f}"
rows = ""
for m in MODEL_NAMES:
    cells = []
    for df in rr:
        cells += [ms(df, m, "Mean %err", 3 if df.loc[m, "Mean %err mean"] < 0.5 else 2), ms(df, m, "R2", 4), ms(df, m, "Within 1% (%)", 1)]
    rows += f"{lab(m)} & " + " & ".join(cells) + "\\\\\n"
write("t_repeat.tex", r"""\begin{tabular}{@{}lccc@{\hspace{1.2em}}ccc@{}}
\toprule
 & \multicolumn{3}{c}{Microstrip line $Z_0$} & \multicolumn{3}{c}{Patch antenna $f_r$}\\
\cmidrule(r{1.0em}){2-4}\cmidrule(l){5-7}
Model & Mean err (\%) & $R^2$ & $\le$1\% (\%) & Mean err (\%) & $R^2$ & $\le$1\% (\%)\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: hyper-parameters
grid = {"Linear regression": "none", "Polynomial regression": "degree 2--6", "Decision tree": "max depth 4, 8, 12, 16, unlimited",
        "Random forest": "max depth 8, 12, unlimited", "SVR (RBF)": "$C\\in\\{1,10,100\\}$", "Neural network": "hidden layers (32,32), (64,64), (64,64,32)"}
def sel(v):
    if v is None or v == "None": return "unlimited"
    if isinstance(v, (list, tuple)): return "(" + ",".join(str(i) for i in v) + ")"
    return str(v)
bs = [load_settings(RESULTS / f"best_settings_interp_{n}.json") for n in NAMES]
rows = ""
for m in MODEL_NAMES:
    s = ["--" if m == "Linear regression" else sel(b[m]) for b in bs]
    rows += f"{lab(m)} & {grid[m]} & {s[0]} & {s[1]}\\\\\n"
write("t_hyper.tex", r"""\begin{tabular}{@{}lp{1.4in}cc@{}}
\toprule
Model & Values tried & $Z_0$ & $f_r$\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: cost (time and checkpoint size)
ck = {}
for line in (CKPT / "CHECKPOINTS.md").read_text().splitlines():
    p = [c.strip() for c in line.strip("|").split("|")]
    if len(p) == 5 and p[0] in NAMES: ck[(p[0], p[1])] = float(p[2])
rr_ = [rd(f"timing_{n}.csv") for n in NAMES]
def mb(v): return "$<$0.01" if v < 0.005 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
rows = ""
for m in MODEL_NAMES:
    c = []
    for n, d in zip(NAMES, rr_):
        c += [f"{d.loc[m, 'Train time (s)']:.3f}" if d.loc[m, 'Train time (s)'] < 1 else f"{d.loc[m, 'Train time (s)']:.1f}",
              f"{d.loc[m, 'Predict (us/sample)']:.1f}", mb(ck[(n, m)])]
    rows += f"{lab(m)} & " + " & ".join(c) + "\\\\\n"
write("t_cost.tex", r"""\begin{tabular}{@{}lccc@{\hspace{1.0em}}ccc@{}}
\toprule
 & \multicolumn{3}{c}{Microstrip line $Z_0$} & \multicolumn{3}{c}{Patch antenna $f_r$}\\
\cmidrule(r{0.8em}){2-4}\cmidrule(l){5-7}
Model & Train (s) & Predict ($\mu$s) & File (MB) & Train (s) & Predict ($\mu$s) & File (MB)\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: input ablation + NN size
ai = pd.read_csv(RESULTS / "ablation_inputs_microstrip_z0.csv")
rows = ""
for m in MODEL_NAMES:
    a = ai[(ai.Model == m) & (ai.Inputs == "W/h and eps_r")]["Mean %err"].iloc[0]; b = ai[(ai.Model == m) & (ai.Inputs == "W/h only")]["Mean %err"].iloc[0]
    rows += f"{lab(m)} & {fmt(a, 'mean')} & {fmt(b, 'mean')}\\\\\n"
write("t_inputs.tex", r"""\begin{tabular}{@{}lcc@{}}
\toprule
Model & W/h and $\epsilon_r$ & W/h only\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")
z, f = [pd.read_csv(RESULTS / f"ablation_nn_size_{n}.csv") for n in NAMES]
rows = "".join(f"{a['Hidden layers']} & {fmt(a['Mean %err'], 'mean')} & {fmt(b['Mean %err'], 'mean')}\\\\\n" for (_, a), (_, b) in zip(z.iterrows(), f.iterrows()))
write("t_nn.tex", r"""\begin{tabular}{@{}lcc@{}}
\toprule
Hidden layers & $Z_0$ (\%) & $f_r$ (\%)\\
\midrule
""" + rows.replace("(", "(").replace(",)", ")") + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: individual designs
ex = pd.read_csv(RESULTS / "example_designs.csv")
use = ["Formula", "Linear regression", "Polynomial regression", "SVR (RBF)", "Neural network"]
rows = ""
for _, r in ex.iterrows():
    d = eval(r["Design"])
    desc = f"W/h={d[0]:g}, $\\epsilon_r$={d[1]:g}" if r["Problem"] == "microstrip_z0" else f"W={d[0]:g}, L={d[1]:g}, h={d[2]:g}, $\\epsilon_r$={d[3]:g}"
    unit = "$\\Omega$" if r["Problem"] == "microstrip_z0" else "MHz"
    rows += f"{desc} & {unit} & " + " & ".join(f"{r[c]:.2f}" if r["Problem"] == "microstrip_z0" else f"{r[c]:.1f}" for c in use) + "\\\\\n"
write("t_designs.tex", r"""\begin{tabular}{@{}llccccc@{}}
\toprule
Design (lengths in mm) & Unit & Formula & Linear & Polynomial & SVR & Neural net\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")

# ---------------------------------------------------------------- Table: dataset ranges
L, P = load_all("microstrip_z0"), load_all("patch_fr")
def rng(s, d=2): return f"{s.min():.{d}f} -- {s.max():.{d}f}"
rows = [("Microstrip line", "W/h", rng(L.W_over_h)), ("", "$\\epsilon_r$", rng(L.eps_r)), ("", "$Z_0$ ($\\Omega$)", rng(L.Z0_ohm)),
        ("Patch antenna", "W (mm)", rng(P.W_mm)), ("", "L (mm)", rng(P.L_mm)), ("", "h (mm)", rng(P.h_mm, 2)), ("", "$\\epsilon_r$", rng(P.eps_r)),
        ("", "$f_r$ (MHz)", rng(P.fr_MHz, 0))]
write("t_data.tex", r"""\begin{tabular}{@{}llc@{}}
\toprule
Problem & Variable & Range in data\\
\midrule
""" + "\n".join(f"{a} & {b} & {c}\\\\" for a, b, c in rows) + r"""
\bottomrule
\end{tabular}
""")
# ---------------------------------------------------------------- Tables: error percentiles and error by target third
ep = [pd.read_csv(RESULTS / f"error_percentiles_{n}.csv", index_col=0) for n in NAMES]
rows = ""
for m in MODEL_NAMES:
    c = []
    for d in ep:
        c += [fmt(d.loc[m, k], "mean") for k in ("median", "p95", "p99", "max")]
    rows += f"{lab(m)} & " + " & ".join(c) + "\\\\\n"
write("t_err.tex", r"""\begin{tabular}{@{}lcccc@{\hspace{1.4em}}cccc@{}}
\toprule
 & \multicolumn{4}{c}{Microstrip line $Z_0$} & \multicolumn{4}{c}{Patch antenna $f_r$}\\
\cmidrule(r{1.2em}){2-5}\cmidrule(l){6-9}
Model & Median & 95th & 99th & Max & Median & 95th & 99th & Max\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")
et = [pd.read_csv(RESULTS / f"error_by_target_third_{n}.csv", index_col=0) for n in NAMES]
rows = ""
for m in MODEL_NAMES:
    c = []
    for d in et:
        c += [fmt(d.loc[m, k], "mean") for k in ("lower", "middle", "upper")]
    rows += f"{lab(m)} & " + " & ".join(c) + "\\\\\n"
write("t_third.tex", r"""\begin{tabular}{@{}lccc@{\hspace{1.0em}}ccc@{}}
\toprule
 & \multicolumn{3}{c}{Microstrip line $Z_0$} & \multicolumn{3}{c}{Patch antenna $f_r$}\\
\cmidrule(r{0.8em}){2-4}\cmidrule(l){5-7}
Model & Lower & Middle & Upper & Lower & Middle & Upper\\
\midrule
""" + rows + r"""\bottomrule
\end{tabular}
""")
print("tables written to", T)
