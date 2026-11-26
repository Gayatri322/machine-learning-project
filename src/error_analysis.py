"""Error analysis on the random test set (models fitted with the settings of train_models.py):
  - percentiles of the relative error (median, 95th, 99th, max)
  - mean relative error in the lower, middle and upper third of the target range
Outputs: results/error_percentiles_<problem>.csv, results/error_by_target_third_<problem>.csv, report/fig_err.png"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": .6})
SHORT = {"Polynomial regression": "Poly", "Linear regression": "Linear", "Decision tree": "Tree", "Random forest": "Forest",
         "SVR (RBF)": "SVR", "Neural network": "NN"}
fig, ax = plt.subplots(1, 2, figsize=(6.875, 2.3), dpi=300)
for a, (name, cfg) in zip(ax, PROBLEMS.items()):
    X, y = cfg["inputs"], cfg["output"]
    tr, va, te = load_split(name); best = load_settings(RESULTS / f"best_settings_interp_{name}.json")
    third = pd.qcut(te[y], 3, labels=["lower", "middle", "upper"])
    pct, thirds = [], []
    for k, m in enumerate(MODEL_NAMES):
        pe = np.abs(te[y] - build(m, best[m]).fit(tr[X], tr[y]).predict(te[X])) / te[y].abs() * 100
        pct.append({"Model": m, "median": pe.median(), "p95": pe.quantile(.95), "p99": pe.quantile(.99), "max": pe.max()})
        thirds.append({"Model": m, **{str(t): pe[third == t].mean() for t in ["lower", "middle", "upper"]}})
        for v, mk, lb in ((pe.median(), "o", "median"), (pe.quantile(.95), "^", "95th pct"), (pe.quantile(.99), "s", "99th pct")):
            a.plot(k, v, mk, color="#1D4E89", ms=4, label=lb if k == 0 else None)
    pd.DataFrame(pct).round(5).to_csv(RESULTS / f"error_percentiles_{name}.csv", index=False)
    pd.DataFrame(thirds).round(5).to_csv(RESULTS / f"error_by_target_third_{name}.csv", index=False)
    a.set_yscale("log"); a.set_xticks(range(6)); a.set_xticklabels([SHORT[m] for m in MODEL_NAMES], fontsize=7)
    a.set_ylabel("relative error (%)"); a.set_title("(a) Microstrip $Z_0$" if name == "microstrip_z0" else "(b) Patch $f_r$", fontsize=8)
    a.grid(alpha=.25, lw=.4)
ax[0].legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(REPORT / "fig_err.png"); plt.close(fig)
print("done")
