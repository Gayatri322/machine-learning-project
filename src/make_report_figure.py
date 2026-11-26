"""Draws the two figures used in the report.
  report/fig_curves.png : Z0 vs W/h, interpolation (a) and extrapolation (b)
  report/fig_extra.png  : learning curves and polynomial-degree ablation
Run after train_models.py, extrapolation_test.py and extra_experiments.py."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": .6})
STY = {"Linear regression": (":", "#888888"), "Polynomial regression": ("--", "#C2410C"), "Decision tree": ("-.", "#7C3AED"),
       "Random forest": ("-.", "#0F766E"), "SVR (RBF)": ("--", "#1D4E89"), "Neural network": ("-", "#B45309")}
SHORT = {"Polynomial regression": "Poly", "Linear regression": "Linear", "Decision tree": "Tree", "Random forest": "Forest",
         "SVR (RBF)": "SVR", "Neural network": "NN"}
name, X, y = "microstrip_z0", PROBLEMS["microstrip_z0"]["inputs"], "Z0_ohm"

# ---------------- Fig 1: interpolation vs extrapolation curves
tr, va, te = load_split(name); allp = load_all(name)
wh = np.linspace(1, 10, 300); g = pd.DataFrame({"W_over_h": wh, "eps_r": 6.0}); act = z0_formula(wh, 6.0)
fig, ax = plt.subplots(1, 2, figsize=(6.875, 2.45), dpi=300)
for a, kind, data, title in [(ax[0], "interp", tr, "(a) Interpolation: train on random 70%"),
                             (ax[1], "extrap", allp[allp.W_over_h < 7], "(b) Extrapolation: train on W/h $<$ 7")]:
    best = load_settings(RESULTS / f"best_settings_{kind}_{name}.json")
    a.plot(wh, act, color="k", lw=1.8, label="Formula")
    for m in MODEL_NAMES:
        ls, c = STY[m]; a.plot(wh, build(m, best[m]).fit(data[X], data[y]).predict(g), ls=ls, color=c, lw=1.0, label=SHORT[m])
    a.set_xlabel("W/h"); a.set_ylabel("$Z_0$ ($\\Omega$) at $\\epsilon_r$ = 6"); a.set_title(title, fontsize=8); a.grid(alpha=.25, lw=.4)
ax[1].axvspan(8, 10, color="#FDE68A", alpha=.5, lw=0); ax[1].axvline(7, color="gray", lw=.6, ls=":")
ax[0].set_ylim(0, 70); ax[1].set_ylim(-5, 70); ax[0].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig(REPORT / "fig_curves.png"); plt.close(fig)

# ---------------- Fig 2: learning curve + polynomial degree
fig, ax = plt.subplots(1, 2, figsize=(6.875, 2.45), dpi=300)
lc = pd.read_csv(RESULTS / f"learning_curve_{name}.csv")
for m in MODEL_NAMES:
    s = lc[lc.Model == m]; ls, c = STY[m]; ax[0].plot(s.n_train, s["Mean %err"], ls=ls, color=c, marker="o", ms=2.5, lw=1, label=SHORT[m])
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("training samples"); ax[0].set_ylabel("mean relative error (%)")
ax[0].set_title("(a) Learning curve, $Z_0$", fontsize=8); ax[0].grid(alpha=.25, lw=.4); ax[0].set_ylim(0.1, 400); ax[0].legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center")
for nm, lab, c in [("microstrip_z0", "$Z_0$", "#1D4E89"), ("patch_fr", "$f_r$", "#B45309")]:
    d = pd.read_csv(RESULTS / f"ablation_poly_degree_{nm}.csv"); ax[1].plot(d.Degree, d["Mean %err"], marker="o", ms=2.5, lw=1, color=c, label=lab)
ax[1].set_yscale("log"); ax[1].set_xlabel("polynomial degree"); ax[1].set_ylabel("mean relative error (%)")
ax[1].set_title("(b) Polynomial degree", fontsize=8); ax[1].grid(alpha=.25, lw=.4); ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(REPORT / "fig_extra.png"); plt.close(fig)
print("figures written to", REPORT)
