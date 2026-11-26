"""Interpolation experiment: train 6 models, tune on validation, test once on the random test set.
Outputs: results/results_<problem>.csv, results/best_settings_interp_<problem>.json, results/figures/*.png"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

for name, cfg in PROBLEMS.items():
    X, y = cfg["inputs"], cfg["output"]
    tr, va, te = load_split(name)
    print(f"\n=== {name}: predicting {y} from {X} ===")
    rows, fitted, preds, settings = [], {}, {}, {}
    for m in MODEL_NAMES:
        p = tune(m, tr[X], tr[y], va[X], va[y])                 # 1) tune on validation data
        t0 = time.time(); model = build(m, p).fit(tr[X], tr[y]); train_s = time.time() - t0
        t0 = time.time(); yp = model.predict(te[X]); pred_us = (time.time() - t0) / len(te) * 1e6
        r = errors(te[y], yp)                                   # 2) test once on unseen data
        r.update({"Model": m, "Setting": str(p), "Train time (s)": train_s, "Predict (us/sample)": pred_us})
        rows.append(r); fitted[m] = model; preds[m] = yp; settings[m] = p
    cols = ["Setting", "MAE", "Max error", "RMSE", "R2", "Mean %err", "Max %err", "Within 1% (%)", "Within 5% (%)"]
    table = pd.DataFrame(rows).set_index("Model")[cols]
    print(table.round(4).to_string())
    table.round(5).to_csv(RESULTS / f"results_{name}.csv")               # deterministic (checksummed)
    timing = pd.DataFrame(rows).set_index("Model")[["Train time (s)", "Predict (us/sample)"]]
    timing.round(5).to_csv(RESULTS / f"timing_{name}.csv")               # machine dependent (not checksummed)
    save_settings(settings, RESULTS / f"best_settings_interp_{name}.json")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(table.index, table["MAE"], color="#1D4E89"); ax[0].set_title("Average error (MAE)")
    ax[1].barh(table.index, table["Max error"], color="#B45309"); ax[1].set_title("Maximum error")
    for a in ax: a.invert_yaxis(); a.set_xscale("log"); a.grid(alpha=.3)
    fig.suptitle(f"{name}: test-set error (log scale)"); fig.tight_layout()
    fig.savefig(FIGS / f"errors_{name}.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for a, (m, yp) in zip(axs.ravel(), preds.items()):
        a.scatter(te[y], yp, s=4, alpha=.5); lo, hi = te[y].min(), te[y].max()
        a.plot([lo, hi], [lo, hi], "r--", lw=1); a.set_title(m, fontsize=10)
        a.set_xlabel("actual"); a.set_ylabel("predicted")
    fig.suptitle(f"{name}: predicted vs actual (test set)"); fig.tight_layout()
    fig.savefig(FIGS / f"predicted_vs_actual_{name}.png", dpi=150); plt.close(fig)

    if name == "microstrip_z0":
        wh = np.linspace(1, 10, 200); er = 6.0; grid = pd.DataFrame({"W_over_h": wh, "eps_r": er})
        plt.figure(figsize=(8, 5)); plt.plot(wh, z0_formula(wh, er), "k", lw=3, label="Actual (formula)")
        for m, model in fitted.items(): plt.plot(wh, model.predict(grid), "--", label=m)
        plt.xlabel("W/h"); plt.ylabel("Z0 (ohm)"); plt.title(f"Z0 vs W/h at eps_r = {er}")
        plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(FIGS / "curve_microstrip.png", dpi=150); plt.close()
        # optional: compare with your own ADS/HFSS values saved as data/ads_check.csv (W_over_h,eps_r,Z0_ohm)
        ads = DATA / "ads_check.csv"
        if ads.exists():
            a = pd.read_csv(ads); print("\n--- Check against ADS/HFSS values ---")
            for m, model in fitted.items():
                e = errors(a[y], model.predict(a[X])); print(f"{m:22s} mean %err = {e['Mean %err']:.2f}  max %err = {e['Max %err']:.2f}")
