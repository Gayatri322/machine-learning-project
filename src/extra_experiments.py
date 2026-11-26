"""Extra experiments (use the hyper-parameters chosen in train_models.py, no re-tuning):
  A) repeated random splits (5 seeds) -> mean and std of the test errors
  B) learning curve: test error versus number of training samples
  C) ablations: polynomial degree, neural-network size, and dropping the eps_r input (line)
Outputs: results/repeated_runs_<problem>.csv, learning_curve_<problem>.csv, ablation_*.csv"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *
from common import _scaled_target

SEEDS = [0, 1, 2, 3, 4]
SIZES = [50, 100, 200, 500, 1000, 2000, 4000, 7000]

for name in (sys.argv[1:] or list(PROBLEMS)):          # optionally: python src/extra_experiments.py patch_fr
    cfg = PROBLEMS[name]
    X, y = cfg["inputs"], cfg["output"]
    best = load_settings(RESULTS / f"best_settings_interp_{name}.json")
    tr, va, te = load_split(name)
    pool = load_all(name)

    # ---- A) repeated random 70/15/15 splits of the pooled data
    recs = []
    for s in SEEDS:
        a, rest = train_test_split(pool, test_size=0.30, random_state=s)
        _, b = train_test_split(rest, test_size=0.50, random_state=s)       # b = 15% test set
        for m in MODEL_NAMES:
            e = errors(b[y], build(m, best[m]).fit(a[X], a[y]).predict(b[X])); e.update({"Model": m, "Seed": s}); recs.append(e)
    r = pd.DataFrame(recs)
    agg = r.groupby("Model")[["MAE", "Mean %err", "R2", "Within 1% (%)"]].agg(["mean", "std"]).loc[MODEL_NAMES]
    agg.columns = [f"{a} {b}" for a, b in agg.columns]
    agg.round(5).to_csv(RESULTS / f"repeated_runs_{name}.csv"); print(f"\n{name} repeated runs"); print(agg.round(4).to_string())

    # ---- B) learning curve (first n rows of the shuffled training set)
    recs = []
    for n in SIZES:
        sub = tr.iloc[:n]
        for m in MODEL_NAMES:
            e = errors(te[y], build(m, best[m]).fit(sub[X], sub[y]).predict(te[X]))
            recs.append({"n_train": n, "Model": m, "MAE": e["MAE"], "Mean %err": e["Mean %err"]})
    pd.DataFrame(recs).round(5).to_csv(RESULTS / f"learning_curve_{name}.csv", index=False)

    # ---- C1) polynomial degree
    recs = []
    for d in range(1, 11):
        mdl = build("Polynomial regression", d).fit(tr[X], tr[y])
        e = errors(te[y], mdl.predict(te[X])); recs.append({"Degree": d, "MAE": e["MAE"], "Mean %err": e["Mean %err"], "R2": e["R2"]})
    pd.DataFrame(recs).round(5).to_csv(RESULTS / f"ablation_poly_degree_{name}.csv", index=False)

    # ---- C2) neural-network size
    recs = []
    for h in [(4,), (8,), (16,), (16, 16), (32, 32), (64, 64), (64, 64, 32)]:
        mdl = build("Neural network", h).fit(tr[X], tr[y])
        e = errors(te[y], mdl.predict(te[X])); recs.append({"Hidden layers": str(h), "MAE": e["MAE"], "Mean %err": e["Mean %err"], "R2": e["R2"]})
    pd.DataFrame(recs).round(5).to_csv(RESULTS / f"ablation_nn_size_{name}.csv", index=False)

    # ---- C3) drop the eps_r input (microstrip line only)
    if name == "microstrip_z0":
        recs = []
        for m in MODEL_NAMES:
            for cols, tag in ((X, "W/h and eps_r"), (["W_over_h"], "W/h only")):
                e = errors(te[y], build(m, best[m]).fit(tr[cols], tr[y]).predict(te[cols]))
                recs.append({"Model": m, "Inputs": tag, "MAE": e["MAE"], "Mean %err": e["Mean %err"], "R2": e["R2"]})
        pd.DataFrame(recs).round(5).to_csv(RESULTS / "ablation_inputs_microstrip_z0.csv", index=False)
    # ---- D) neural-network extrapolation over 5 random initialisations (W/h < 7 -> 8-10)
    ex = load_settings(RESULTS / f"best_settings_extrap_{name}.json")["Neural network"]
    dfa = pool; w = wh_of(dfa); etr, ete = dfa[w < 7], dfa[w >= 8]
    recs = []
    for s_ in SEEDS:
        net = _scaled_target(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=ex, max_iter=3000, random_state=s_)))
        e = errors(ete[y], net.fit(etr[X], etr[y]).predict(ete[X])); recs.append({"Seed": s_, "MAE": e["MAE"], "Mean %err": e["Mean %err"], "R2": e["R2"]})
    pd.DataFrame(recs).round(5).to_csv(RESULTS / f"nn_extrapolation_seeds_{name}.csv", index=False)
print("done")
