"""Predicts a few individual designs with the saved checkpoints (single-antenna use of the surrogate).
Output: results/example_designs.csv"""
import joblib
import pandas as pd
from common import *

line = [(2.0, 4.4), (5.0, 3.55), (8.0, 10.2)]                       # (W/h, eps_r)
patch = [(12.0, 9.0, 1.6, 4.4), (5.0, 8.0, 1.0, 2.2), (20.0, 12.0, 2.0, 6.0)]   # (W, L, h, eps_r) in mm
use = ["Linear regression", "Polynomial regression", "SVR (RBF)", "Neural network"]
rows = []
for kind, name, designs in (("line", "microstrip_z0", line), ("patch", "patch_fr", patch)):
    X = PROBLEMS[name]["inputs"]
    models = {m: joblib.load(CKPT / f"{name}__{slug(m)}.joblib") for m in use}
    for d in designs:
        row = pd.DataFrame([dict(zip(X, d))])
        truth = z0_formula(*d) if kind == "line" else fr_formula(*d)
        rec = {"Problem": name, "Design": str(d), "Formula": truth}
        for m, mdl in models.items():
            rec[m] = float(mdl.predict(row)[0])
        rows.append(rec)
pd.DataFrame(rows).round(3).to_csv(RESULTS / "example_designs.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
