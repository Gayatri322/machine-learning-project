"""Extrapolation experiment: train on W/h < 7, tune on 7 <= W/h < 8, test on 8 <= W/h <= 10 (never seen).
Outputs: results/results_extrapolation_<problem>.csv, results/best_settings_extrap_<problem>.json"""
import pandas as pd
from common import *

for name, cfg in PROBLEMS.items():
    X, y = cfg["inputs"], cfg["output"]
    df = load_all(name); wh = wh_of(df)
    tr, va, te = df[wh < 7], df[(wh >= 7) & (wh < 8)], df[wh >= 8]
    print(f"\n=== {name}: train {len(tr)}, val {len(va)}, test (W/h 8-10) {len(te)} ===")
    rows, settings = [], {}
    for m in MODEL_NAMES:
        p = tune(m, tr[X], tr[y], va[X], va[y])
        pred = build(m, p).fit(tr[X], tr[y]).predict(te[X])
        r = errors(te[y], pred); r.update({"Model": m, "Setting": str(p)}); rows.append(r); settings[m] = p
    t = pd.DataFrame(rows).set_index("Model")[["Setting", "MAE", "Max error", "Mean %err", "Max %err", "R2", "Within 1% (%)", "Within 5% (%)"]]
    print(t.round(4).to_string())
    t.round(5).to_csv(RESULTS / f"results_extrapolation_{name}.csv")
    save_settings(settings, RESULTS / f"best_settings_extrap_{name}.json")
