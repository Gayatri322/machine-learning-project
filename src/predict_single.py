"""Predict ONE design with a saved checkpoint and compare with the analytical formula.
Examples:
  python src/predict_single.py line  --wh 5 --er 4.4 --model "SVR (RBF)"
  python src/predict_single.py patch --w 12 --l 9 --h 1.6 --er 4.4 --model "Polynomial regression"
"""
import argparse
import joblib
import pandas as pd
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("problem", choices=["line", "patch"])
ap.add_argument("--model", default="SVR (RBF)", choices=MODEL_NAMES)
ap.add_argument("--wh", type=float); ap.add_argument("--w", type=float); ap.add_argument("--l", type=float)
ap.add_argument("--h", type=float); ap.add_argument("--er", type=float, required=True)
a = ap.parse_args()
name = "microstrip_z0" if a.problem == "line" else "patch_fr"
ck = CKPT / f"{name}__{slug(a.model)}.joblib"
if not ck.exists():
    raise SystemExit(f"{ck.name} not found. Run: python src/save_checkpoints.py")
model = joblib.load(ck)
if a.problem == "line":
    row = pd.DataFrame([{"W_over_h": a.wh, "eps_r": a.er}]); truth = z0_formula(a.wh, a.er); unit = "ohm"
else:
    row = pd.DataFrame([{"W_mm": a.w, "L_mm": a.l, "h_mm": a.h, "eps_r": a.er}]); truth = fr_formula(a.w, a.l, a.h, a.er); unit = "MHz"
pred = float(model.predict(row)[0])
print(f"{a.model}: predicted {pred:.3f} {unit}   formula {truth:.3f} {unit}   error {abs(pred - truth) / truth * 100:.3f} %")
print("Note: the model is only reliable inside the training range (W/h 1-10, eps_r 2.2-12; patch L 5-15 mm, h 0.5-3 mm).")
