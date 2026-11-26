"""Generates the two synthetic datasets from the analytical equations (fixed seed 42).
Output: data/<problem>_{train,val,test}.csv  (70 / 15 / 15 split, 10,000 samples per problem)."""
import numpy as np
import pandas as pd
from common import DATA, SEED, eps_eff, z0_formula, fr_formula

N = 10000
rng = np.random.default_rng(SEED)

# Dataset 1: microstrip line impedance Z0
wh = rng.uniform(1, 10, N)              # W/h ratio
er = rng.uniform(2.2, 12, N)            # relative permittivity
line = pd.DataFrame({"W_over_h": wh, "eps_r": er, "Z0_ohm": z0_formula(wh, er)})

# Dataset 2: rectangular patch antenna resonant frequency fr
h = rng.uniform(0.5, 3.0, N)            # substrate height (mm)
wh = rng.uniform(1, 10, N)              # W/h, so W = wh * h
W = wh * h
L = rng.uniform(5, 15, N)               # patch length (mm)
er = rng.uniform(2.2, 12, N)
patch = pd.DataFrame({"W_mm": W, "L_mm": L, "h_mm": h, "eps_r": er, "fr_MHz": fr_formula(W, L, h, er)})

def save(df, name):
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    a, b = int(0.70 * len(df)), int(0.85 * len(df))
    for part, sl in (("train", df.iloc[:a]), ("val", df.iloc[a:b]), ("test", df.iloc[b:])):
        sl.to_csv(DATA / f"{name}_{part}.csv", index=False, float_format="%.5f")

save(line, "microstrip_z0")
save(patch, "patch_fr")
print("Wrote 6 CSV files to", DATA)
print(line.describe().round(2)); print(patch.describe().round(2))
