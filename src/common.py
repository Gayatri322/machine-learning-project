"""Shared code: paths, analytical formulas, the six models and the error measures.
All other scripts import from here, so every experiment uses identical definitions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, CKPT = ROOT / "data", ROOT / "results", ROOT / "checkpoints"
FIGS, REPORT = RESULTS / "figures", ROOT / "report"
for _d in (DATA, RESULTS, FIGS, CKPT, REPORT):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42                      # global random seed
C_LIGHT = 3e8                  # speed of light (m/s)

PROBLEMS = {
    "microstrip_z0": {"inputs": ["W_over_h", "eps_r"], "output": "Z0_ohm", "unit": "ohm"},
    "patch_fr": {"inputs": ["W_mm", "L_mm", "h_mm", "eps_r"], "output": "fr_MHz", "unit": "MHz"},
}

# ---------------------------------------------------------------- analytical formulas
def eps_eff(wh, er):
    """Effective permittivity (Gupta and Garg)."""
    return (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 / wh)

def z0_formula(wh, er):
    """Characteristic impedance of a microstrip line in ohm (valid for W/h >= 1)."""
    ee = eps_eff(wh, er)
    return 120 * np.pi / (np.sqrt(ee) * (wh + 1.393 + 2 / 3 * np.log(wh + 1.444)))

def fr_formula(W_mm, L_mm, h_mm, er):
    """Resonant frequency of a rectangular patch in MHz (Singh)."""
    wh = W_mm / h_mm
    ee = eps_eff(wh, er)
    dL = 0.412 * h_mm * ((ee + 0.3) / (ee - 0.258)) * ((wh + 0.264) / (wh + 0.8))   # mm
    return C_LIGHT / (2 * np.sqrt(ee) * (L_mm + 2 * dL) * 1e-3) / 1e6

# ---------------------------------------------------------------- the six models
def _scaled_target(model):
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())

# name -> (builder(param), list of values tried for the tuned hyper-parameter)
MODELS = {
    "Linear regression": (lambda p: make_pipeline(StandardScaler(), LinearRegression()), [None]),
    "Polynomial regression": (lambda p: make_pipeline(StandardScaler(), PolynomialFeatures(p), LinearRegression()),
                              [2, 3, 4, 5, 6]),
    "Decision tree": (lambda p: DecisionTreeRegressor(max_depth=p, random_state=SEED), [4, 8, 12, 16, None]),
    "Random forest": (lambda p: RandomForestRegressor(n_estimators=200, max_depth=p, random_state=SEED, n_jobs=-1),
                      [8, 12, None]),
    "SVR (RBF)": (lambda p: _scaled_target(make_pipeline(StandardScaler(), SVR(kernel="rbf", C=p, epsilon=0.01))),
                  [1, 10, 100]),
    "Neural network": (lambda p: _scaled_target(make_pipeline(StandardScaler(),
                          MLPRegressor(hidden_layer_sizes=p, max_iter=3000, random_state=SEED))),
                       [(32, 32), (64, 64), (64, 64, 32)]),
}
MODEL_NAMES = list(MODELS)

def build(name, param):
    return MODELS[name][0](param)

def slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")

def tune(name, Xtr, ytr, Xva, yva):
    """Return the hyper-parameter with the lowest validation MAE."""
    best_p, best = None, np.inf
    for p in MODELS[name][1]:
        mae = mean_absolute_error(yva, build(name, p).fit(Xtr, ytr).predict(Xva))
        if mae < best:
            best_p, best = p, mae
    return best_p

# ---------------------------------------------------------------- error measures
def errors(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ae = np.abs(y_true - y_pred)
    pe = ae / np.abs(y_true) * 100
    return {
        "MAE": ae.mean(), "Max error": ae.max(),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "Mean %err": pe.mean(), "Max %err": pe.max(),
        "Within 1% (%)": (pe <= 1).mean() * 100,     # accuracy: share of predictions within 1% of truth
        "Within 5% (%)": (pe <= 5).mean() * 100,
    }

# ---------------------------------------------------------------- data and settings
def load_split(name):
    return [pd.read_csv(DATA / f"{name}_{s}.csv") for s in ("train", "val", "test")]

def load_all(name):
    return pd.concat(load_split(name), ignore_index=True)

def wh_of(df):
    """W/h of every row, for both problems."""
    return df["W_over_h"] if "W_over_h" in df else df["W_mm"] / df["h_mm"]

def save_settings(settings, path):
    json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in settings.items()}, open(path, "w"), indent=1)

def load_settings(path):
    d = json.load(open(path))
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
