"""Saves the trained models (checkpoints) with joblib.  Files larger than MAX_MB are NOT kept:
they are listed in checkpoints/CHECKPOINTS.md with their size and can be recreated with this script.
Output: checkpoints/<problem>__<model>.joblib and checkpoints/CHECKPOINTS.md"""
import hashlib
import joblib
from common import *

MAX_MB = 25
lines = ["# Checkpoints", "",
         f"Models trained on the training split with the settings in `results/best_settings_interp_*.json`. Files above {MAX_MB} MB are not kept in the repository "
         "(GitHub warns above 50 MB); recreate them with `python src/save_checkpoints.py` (training takes a few seconds per model).", "",
         "| Problem | Model | Size (MB) | Kept in repository | SHA-256 (first 16 characters) |", "|---|---|---|---|---|"]
for name, cfg in PROBLEMS.items():
    X, y = cfg["inputs"], cfg["output"]
    tr = load_split(name)[0]
    best = load_settings(RESULTS / f"best_settings_interp_{name}.json")
    for m in MODEL_NAMES:
        path = CKPT / f"{name}__{slug(m)}.joblib"
        joblib.dump(build(m, best[m]).fit(tr[X], tr[y]), path, compress=3)
        mb = path.stat().st_size / 1e6
        keep = mb <= MAX_MB
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        print(f"{name:14s} {m:22s} {mb:8.3f} MB  {'kept' if keep else 'TOO LARGE - removed'}")
        if not keep:
            path.unlink()
        lines.append(f"| {name} | {m} | {mb:.2f} | {'yes' if keep else 'no (too large)'} | {sha if keep else '-'} |")
(CKPT / "CHECKPOINTS.md").write_text("\n".join(lines) + "\n")
