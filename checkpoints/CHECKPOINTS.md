# Checkpoints

Models trained on the training split with the settings in `results/best_settings_interp_*.json`. Files above 25 MB are not kept in the repository (GitHub warns above 50 MB); recreate them with `python src/save_checkpoints.py` (training takes a few seconds per model).

| Problem | Model | Size (MB) | Kept in repository | SHA-256 (first 16 characters) |
|---|---|---|---|---|
| microstrip_z0 | Linear regression | 0.00 | yes | 0314ff5eed05796c |
| microstrip_z0 | Polynomial regression | 0.00 | yes | e60d3ea659e4490f |
| microstrip_z0 | Decision tree | 0.22 | yes | c10ff6c2b8631525 |
| microstrip_z0 | Random forest | 31.87 | no (too large) | - |
| microstrip_z0 | SVR (RBF) | 0.01 | yes | 7654472b1d7ca9c3 |
| microstrip_z0 | Neural network | 0.21 | yes | 19163cd56fd3f710 |
| patch_fr | Linear regression | 0.00 | yes | cfc0057e57d32120 |
| patch_fr | Polynomial regression | 0.00 | yes | 0af64bb88357815d |
| patch_fr | Decision tree | 0.25 | yes | dfd09396b61df7a1 |
| patch_fr | Random forest | 33.63 | no (too large) | - |
| patch_fr | SVR (RBF) | 0.02 | yes | 16eb5666fbc60da6 |
| patch_fr | Neural network | 0.15 | yes | 163e364742b93516 |
