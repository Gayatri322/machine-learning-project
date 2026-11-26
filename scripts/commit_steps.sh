#!/usr/bin/env bash
# Makes the staged commits described in docs/COMMIT_GUIDE.md, one per step.
# Run from the ROOT of your cloned repository, after copying the project files into it.
#
#   bash scripts/commit_steps.sh          # all steps 1-9
#   bash scripts/commit_steps.sh 1 3      # only steps 1 to 3  (e.g. member A)
#   bash scripts/commit_steps.sh 4 6      # only steps 4 to 6  (e.g. member B)
#   bash scripts/commit_steps.sh 7 9      # only steps 7 to 9  (e.g. member C)
#
# Each member should run their own range on their own computer, logged in to git with
# their own name/email, so the history shows who did what. Pull before you start your range
# (git pull) and push after it (git push).
set -euo pipefail

FROM="${1:-1}"
TO="${2:-9}"

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "Run this inside a git repository (git clone first)."; exit 1; }
echo "Committing as: $(git config user.name) <$(git config user.email)>"
[ -n "$(git config user.name)" ] && [ -n "$(git config user.email)" ] || { echo "Set git user.name and user.email first."; exit 1; }

step () {            # step <number> <message> <paths...>
  local n="$1" msg="$2"; shift 2
  if [ "$n" -lt "$FROM" ] || [ "$n" -gt "$TO" ]; then return; fi
  git add -- "$@"
  if git diff --cached --quiet; then
    echo "Step $n: nothing new to commit, skipped"
  else
    git commit -q -m "$msg"
    echo "Step $n done: $msg"
  fi
}

step 1 "Add README and environment files" \
  README.md .gitignore requirements.txt environment.yml

step 2 "Add shared code and synthetic dataset generator" \
  src/common.py src/generate_data.py data

step 3 "Add six-model comparison on random split" \
  src/train_models.py results/results_microstrip_z0.csv results/results_patch_fr.csv results/figures

step 4 "Add extrapolation experiment (W/h 8-10 unseen)" \
  src/extrapolation_test.py results/results_extrapolation_microstrip_z0.csv results/results_extrapolation_patch_fr.csv \
  results/best_settings_extrap_microstrip_z0.json results/best_settings_extrap_patch_fr.json \
  results/nn_extrapolation_seeds_microstrip_z0.csv results/nn_extrapolation_seeds_patch_fr.csv

step 5 "Add repeated runs, learning curves and ablations" \
  src/extra_experiments.py src/error_analysis.py \
  results/repeated_runs_microstrip_z0.csv results/repeated_runs_patch_fr.csv \
  results/learning_curve_microstrip_z0.csv results/learning_curve_patch_fr.csv \
  results/ablation_inputs_microstrip_z0.csv results/ablation_nn_size_microstrip_z0.csv results/ablation_nn_size_patch_fr.csv \
  results/ablation_poly_degree_microstrip_z0.csv results/ablation_poly_degree_patch_fr.csv \
  results/error_by_target_third_microstrip_z0.csv results/error_by_target_third_patch_fr.csv \
  results/error_percentiles_microstrip_z0.csv results/error_percentiles_patch_fr.csv \
  results/best_settings_interp_microstrip_z0.json results/best_settings_interp_patch_fr.json \
  results/timing_microstrip_z0.csv results/timing_patch_fr.csv

step 6 "Add checkpoints and single-design prediction" \
  src/save_checkpoints.py src/predict_single.py src/example_designs.py checkpoints results/example_designs.csv

step 7 "Add reproducibility artifacts and one-command script" \
  reproduce.py REPRODUCIBILITY.md results/checksums_sha256.txt src/make_checksums.py

step 8 "Add CVPR report and project poster" \
  report poster src/make_report_figure.py src/make_report_tables.py

step 9 "Add commit guide and commit table script" \
  docs scripts

echo
echo "Done. Now run:  git push"
echo "After step 9 is pushed: python scripts/make_commit_table.py, recompile the report, then make the final commit."
