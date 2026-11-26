# How to create a clear commit history (hashes and timestamps)

The assignment asks for commits, hashes and commit timestamps. GitHub records these automatically
every time you commit, so the history must be created by your team while you upload the project.
Do **not** upload everything in one commit: use several commits with meaningful messages.

## Suggested commits (one per step; each team member can commit some of them)
| # | What to add | Commit message |
|---|---|---|
| 1 | `README.md`, `.gitignore`, `requirements.txt`, `environment.yml` | Add README and environment files |
| 2 | `src/common.py`, `src/generate_data.py`, `data/` | Add shared code and synthetic dataset generator |
| 3 | `src/train_models.py`, `results/results_*.csv`, `results/figures/` | Add six-model comparison on random split |
| 4 | `src/extrapolation_test.py`, `results/results_extrapolation_*.csv` | Add extrapolation experiment (W/h 8-10 unseen) |
| 5 | `src/extra_experiments.py`, `results/repeated_runs_*.csv`, `results/learning_curve_*.csv`, `results/ablation_*.csv` | Add repeated runs, learning curves and ablations |
| 6 | `src/save_checkpoints.py`, `src/predict_single.py`, `src/example_designs.py`, `checkpoints/` | Add checkpoints and single-design prediction |
| 7 | `reproduce.py`, `REPRODUCIBILITY.md`, `results/checksums_sha256.txt`, `src/make_checksums.py` | Add reproducibility artifacts and one-command script |
| 8 | `report/`, `poster/` | Add CVPR report and project poster |
| 9 | `COMMITS.md`, `report/commit_table.tex` (generated, see below) | Add commit history table |

## Option A: GitHub website (no installation)
For each row: **Add file -> Upload files**, drag the listed files, type the commit message, click **Commit changes**.

## Option B: git on your computer
```
git clone https://github.com/Gayatri322/machine-learning-project
cd machine-learning-project
# copy the files of step 1 into the folder, then:
git add README.md .gitignore requirements.txt environment.yml
git commit -m "Add README and environment files"
git push
# repeat for steps 2, 3, ...
```

## Getting the hashes and timestamps for the report
After the last code commit, run from the repository folder:
```
python scripts/make_commit_table.py
```
This writes `COMMITS.md` (full hashes, UTC timestamps) and `report/commit_table.tex`.
Or copy the output of `git log --pretty=format:"%h %H %aI %s"`.
Send that list to be inserted into the report (Section 7) and recompile it.
