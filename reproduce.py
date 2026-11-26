"""One command that reproduces every result of the project:   python reproduce.py
Run from the repository root.  Needs:  pip install -r requirements.txt   (about 10 minutes)."""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [("Generate datasets (data/*.csv)", "generate_data.py"),
         ("Train and compare the six models", "train_models.py"),
         ("Extrapolation test (train W/h<7, test 8-10)", "extrapolation_test.py"),
         ("Repeated runs, learning curve, ablations", "extra_experiments.py"),
         ("Error analysis (percentiles, error by target range)", "error_analysis.py"),
         ("Save model checkpoints", "save_checkpoints.py"),
         ("Predict example single designs", "example_designs.py"),
         ("Draw report figures", "make_report_figure.py"),
         ("Build the LaTeX tables of the report", "make_report_tables.py"),
         ("Write SHA-256 checksums", "make_checksums.py")]
for i, (title, script) in enumerate(STEPS, 1):
    print(f"\n{'=' * 70}\n{i}/{len(STEPS)}  {title}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"\nSTOPPED: {script} failed. Read the error message above.")
    print(f"-- finished {script} in {time.time() - t0:.0f} s")
print("\nAll done. See results/, checkpoints/ and report/.")
