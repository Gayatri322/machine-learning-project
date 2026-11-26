"""Writes SHA-256 checksums of the data and result files so that a re-run can be compared with the reported run.
Timing files (timing_*.csv) depend on the machine and are not checksummed.
Output: results/checksums_sha256.txt"""
import hashlib
from common import *

files = sorted(DATA.glob("*.csv")) + sorted(RESULTS.glob("results_*.csv")) + sorted(RESULTS.glob("repeated_runs_*.csv"))
with open(RESULTS / "checksums_sha256.txt", "w") as f:
    for p in files:
        f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n")
print("wrote", len(files), "checksums")
