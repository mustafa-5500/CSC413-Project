"""Run the whole analysis pipeline in order."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["analyze.py", "make_figures.py", "svg2png.py", "make_report.py", "make_xlsx.py"]

start = time.perf_counter()
for step in STEPS:
    t0 = time.perf_counter()
    print(f"\n=== {step} " + "=" * (58 - len(step)))
    result = subprocess.run([sys.executable, str(HERE / step)], cwd=str(HERE.parents[1]))
    if result.returncode != 0:
        sys.exit(f"FAILED: {step} (exit {result.returncode})")
    print(f"    ok in {time.perf_counter() - t0:.1f}s")

print(f"\nAll steps completed in {time.perf_counter() - start:.1f}s")
print(f"Report:   Analysis{chr(92)}SuperSMS_EDA_report.html")
print(f"Workbook: Analysis{chr(92)}SuperSMS_EDA_tables.xlsx")
