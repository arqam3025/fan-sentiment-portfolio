"""Run the whole project in order.  .venv\\Scripts\\python.exe run_all.py

Transformer scores are cached in data/processed/cache, so a second run is fast.
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
STEPS = ["00_download_data.py", "01_simulate.py", "02_ingest_privacy.py", "03_validate_models.py",
         "04_topics.py", "05_pipeline.py", "06_timeseries.py", "07_robustness.py", "08_transfer.py"]
for s in STEPS:
    t0 = time.time()
    print(f"\n{'=' * 70}\n{s}\n{'=' * 70}", flush=True)
    r = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / s)], cwd=ROOT)
    if r.returncode:
        sys.exit(f"{s} failed (exit {r.returncode})")
    print(f"[{s} finished in {time.time() - t0:.0f}s]")
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT)
print("\nAll steps done. Results in results/, figures in results/figures/.")
print("Dashboard:  .venv\\Scripts\\streamlit.exe run app\\dashboard.py")
