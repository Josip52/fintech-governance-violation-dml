# -*- coding: utf-8 -*-
"""
00_master.py
------------
One-click reproducible master runner for the full empirical pipeline:
  01_fetch_and_clean_data.py -> 02_build_fintech_text_index.py ->
  03_doubleml_baseline.py -> 04_mechanism_heterogeneity.py ->
  05_robustness_pliv.py -> 06_export_tables_figures.py
Logs full stdout/stderr with timestamps to outputs/pipeline_master.log.
"""

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = BASE_DIR / "code"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "pipeline_master.log"

SCRIPTS = [
    "01_fetch_and_clean_data.py",
    "02_build_fintech_text_index.py",
    "03_doubleml_baseline.py",
    "04_mechanism_heterogeneity.py",
    "05_robustness_pliv.py",
    "06_export_tables_figures.py",
]


def main():
    t_all = time.time()
    header = f"=== Pipeline Master Run Started: {datetime.now().isoformat()} ===\n"
    with open(LOG_PATH, "w", encoding="utf-8") as logf:
        logf.write(header)
        print(header, end="")
        for script in SCRIPTS:
            sp = CODE_DIR / script
            t0 = time.time()
            banner = f"\n>>> Running {script} ...\n"
            logf.write(banner)
            print(banner, end="", flush=True)
            proc = subprocess.run(
                [sys.executable, str(sp)],
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            logf.write(proc.stdout)
            logf.flush()
            print(proc.stdout, end="", flush=True)
            if proc.returncode != 0:
                msg = f"\n[ERROR] {script} failed with exit code {proc.returncode}.\n"
                logf.write(msg)
                print(msg, file=sys.stderr)
                sys.exit(proc.returncode)
            done_msg = f"<<< Finished {script} in {time.time() - t0:.1f}s\n"
            logf.write(done_msg)
            print(done_msg, end="", flush=True)

        footer = f"\n=== ALL 6 STEPS COMPLETED SUCCESSFULLY in {time.time() - t_all:.1f}s ===\n"
        logf.write(footer)
        print(footer, end="")


if __name__ == "__main__":
    main()
