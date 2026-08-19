#!/usr/bin/env python3
"""Reproduce the entire experiment from a clean checkout with one command:

    python run_all.py            # data -> indexes -> runs -> metrics -> figures
    python run_all.py --with-tests   # also run the test suite afterwards
                                     # (tests need the generated dataset)
"""
import subprocess
import sys

STEPS = [
    ["python3", "scripts/prepare_data.py"],
    ["python3", "scripts/build_indexes.py"],
    ["python3", "scripts/run_experiments.py"],
    ["python3", "scripts/evaluate.py"],
    ["python3", "scripts/generate_figures.py"],
]

if __name__ == "__main__":
    for step in STEPS:
        print("\n=== " + " ".join(step) + " ===")
        subprocess.run(step, check=True)
    if "--with-tests" in sys.argv:
        print("\n=== pytest tests/ ===")
        subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                       check=True)
    print("\nAll steps completed. See results/tables/, figures/, and "
          "results/processed/.")
