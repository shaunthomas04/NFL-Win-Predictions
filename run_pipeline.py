"""
NFL Data Pipeline Runner
=========================
Runs all data building steps in order.
Place this file in your project root (NFLBinaryClassification folder).
"""

import subprocess
import sys
import os

steps = [
    ("Schedule Backbone",    "data/schedule.py"),
    ("Team Stats",           "data/team.py"),
    ("Player Stats",         "data/player.py"),
    ("Injury & Coaching",    "data/injury.py"),
    ("Final Merge",          "data/merge.py"),
]

for name, path in steps:
    print(f"\n{'='*50}")
    print(f"Running: {name} ({path})")
    print(f"{'='*50}")

    result = subprocess.run([sys.executable, path], capture_output=False, text=True)

    if result.returncode != 0:
        print(f"\nERROR: {name} failed. Fix the error above before continuing.")
        sys.exit(1)

    print(f"Completed: {name}")

print("\nAll steps completed! nfl_final_dataset.csv is ready.")