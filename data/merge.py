"""
STEP 5 - Final Merge & Clean Dataset
======================================
Takes everything built so far and produces one clean model-ready CSV.

What happens here:
  - Drop columns that leak the result or can't be used as features
  - Fill missing values with sensible defaults
  - Confirm the final feature set and target label look correct

Input:  step4_injury_coaching.csv
Output: nfl_final_dataset.csv
"""

import pandas as pd
import numpy as np

df = pd.read_csv("step4_injury_coaching.csv")

print(f"Starting shape: {df.shape}")
print(f"Rows before any filtering: {len(df)}")
print(f"Missing winner values: {df['winner'].isna().sum()}")

# Drop columns that would leak the result or aren't usable as model features
drop_cols = [
    "home_score", "away_score", "score_margin",  # leaks the result
    "game_type",                                   # already encoded as is_playoff
    "gameday",                                     # not a numeric feature
    "home_coach_name", "away_coach_name",          # string, not numeric
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# Drop rows where the target label is missing
df = df[df["winner"].notna()].copy()
print(f"Rows after dropping missing winner: {len(df)}")

# Check how many nulls each row has on average
null_pct_per_row = df.isnull().mean(axis=1)
print(f"Average null % per row: {null_pct_per_row.mean():.2%}")
print(f"Rows with >50% nulls: {(null_pct_per_row > 0.5).sum()}")
print(f"Rows with >80% nulls: {(null_pct_per_row > 0.8).sum()}")

# Only drop rows missing more than 50% of columns (much more lenient)
before = len(df)
df = df[null_pct_per_row <= 0.5].copy()
print(f"Rows dropped for >50% missing: {before - len(df)}")
print(f"Rows remaining: {len(df)}")

# Fill remaining missing numeric values with the column median
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "winner"]
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Final check
print(f"\nFinal shape: {df.shape}")
print(f"Target distribution:\n{df['winner'].value_counts()}")
print(f"Home win rate: {df['winner'].mean():.3f}")
print(f"Missing values remaining: {df.isnull().sum().sum()}")

df.to_csv("nfl_final_dataset.csv", index=False)
print("\nSaved to nfl_final_dataset.csv — ready for modeling!")