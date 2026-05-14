"""
STEP 1 - Game Schedule Backbone
================================
This is the foundation of our dataset. Every other step will join onto this.
We pull every completed NFL game from 2010-2024 and capture the basic game
info, betting lines, and derive our target label (who won).

Output: step1_backbone.csv
"""

import nfl_data_py as nfl
import pandas as pd

YEARS = list(range(2010, 2025))

# Pull all schedules and drop unplayed games
print("Pulling schedules...")
schedules = nfl.import_schedules(YEARS)
df = schedules[schedules["home_score"].notna()].copy()

# Keep only the columns we care about
keep_cols = [
    "game_id", "season", "week", "game_type", "gameday",
    "home_team", "away_team", "home_score", "away_score",
    "home_rest", "away_rest", "roof", "surface", "temp", "wind",
    "spread_line", "total_line", "home_moneyline", "away_moneyline",
]
keep_cols = [c for c in keep_cols if c in df.columns]
df = df[keep_cols].copy()

# Derive our target label and useful game-level features
df["winner"] = (df["home_score"] > df["away_score"]).astype(int)
df["score_margin"] = df["home_score"] - df["away_score"]
df["is_playoff"] = (df["game_type"] != "REG").astype(int)
df["gameday"] = pd.to_datetime(df["gameday"])

# Drop preseason — meaningless for prediction
df = df[df["game_type"] != "PRE"].reset_index(drop=True)
df = df.sort_values(["season", "week", "game_id"]).reset_index(drop=True)

print(f"Total games: {len(df)}")
print(f"Seasons: {df['season'].min()} to {df['season'].max()}")
print(f"Home win rate: {df['winner'].mean():.3f} (expect ~0.57)")

df.to_csv("step1_backbone.csv", index=False)
print("Saved to step1_backbone.csv")