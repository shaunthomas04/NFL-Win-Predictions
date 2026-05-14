"""
STEP 4 - Injury Proxy & Coaching Data
=======================================
Two things happen in this step:

1. INJURY PROXY via snap count deviation
   We don't have clean injury data historically, but we can detect injuries
   indirectly. When a team's snap count distribution differs significantly
   from their season average, it usually means key players are missing.
   A high deviation score = likely injury impact on the roster.
   Note: snap count data is only available from 2012 onwards.

2. COACHING DATA
   We load a manually built coach lookup CSV (coach_data.csv) that contains
   each head coach per team per season, their career win %, and whether
   they are in their first season with that team.

Input:  step3_player_stats.csv + coach_data.csv
Output: step4_injury_coaching.csv
"""

import nfl_data_py as nfl
import pandas as pd
import numpy as np

SNAP_YEARS = list(range(2012, 2025))  # Snap data only available from 2012

df = pd.read_csv("step3_player_stats.csv")

# Pull snap counts and compute how much each game deviates from the team's
# season average — a high deviation suggests key players were missing
print("Pulling snap counts...")
snaps = nfl.import_snap_counts(SNAP_YEARS)

season_avg = snaps.groupby(["season", "team"])["offense_snaps"].mean().reset_index()
season_avg.columns = ["season", "team", "avg_season_snaps"]

game_avg = snaps.groupby(["season", "week", "team"])["offense_snaps"].mean().reset_index()
game_avg.columns = ["season", "week", "team", "game_avg_snaps"]

snap_dev = game_avg.merge(season_avg, on=["season", "team"], how="left")
snap_dev["snap_deviation"] = (
    np.abs(snap_dev["game_avg_snaps"] - snap_dev["avg_season_snaps"])
    / snap_dev["avg_season_snaps"].replace(0, pd.NA)
)

# Attach snap deviation for home and away teams
for side in ["home", "away"]:
    team_col = f"{side}_team"
    side_snaps = snap_dev[["season", "week", "team", "snap_deviation"]].copy()
    side_snaps.columns = ["season", "week", team_col, f"{side}_snap_deviation"]
    df = df.merge(side_snaps, on=["season", "week", team_col], how="left")

# Load coaching data — manually built from Pro Football Reference
# If the file doesn't exist yet we skip it and continue without coach features
try:
    coaches = pd.read_csv("coach_data.csv")
    for side in ["home", "away"]:
        team_col = f"{side}_team"
        coach_renamed = coaches.copy()
        coach_renamed.columns = ["season", team_col,
                                  f"{side}_coach_name",
                                  f"{side}_coach_win_pct",
                                  f"{side}_coach_games",
                                  f"{side}_is_new_coach"]
        df = df.merge(coach_renamed, on=["season", team_col], how="left")
    print("Coach data merged successfully.")
except FileNotFoundError:
    print("coach_data.csv not found — skipping coach features for now.")

print(f"Shape after injury proxy + coaching: {df.shape}")
df.to_csv("step4_injury_coaching.csv", index=False)
print("Saved to step4_injury_coaching.csv")