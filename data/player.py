"""
STEP 3 - Team Identity Encoding
=================================
Instead of player-level stats (which have merge issues we'll fix later),
we encode the home and away team names as numeric features using one-hot encoding.

This lets the model learn that certain franchises historically win or lose
more than their stats alone would suggest — things like coaching culture,
fan/home field effects specific to certain stadiums, and franchise consistency.

Each team becomes a binary column: home_team_KC = 1 means KC is the home team.

Input:  step2_team_stats.csv
Output: step3_player_stats.csv
"""

import pandas as pd

df = pd.read_csv("step2_team_stats.csv")

print(f"Shape before encoding: {df.shape}")
print(f"Unique home teams: {sorted(df['home_team'].unique())}")

# One-hot encode home and away team names
# This gives the model a binary flag for each franchise
home_dummies = pd.get_dummies(df["home_team"], prefix="home_team")
away_dummies = pd.get_dummies(df["away_team"], prefix="away_team")

df = pd.concat([df, home_dummies, away_dummies], axis=1)

print(f"Shape after team encoding: {df.shape}")
print(f"Team columns added: {len(home_dummies.columns) + len(away_dummies.columns)}")

df.to_csv("step3_player_stats.csv", index=False)
print("Saved to step3_player_stats.csv")