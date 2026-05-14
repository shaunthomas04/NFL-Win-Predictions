"""
STEP 2 - Team Performance Stats
=================================
We add two layers of team performance to each game:
  1. Previous season stats (how good was each team last year overall)
  2. Current season rolling stats (how are they trending the last 4 weeks)

Rolling stats are important because they capture momentum, recent injuries,
and team form going into a specific game rather than lagging full season averages.

Input:  step1_backbone.csv
Output: step2_team_stats.csv
"""

import nfl_data_py as nfl
import pandas as pd

YEARS = list(range(2009, 2025))

backbone = pd.read_csv("step1_backbone.csv", parse_dates=["gameday"])

print("Pulling weekly data...")
schedules = nfl.import_schedules(YEARS)
schedules = schedules[schedules["home_score"].notna()].copy()
schedules = schedules[schedules["game_type"] != "PRE"].copy()

# Build a team-game table where each game appears twice:
# once for the home team and once for the away team
home = schedules[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score"]].copy()
home.columns = ["game_id", "season", "week", "team", "opponent", "pts_scored", "pts_allowed"]

away = schedules[["game_id", "season", "week", "away_team", "home_team", "away_score", "home_score"]].copy()
away.columns = ["game_id", "season", "week", "team", "opponent", "pts_scored", "pts_allowed"]

team_games = pd.concat([home, away]).sort_values(["season", "week"]).reset_index(drop=True)
team_games["won"] = (team_games["pts_scored"] > team_games["pts_allowed"]).astype(int)
team_games["point_diff"] = team_games["pts_scored"] - team_games["pts_allowed"]

# Previous season stats — aggregate full season then shift forward one year
# so 2023 stats become the "previous season" feature for 2024 games
season_agg = team_games.groupby(["season", "team"]).agg(
    win_pct=("won", "mean"),
    pts_scored_pg=("pts_scored", "mean"),
    pts_allowed_pg=("pts_allowed", "mean"),
    point_diff_pg=("point_diff", "mean"),
).reset_index()
season_agg["season"] = season_agg["season"] + 1

# Rolling stats — last 4 games within the current season going into each game
# We shift by 1 so the game itself is not included in its own features
print("Computing rolling stats...")
team_games = team_games.sort_values(["season", "team", "week"])
for col in ["pts_scored", "pts_allowed", "won", "point_diff"]:
    team_games[f"rolling_{col}"] = (
        team_games.groupby(["season", "team"])[col]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    )

rolling_cols = ["game_id", "season", "week", "team",
                "rolling_pts_scored", "rolling_pts_allowed", "rolling_won", "rolling_point_diff"]
rolling_stats = team_games[rolling_cols].copy()

# Attach features for home team
df = backbone.copy()

df = df.merge(
    season_agg.rename(columns={c: f"home_prev_{c}" for c in season_agg.columns if c not in ["season", "team"]}),
    left_on=["season", "home_team"],
    right_on=["season", "team"],
    how="left"
).drop(columns=["team"])

df = df.merge(
    rolling_stats.rename(columns={c: f"home_{c}" for c in rolling_stats.columns if c not in ["game_id", "season", "week", "team"]}),
    left_on=["game_id", "season", "week", "home_team"],
    right_on=["game_id", "season", "week", "team"],
    how="left"
).drop(columns=["team"])

# Attach features for away team
df = df.merge(
    season_agg.rename(columns={c: f"away_prev_{c}" for c in season_agg.columns if c not in ["season", "team"]}),
    left_on=["season", "away_team"],
    right_on=["season", "team"],
    how="left"
).drop(columns=["team"])

df = df.merge(
    rolling_stats.rename(columns={c: f"away_{c}" for c in rolling_stats.columns if c not in ["game_id", "season", "week", "team"]}),
    left_on=["game_id", "season", "week", "away_team"],
    right_on=["game_id", "season", "week", "team"],
    how="left"
).drop(columns=["team"])

print(f"Shape after team stats: {df.shape}")
df.to_csv("step2_team_stats.csv", index=False)
print("Saved to step2_team_stats.csv")