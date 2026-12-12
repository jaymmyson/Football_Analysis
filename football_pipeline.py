# football_pipeline.py
# Reusable building blocks: load results, load fixtures, build features.
# (This is Step 2 + Step 3 packaged as functions.)

import glob
import os
import numpy as np
import pandas as pd

LEAGUE_NAMES = {
    "E0": "Premier League", "SP1": "La Liga", "F1": "Ligue 1",
    "D1": "Bundesliga", "I1": "Serie A",
}
KEEP = ["Div", "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]

START_ELO, K, HOME_ADV, CARRY_OVER = 1500, 20, 65, 0.75


def season_of(d):
    # Aug-Dec 2026 and Jan-May 2027 both belong to season 2026
    return d.year if d.month >= 7 else d.year - 1



def load_played(folder="data/raw"):
    """Read every CSV in the folder and return clean played matches."""

    base = os.path.dirname(os.path.abspath(__file__))
    folder_path = os.path.join(base, folder)

    league_files = [
        "Bundesliga.csv",
        "E0.csv",
        "Laliga.csv",
        "Ligue1.csv",
        "SerieA.csv"
    ]

    files = [
        os.path.join(folder_path, name)
        for name in league_files
        if os.path.isfile(os.path.join(folder_path, name))
    ]

    print("RAW DATA FOLDER:", folder_path)
    print("CSV FILES FOUND:", files)

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in '{folder_path}'"
        )

    tables = []

    for f in files:
        data = pd.read_csv(f, encoding="latin-1")
        print("ORIGINAL COLUMNS:", os.path.basename(f), data.columns.tolist()[:8])
        print("FIRST DIV VALUES:", data.iloc[:3, 0].tolist())

        print("FILE:", os.path.basename(f))
        print("ROWS BEFORE FILTER:", len(data))

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
        .str.replace("ï»¿", "", regex=False)
    )

        data = data.reindex(columns=KEEP)

        played = data.dropna(subset=["FTR", "HomeTeam"])

        print("PLAYED ROWS:", len(played))

        tables.append(played)

    df = pd.concat(tables, ignore_index=True)

    df["Div"] = df["Div"].astype(str).str.strip()
    df["League"] = df["Div"].map(LEAGUE_NAMES)
    print("DIV VALUES:", df["Div"].value_counts(dropna=False).to_dict())
    print("LEAGUE VALUES:", df["League"].value_counts(dropna=False).to_dict())
    print("LEAGUE NAMES MAP:", LEAGUE_NAMES)

    df = df.dropna(subset=["League"])

    df["Date"] = pd.to_datetime(
        df["Date"], dayfirst=True, format="mixed"
    )

    df = df.drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"]
    )

    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)

    return df.sort_values("Date").reset_index(drop=True)


def load_fixtures(path="data/fixtures.csv"):
    """Read upcoming matches (no results yet). Returns None if no file."""
    if not os.path.exists(path):
        return None
    fx = pd.read_csv(path, encoding="latin-1")
    fx = fx.reindex(columns=["Div", "Date", "HomeTeam", "AwayTeam"])
    fx = fx.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    fx = fx[fx["Div"].isin(LEAGUE_NAMES)].copy()      # keep our 5 leagues only
    fx["League"] = fx["Div"].map(LEAGUE_NAMES)
    fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
    return fx.reset_index(drop=True)


def build_features(df):
    """
    df holds PLAYED matches and (optionally) UPCOMING fixtures (FTR is blank).
    Upcoming matches get features from everything played so far,
    but they never change ratings or history (they have no result yet).
    """
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    df["Season"] = df["Date"].apply(season_of)
    df["MatchID"] = df.index

    # ---------- Elo + head-to-head ----------
    ratings, h2h_history, current_season = {}, {}, None
    elo_home, elo_away, h2h_games, h2h_winrate, h2h_gd = [], [], [], [], []

    for row in df.itertuples():
        home, away = row.HomeTeam, row.AwayTeam
        has_result = isinstance(row.FTR, str)      # fixtures have a blank result

        if row.Season != current_season:           # new season: partial reset
            for t in ratings:
                ratings[t] = CARRY_OVER * ratings[t] + (1 - CARRY_OVER) * START_ELO
            current_season = row.Season

        r_home = ratings.get(home, START_ELO)
        r_away = ratings.get(away, START_ELO)
        elo_home.append(r_home)
        elo_away.append(r_away)

        key = tuple(sorted([home, away]))
        past = h2h_history.get(key, [])[-5:]
        gds, wins = [], 0
        for (h, a, hg, ag) in past:
            gd = (hg - ag) if h == home else (ag - hg)
            gds.append(gd)
            wins += gd > 0
        h2h_games.append(len(past))
        h2h_winrate.append(wins / len(past) if past else 0.33)
        h2h_gd.append(np.mean(gds) if past else 0.0)

        if has_result:                             # only learn from real results
            exp_home = 1 / (1 + 10 ** ((r_away - (r_home + HOME_ADV)) / 400))
            actual = {"H": 1.0, "D": 0.5, "A": 0.0}[row.FTR]
            change = K * (actual - exp_home)
            ratings[home] = r_home + change
            ratings[away] = r_away - change
            h2h_history.setdefault(key, []).append((home, away, row.FTHG, row.FTAG))

    df["home_elo"], df["away_elo"] = elo_home, elo_away
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    df["h2h_games"] = h2h_games
    df["h2h_home_winrate"] = h2h_winrate
    df["h2h_avg_gd"] = h2h_gd

    # ---------- Rolling form (last 5 matches) ----------
    
    home_rows = pd.DataFrame({
        "MatchID": df.MatchID,
        "Date": df.Date,
        "Team": df.HomeTeam,
        "GF": df.FTHG,
        "GA": df.FTAG,
        "SOT": df.HST,
        "SOTA": df.AST,
        "Pts": df.FTR.map({"H": 3, "D": 1, "A": 0})
    })

    away_rows = pd.DataFrame({
        "MatchID": df.MatchID,
        "Date": df.Date,
        "Team": df.AwayTeam,
        "GF": df.FTAG,
        "GA": df.FTHG,
        "SOT": df.AST,
        "SOTA": df.HST,
        "Pts": df.FTR.map({"A": 3, "D": 1, "H": 0})
    })

    long = (
        pd.concat([home_rows, away_rows])
        .sort_values(["Team", "Date", "MatchID"])
        .reset_index(drop=True)
    )

    stats = ["GF", "GA", "SOT", "SOTA", "Pts"]

    form = long.groupby("Team")[stats].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    ).add_prefix("form_")

    form_cols = list(form.columns)
    long = long.join(form)

    def attach(d, side, team_col):
        renamed = {c: f"{side}_{c}" for c in form_cols}

        part = long[["MatchID", "Team"] + form_cols].rename(
            columns={"Team": team_col, **renamed}
        )

        print(f"\nChecking {side} team statistics:")
        print("Input rows:", len(d))
        print("Statistics rows:", len(part))
        print(
            "Unique MatchID and team combinations:",
            part[["MatchID", team_col]].drop_duplicates().shape[0]
        )
        print(
            "Duplicate combinations:",
            part.duplicated(["MatchID", team_col]).sum()
        )

        result = d.merge(
            part,
            on=["MatchID", team_col],
            how="left"
        )

        print("Rows after merge:", len(result))

        return result

    df = attach(df, "home", "HomeTeam")
    df = attach(df, "away", "AwayTeam")

    return df, ratings


def feature_columns(features=None):
    """Return the model feature columns in the expected order."""
    return [
        "home_elo",
        "away_elo",
        "elo_diff",
        "h2h_games",
        "h2h_home_winrate",
        "h2h_avg_gd",
        "home_form_GF",
        "home_form_GA",
        "home_form_SOT",
        "home_form_SOTA",
        "home_form_Pts",
        "away_form_GF",
        "away_form_GA",
        "away_form_SOT",
        "away_form_SOTA",
        "away_form_Pts"
    ]
