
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
    return d.year if d.month >= 7 else d.year - 1

def load_played(folder="data/raw"):
    tables = []
    # Check standard directory as well as the root folder where CSVs are
    csv_files = glob.glob(f"{folder}/*.csv")
    if not csv_files:
        csv_files = glob.glob("*.csv")
    for f in csv_files:
        if f == "data/fixtures.csv":
            continue
        data = pd.read_csv(f, encoding="latin-1").reindex(columns=KEEP)
        tables.append(data.dropna(subset=["FTR", "HomeTeam"]))
    df = pd.concat(tables, ignore_index=True)
    df["League"] = df["Div"].map(LEAGUE_NAMES)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"])
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    return df.sort_values("Date").reset_index(drop=True)

def load_fixtures(path="data/fixtures.csv"):
    if not os.path.exists(path):
        return None
    fx = pd.read_csv(path, encoding="latin-1")
    fx = fx.reindex(columns=["Div", "Date", "HomeTeam", "AwayTeam"])
    fx = fx.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    fx = fx[fx["Div"].isin(LEAGUE_NAMES)].copy()
    fx["League"] = fx["Div"].map(LEAGUE_NAMES)
    fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
    return fx.reset_index(drop=True)

def build_features(df):
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    df["Season"] = df["Date"].apply(season_of)
    df["MatchID"] = df.index

    ratings, h2h_history, current_season = {}, {}, None
    elo_home, elo_away, h2h_games, h2h_winrate, h2h_gd = [], [], [], [], []

    for row in df.itertuples():
        home, away = row.HomeTeam, row.AwayTeam
        has_result = isinstance(row.FTR, str)

        if row.Season != current_season:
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

        if has_result:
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

    home_rows = pd.DataFrame({
        "MatchID": df.MatchID, "Date": df.Date, "Team": df.HomeTeam,
        "GF": df.FTHG, "GA": df.FTAG, "SOT": df.HST, "SOTA": df.AST,
        "Pts": df.FTR.map({"H": 3, "D": 1, "A": 0})})
    away_rows = pd.DataFrame({
        "MatchID": df.MatchID, "Date": df.Date, "Team": df.AwayTeam,
        "GF": df.FTAG, "GA": df.FTHG, "SOT": df.AST, "SOTA": df.HST,
        "Pts": df.FTR.map({"A": 3, "D": 1, "H": 0})})
    long = pd.concat([home_rows, away_rows]).sort_values(["Team", "Date", "MatchID"])

    stats = ["GF", "GA", "SOT", "SOTA", "Pts"]
    form = long.groupby("Team")[stats].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()).add_prefix("form_")
    form_cols = list(form.columns)
    long = long.join(form)

    def attach(d, side, team_col):
        renamed = {c: f"{side}_{c}" for c in form_cols}
        part = long[["MatchID", "Team"] + form_cols].rename(
            columns={"Team": team_col, **renamed})
        return d.merge(part, on=["MatchID", team_col], how="left")

    df = attach(df, "home", "HomeTeam")
    df = attach(df, "away", "AwayTeam")
    return df, ratings

def feature_columns(df):
    cols = ["home_elo", "away_elo", "elo_diff",
            "h2h_games", "h2h_home_winrate", "h2h_avg_gd"]
    cols += [c for c in df.columns
             if c.startswith("home_form_") or c.startswith("away_form_")]
    return cols
