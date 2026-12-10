
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
FIXTURES_PATH = os.path.join(DATA_DIR, "fixtures.csv")

SOURCE = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"

LEAGUES = {
    "E0": "ENG_1_premier-league",
    "SP1": "ESP_1_la-liga",
    "F1": "FRA_1_ligue-1",
    "D1": "GER_1_bundesliga",
    "I1": "ITA_1_serie-a",
}

os.makedirs(DATA_DIR, exist_ok=True)

all_fixtures = []

print("Downloading fixtures for the five leagues...")

for code, folder in LEAGUES.items():
    url = f"{SOURCE}/{folder}/fixtures_2627.csv"

    print(f"\nDownloading {code}...")

    df = pd.read_csv(url)

    required = ["date", "home", "away"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing columns for {code}: {missing}. "
            f"Received: {df.columns.tolist()}"
        )

    df = df[required].copy()

    df["Div"] = code
    df["Date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.rename(columns={
        "home": "HomeTeam",
        "away": "AwayTeam"
    })

    df = df[["Div", "Date", "HomeTeam", "AwayTeam"]]
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])

    df = df[
        df["Date"] >= pd.Timestamp.today().normalize()
    ]

    print(f"Upcoming fixtures found: {len(df)}")

    all_fixtures.append(df)

fixtures = pd.concat(all_fixtures, ignore_index=True)

fixtures = fixtures.drop_duplicates(
    subset=["Div", "Date", "HomeTeam", "AwayTeam"]
)

fixtures = fixtures.sort_values(["Date", "Div"])

if fixtures.empty:
    raise ValueError("No upcoming fixtures found in any of the five leagues.")

fixtures.to_csv(
    FIXTURES_PATH,
    index=False,
    date_format="%d/%m/%Y"
)

print("\nFixtures saved:", FIXTURES_PATH)
print("TOTAL FIXTURES:", len(fixtures))
print("\nFIXTURES BY LEAGUE:")
print(fixtures["Div"].map({
    "E0": "Premier League",
    "SP1": "La Liga",
    "F1": "Ligue 1",
    "D1": "Bundesliga",
    "I1": "Serie A"
}).value_counts())

print("\nDownload completed successfully.")
