
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
FIXTURES_PATH = os.path.join(DATA_DIR, "fixtures.csv")

URL = "https://www.football-data.co.uk/fixtures.csv"

LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "F1": "Ligue 1",
    "D1": "Bundesliga",
    "I1": "Serie A",
}

os.makedirs(DATA_DIR, exist_ok=True)

print("Downloading upcoming fixtures...")

df = pd.read_csv(URL, encoding="latin-1")

required = ["Div", "Date", "HomeTeam", "AwayTeam"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns in source: {missing}")

df = df[required].copy()
df = df[df["Div"].isin(LEAGUES)].copy()

df["Date"] = pd.to_datetime(
    df["Date"], dayfirst=True, errors="coerce"
)

df = df.dropna(subset=required)
df = df[df["Date"] >= pd.Timestamp.today().normalize()]

df = df.drop_duplicates(
    subset=["Div", "Date", "HomeTeam", "AwayTeam"]
)

df = df.sort_values(["Date", "Div"])

df.to_csv(FIXTURES_PATH, index=False, date_format="%d/%m/%Y")

print("Fixtures saved:", FIXTURES_PATH)
print("Total fixtures:", len(df))
print("\nFixtures by league:")
print(df["Div"].map(LEAGUES).value_counts())

if df.empty:
    raise ValueError("No upcoming fixtures were downloaded.")

print("\nDownload completed successfully.")
