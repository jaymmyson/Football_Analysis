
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

df = pd.read_csv(URL, encoding="utf-8-sig")

# Clean column names and handle different capitalisation
df.columns = [
    str(col).replace("\ufeff", "").strip().lower()
    for col in df.columns
]

# Standardise the required column names
column_map = {
    "div": "Div",
    "date": "Date",
    "hometeam": "HomeTeam",
    "awayteam": "AwayTeam",
}

df = df.rename(columns=column_map)

required = ["Div", "Date", "HomeTeam", "AwayTeam"]
missing = [col for col in required if col not in df.columns]

if missing:
    print("Columns received:", df.columns.tolist())
    raise ValueError(f"Missing columns: {missing}")

df = df[required].copy()

print("\nRAW FIXTURE COUNT:", len(df))
print("LEAGUE CODES:", df["Div"].unique())

print("\nSAMPLE DATES:")
print(df["Date"].head(10).to_list())

print("\nCURRENT DATE:")
print(pd.Timestamp.today().normalize())

df["Div"] = df["Div"].astype(str).str.strip()
df = df[df["Div"].isin(LEAGUES)]

df["Date"] = pd.to_datetime(
    df["Date"], dayfirst=True, errors="coerce"
)

df = df.dropna(subset=required)
df = df[df["Date"] >= pd.Timestamp.today().normalize()]

df = df.drop_duplicates(
    subset=["Div", "Date", "HomeTeam", "AwayTeam"]
)

df = df.sort_values(["Date", "Div"])

if df.empty:
    raise ValueError("No upcoming fixtures were found.")

df.to_csv(
    FIXTURES_PATH,
    index=False,
    date_format="%d/%m/%Y"
)

print("Fixtures saved:", FIXTURES_PATH)
print("Total fixtures:", len(df))
print("\nFixtures by league:")
print(df["Div"].map(LEAGUES).value_counts())
print("\nDownload completed successfully.")
