
import os
import pandas as pd

BASE = "/content/Football_Analysis"
RAW_DIR = os.path.join(BASE, "data", "raw")

LEAGUES = {
    "E0": "E0.csv",
    "SP1": "Laliga.csv",
    "F1": "Ligue1.csv",
    "D1": "Bundesliga.csv",
    "I1": "SerieA.csv"
}

SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]

for code, filename in LEAGUES.items():

    filepath = os.path.join(RAW_DIR, filename)

    print(f"\nUpdating {filename}...")

    # Load existing data without removing columns
    old = pd.read_csv(filepath, encoding="latin-1")
    old.columns = old.columns.astype(str).str.replace("ï»¿", "", regex=False).str.replace("\ufeff", "", regex=False).str.strip()

    new_tables = []

    # Download completed results for each season
    for season in SEASONS:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"

        try:
            new = pd.read_csv(url, encoding="utf-8-sig")
            new.columns = new.columns.astype(str).str.replace("ï»¿", "", regex=False).str.replace("\ufeff", "", regex=False).str.strip()
            new_tables.append(new)
            print(f"Downloaded season {season}: {len(new)} rows")

        except Exception as e:
            print(f"Could not download {season}: {e}")

    if not new_tables:
        print("No new data downloaded. Existing file left unchanged.")
        continue

    # Combine old and new data, preserving all columns
    combined = pd.concat([old] + new_tables, ignore_index=True, sort=False)

    # Standardise dates
    combined["Date"] = pd.to_datetime(
        combined["Date"],
        dayfirst=True,
        format="mixed",
        errors="coerce"
    )

    # Keep completed matches only
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    combined = combined.dropna(subset=required)

    # Remove duplicate matches
    combined = combined.drop_duplicates(
        subset=["Date", "Div", "HomeTeam", "AwayTeam"],
        keep="last"
    )

    # Sort by date
    combined = combined.sort_values("Date").reset_index(drop=True)

    # Save dates in a format the pipeline can read
    combined["Date"] = combined["Date"].dt.strftime("%d/%m/%Y")

    # Save the updated file
    combined.to_csv(filepath, index=False)

    print(f"Saved {filename}: {len(combined)} completed matches")
    print(f"Columns preserved: {len(combined.columns)}")

print("\nHistorical results update completed.")
