
# weekly_update.py
# Football Predictor: model training and weekly predictions

import os
import datetime as dt
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from football_pipeline import (
    load_played,
    load_fixtures,
    build_features,
    feature_columns
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "latest.joblib")
LOG_PATH = os.path.join(BASE, "data", "predictions_log.csv")
FIXTURES_PATH = os.path.join(BASE, "data", "fixtures.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)


# --------------------------------------------------
# 2. LOAD HISTORICAL FOOTBALL RESULTS
# --------------------------------------------------

def train_and_predict():

    print("Loading historical football results...")

    played = load_played()

    print(f"Historical matches loaded: {len(played)}")

    # --------------------------------------------------
    # 3. BUILD FEATURES
    # --------------------------------------------------

    print("Calculating Elo, team form and head-to-head...")

    training_data, ratings = build_features(played)

    features = feature_columns(training_data)

    X = training_data[features]
    y = training_data["FTR"]

    if len(training_data) < 100:
        raise ValueError("Not enough historical matches to train the model.")

    if set(y.unique()) != {"H", "D", "A"}:
        raise ValueError(
            "Training data must contain Home wins (H), "
            "Draws (D) and Away wins (A)."
        )

    print(f"Features created: {len(features)}")
    print(f"Training matches: {len(X)}")

    # --------------------------------------------------
    # 4. TRAIN THE MACHINE LEARNING MODEL
    # --------------------------------------------------

    print("Training football prediction model...")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X, y)

    # Save model and information needed by app.py
    bundle = {
        "model": model,
        "features": features,
        "date": dt.datetime.now().strftime("%Y-%m-%d"),
        "trained_on": len(X)
    }

    joblib.dump(bundle, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")

    # --------------------------------------------------
    # 5. LOAD UPCOMING FIXTURES
    # --------------------------------------------------

    print("Loading upcoming fixtures...")

    fixtures = load_fixtures(FIXTURES_PATH)

    log_columns = [
        "Date", "League", "HomeTeam", "AwayTeam",
        "Actual", "P_A", "P_D", "P_H"
    ]

    # Load existing prediction history
    if os.path.exists(LOG_PATH):
        log = pd.read_csv(LOG_PATH, parse_dates=["Date"])

        for col in log_columns:
            if col not in log.columns:
                log[col] = np.nan

        log = log[log_columns].copy()
        log["Actual"] = log["Actual"].replace("", np.nan)
    else:
        log = pd.DataFrame(columns=log_columns)

    # --------------------------------------------------
    # 6. GRADE PREVIOUS PREDICTIONS
    # --------------------------------------------------

    log["Date"] = pd.to_datetime(log["Date"], errors="coerce").dt.normalize()

    results = played[
        ["Date", "League", "HomeTeam", "AwayTeam", "FTR"]
    ].copy()

    results["Date"] = pd.to_datetime(results["Date"]).dt.normalize()

    updated = log.merge(
        results.rename(columns={"FTR": "NewActual"}),
        on=["Date", "League", "HomeTeam", "AwayTeam"],
        how="left"
    )

    updated["Actual"] = updated["Actual"].combine_first(
        updated["NewActual"]
    )

    log = updated.drop(columns=["NewActual"])

    # --------------------------------------------------
    # 7. GENERATE UPCOMING MATCH PREDICTIONS
    # --------------------------------------------------

    if fixtures is None or fixtures.empty:
        print("No fixtures found. Model has been trained.")
    else:

        today = pd.Timestamp.today().normalize()

        fixtures = fixtures[
            fixtures["Date"] >= today
        ].copy()

        if not fixtures.empty:

            # Upcoming matches have no actual result yet.
            # Add the empty result/statistic columns expected
            # by football_pipeline.build_features().

            for col in ["FTR", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]:
                fixtures[col] = np.nan

            print(f"Upcoming fixtures: {len(fixtures)}")

            # Combine played matches and upcoming fixtures
            combined = pd.concat(
                [played, fixtures],
                ignore_index=True,
                sort=False
            )

            all_features, _ = build_features(combined)

            upcoming_features = all_features[
                all_features["FTR"].isna()
            ].copy()

            # Make sure the feature order is identical to training
            probabilities = model.predict_proba(
                upcoming_features[features]
            )

            classes = list(model.classes_)

            new_predictions = []

            for i, row in enumerate(upcoming_features.itertuples()):

                prob = dict(zip(classes, probabilities[i]))

                new_predictions.append({
                    "Date": row.Date,
                    "League": row.League,
                    "HomeTeam": row.HomeTeam,
                    "AwayTeam": row.AwayTeam,
                    "Actual": np.nan,
                    "P_A": prob["A"],
                    "P_D": prob["D"],
                    "P_H": prob["H"]
                })

            new_log = pd.DataFrame(new_predictions)

            # Avoid duplicating fixtures already in the log
            keys = ["Date", "League", "HomeTeam", "AwayTeam"]

            new_log["Date"] = pd.to_datetime(
                new_log["Date"]
            ).dt.normalize()

            existing_keys = set(
                zip(log["Date"], log["League"],
                    log["HomeTeam"], log["AwayTeam"])
            )

            new_log = new_log[
                ~new_log.apply(
                    lambda r: (
                        r["Date"], r["League"],
                        r["HomeTeam"], r["AwayTeam"]
                    ) in existing_keys,
                    axis=1
                )
            ]

            log = pd.concat(
                [log, new_log],
                ignore_index=True
            )

            print(f"New predictions generated: {len(new_log)}")

    # --------------------------------------------------
    # 8. SAVE PREDICTION HISTORY
    # --------------------------------------------------

    log = log.sort_values("Date").reset_index(drop=True)

    log.to_csv(LOG_PATH, index=False)

    print(f"Prediction history saved to: {LOG_PATH}")

    print("--------------------------------")
    print("FOOTBALL PREDICTION UPDATE DONE")
    print("--------------------------------")


# --------------------------------------------------
# 9. RUN THE PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    train_and_predict()
