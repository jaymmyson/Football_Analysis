
import datetime as dt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import os

from football_pipeline import load_played, build_features

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")

LOG_PATH = "data/predictions_log.csv"
MODEL_PATH = "models/latest.joblib"

# ------------------------------------------------------------------
# 1. LOADING FUNCTIONS
# ------------------------------------------------------------------
@st.cache_data(ttl=600)
def get_played():
    return load_played()

@st.cache_data(ttl=600)
def get_ratings_table():
    """Current Elo for every team that has played this season."""
    played = get_played()
    _, ratings = build_features(played)

    # Work out where the current season started (1 July of the right year)
    latest = played["Date"].max()
    year = latest.year if latest.month >= 7 else latest.year - 1
    recent = played[played["Date"] >= pd.Timestamp(year=year, month=7, day=1)]

    # Which league does each current team play in?
    team_league = {}
    for r in recent.itertuples():
        team_league[r.HomeTeam] = r.League
        team_league[r.AwayTeam] = r.League

    table = pd.DataFrame(
        [{"Team": t, "League": lg, "Elo": round(ratings[t])}
         for t, lg in team_league.items()]
    )
    return table.sort_values("Elo", ascending=False).reset_index(drop=True)

@st.cache_resource(ttl=600)
def get_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        return None

def get_log():
    try:
        return pd.read_csv(LOG_PATH, parse_dates=["Date"])
    except FileNotFoundError:
        return None

def predict_matchup(home, away, bundle):
    """Predict any hypothetical match using the same pipeline as the weekly script."""
    played = get_played()
    fixture = pd.DataFrame({
        "Date": [pd.Timestamp.today().normalize()],
        "HomeTeam": [home],
        "AwayTeam": [away],
    })                                           # no result yet (FTR is blank)
    combined = pd.concat([played, fixture], ignore_index=True)
    feat, _ = build_features(combined)
    row = feat[feat["FTR"].isna()].iloc[[0]]     # the one match with no result
    model = bundle["model"]
    probs = model.predict_proba(row[bundle["features"]])[0]
    return dict(zip(model.classes_, probs)), row.iloc[0]

# ------------------------------------------------------------------
# 2. PAGE HEADER + SIDEBAR
# ------------------------------------------------------------------
st.title("⚽ Football Predictor")
st.caption("Predicts Premier League, La Liga, Ligue 1, Bundesliga and Serie A. "
           "It learns every week as new results come in.")

bundle = get_model()
log = get_log()

with st.sidebar:
    st.header("Model info")
    if bundle:
        st.write(f"**Last trained:** {bundle['date']}")
        st.write(f"**Trained on:** {bundle['trained_on']:,} matches")
    else:
        st.warning("No model found. Run weekly_update.py first.")
    if st.button("🔄 Reload data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.caption("Probabilities are estimates for information and entertainment, "
               "not guarantees or betting advice.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Predictions", "💪 Team strength", "📈 Report card", "⚔️ Match-up"]
)

# ------------------------------------------------------------------
# 3. TAB 1: UPCOMING PREDICTIONS
# ------------------------------------------------------------------
with tab1:
    if log is None:
        st.info("No predictions yet. Add data/fixtures.csv and run weekly_update.py.")
    else:
        today = pd.Timestamp(dt.date.today())
        upcoming = log[log["Actual"].isna() & (log["Date"] >= today)].copy()

        if upcoming.empty:
            st.info("No upcoming predictions. Update fixtures.csv and run weekly_update.py.")
        else:
            league = st.selectbox(
                "League", ["All"] + sorted(upcoming["League"].unique()))
            if league != "All":
                upcoming = upcoming[upcoming["League"] == league]

            if not upcoming.empty:
                # The model's top pick for each match
                probs = upcoming[["P_A", "P_D", "P_H"]].values      # order: Away, Draw, Home
                best = probs.argmax(axis=1)
                upcoming["Pick"] = [[a, "Draw", h][i] for a, h, i in
                                    zip(upcoming["AwayTeam"], upcoming["HomeTeam"], best)]

                show = pd.DataFrame({
                    "Date": upcoming["Date"].dt.date,
                    "League": upcoming["League"],
                    "Match": upcoming["HomeTeam"] + " vs " + upcoming["AwayTeam"],
                    "Home win": upcoming["P_H"] * 100,
                    "Draw": upcoming["P_D"] * 100,
                    "Away win": upcoming["P_A"] * 100,
                    "Pick": upcoming["Pick"],
                }).sort_values(["Date", "League"])

                pct = st.column_config.ProgressColumn(
                    format="%.0f%%", min_value=0, max_value=100)
                st.dataframe(
                    show, hide_index=True, use_container_width=True,
                    column_config={"Home win": pct, "Draw": pct, "Away win": pct},
                )
            else:
                st.write("No matches found for selected league.")

# ------------------------------------------------------------------
# 4. TAB 2: TEAM STRENGTH (Elo)
# ------------------------------------------------------------------
with tab2:
    ratings_table = get_ratings_table()
    # Filter out NaN values from leagues
    unique_leagues = sorted([lg for lg in ratings_table["League"].unique() if pd.notna(lg)])
    league = st.selectbox(
        "League", ["All"] + unique_leagues, key="elo_league")
    view = ratings_table if league == "All" else ratings_table[ratings_table["League"] == league]

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.dataframe(view, hide_index=True, use_container_width=True)
    with col_b:
        st.bar_chart(view.head(15).set_index("Team")["Elo"])
    st.caption("Elo: 1500 is average. Every result moves a team's rating, and "
               "beating a strong team moves it more.")

# ------------------------------------------------------------------
# 5. TAB 3: REPORT CARD
# ------------------------------------------------------------------
with tab3:
    scored = None if log is None else log.dropna(subset=["Actual"]).copy()

    if scored is None or scored.empty:
        st.info("No graded predictions yet. After this week's games are played, "
                "update your CSVs and run weekly_update.py again.")
    else:
        P = scored[["P_A", "P_D", "P_H"]].values
        P = P / P.sum(axis=1, keepdims=True)
        actual_idx = scored["Actual"].map({"A": 0, "D": 1, "H": 2}).values

        # Log loss per match: -log(probability we gave to what really happened)
        scored["loss"] = -np.log(np.clip(P[np.arange(len(P)), actual_idx], 1e-15, 1))
        scored["correct"] = P.argmax(axis=1) == actual_idx
        scored = scored.sort_values("Date")

        m1, m2, m3 = st.columns(3)
        m1.metric("Matches graded", len(scored))
        m2.metric("Accuracy", f"{scored['correct'].mean():.1%}")
        m3.metric("Log loss", f"{scored['loss'].mean():.4f}",
                  help="Lower is better. 1.0986 = pure guessing (33/33/33).")

        # Running averages over time: are we improving?
        trend = pd.DataFrame({
            "Date": scored["Date"].values,
            "Running accuracy": scored["correct"].expanding().mean().values,
            "Running log loss": scored["loss"].expanding().mean().values,
            "Pure guessing": 1.0986,
        }).set_index("Date")
        st.subheader("Running log loss vs pure guessing")
        st.line_chart(trend[["Running log loss", "Pure guessing"]])
        st.subheader("Running accuracy")
        st.line_chart(trend[["Running accuracy"]])

        with st.expander("See every graded match"):
            st.dataframe(
                scored[["Date", "League", "HomeTeam", "AwayTeam", "Actual",
                        "P_H", "P_D", "P_A", "correct"]],
                hide_index=True, use_container_width=True)

# ------------------------------------------------------------------
# 6. TAB 4: MATCH-UP PREDICTOR
# ------------------------------------------------------------------
with tab4:
    if bundle is None:
        st.info("Train a model first by running weekly_update.py.")
    else:
        table = get_ratings_table()
        # Filter out NaN leagues
        unique_mu_leagues = sorted([lg for lg in table["League"].unique() if pd.notna(lg)])

        # If no explicit leagues remain, just use "All" or fallback
        if unique_mu_leagues:
            league = st.selectbox("League", unique_mu_leagues, key="mu_league")
            teams = sorted(table[table["League"] == league]["Team"])
        else:
            st.write("No leagues found, showing all teams:")
            teams = sorted(table["Team"])

        if teams:
            c1, c2 = st.columns(2)
            home = c1.selectbox("Home team", teams, key="mu_home")
            away = c2.selectbox("Away team", teams, index=min(1, len(teams)-1), key="mu_away")

            if home == away:
                st.warning("Pick two different teams.")
            else:
                if st.button("Predict this match"):
                    with st.spinner("Crunching numbers..."):
                        p, row = predict_matchup(home, away, bundle)

                    r1, r2, r3 = st.columns(3)
                    r1.metric(f"{home} win", f"{p['H']:.0%}")
                    r2.metric("Draw", f"{p['D']:.0%}")
                    r3.metric(f"{away} win", f"{p['A']:.0%}")

                    st.bar_chart(pd.Series(
                        {f"{home} win": p["H"], "Draw": p["D"], f"{away} win": p["A"]}))

                    st.write(f"**Elo:** {home} {row['home_elo']:.0f} vs {away} {row['away_elo']:.0f}  
"
                             f"**Points per game, last 5:** {home} {row['home_form_Pts']:.1f} vs "
                             f"{away} {row['away_form_Pts']:.1f}  
"
                             f"**Previous meetings used:** {int(row['h2h_games'])}")
        else:
            st.warning("No teams available for match-up selection.")
