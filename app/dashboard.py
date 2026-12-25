"""Streamlit dashboard: streamlit run app/dashboard.py"""

import sys
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olympics.data import HOSTS, load
from olympics.features import features_for
from olympics.predict import explain, load_model, probability

REPORTS = ROOT / "reports"
SQL = dict(block.split("\n", 1) for block in
           (ROOT / "src/olympics/queries.sql").read_text().split("-- name: ")[1:])

st.set_page_config(page_title="Olympic Medal Analytics", page_icon="🏅", layout="wide")


@st.cache_data(show_spinner="Loading data...")
def get_data() -> pd.DataFrame:
    return load()


@st.cache_resource(show_spinner="Preparing the model (first run only)...")
def get_model():
    return load_model(get_data())


def query(name: str, **params) -> pd.DataFrame:
    with duckdb.connect() as con:
        con.register("athletes", get_data())
        return con.execute(SQL[name], params).df()


df = get_data()
st.title("🏅 Olympic Medal Analytics")
explore, performance, predict = st.tabs(["Explore", "Model performance", "Predict"])

with explore:
    left, right = st.columns([1, 3])
    season = left.radio("Season", ["Summer", "Winter"], horizontal=True)
    years = sorted(df.loc[df.Season == season, "Year"].unique().tolist())
    first, last = right.select_slider("Years", options=years, value=(years[0], years[-1]))
    params = {"season": season, "first": first, "last": last}
    trend, medals = query("participation", **params), query("medal_table", **params)

    a, b, c = st.columns(3)
    a.metric(f"Athletes in {last}", f"{trend.athletes.iloc[-1]:,}")
    b.metric(f"Nations in {last}", int(trend.nations.iloc[-1]))
    c.metric(f"Women in {last}", f"{trend.women_pct.iloc[-1]:.0f}%")

    a, b = st.columns(2)
    a.plotly_chart(px.bar(medals, x="NOC", y=["gold", "silver", "bronze"], title="Top countries",
                          color_discrete_sequence=["#d4af37", "#a8a9ad", "#cd7f32"]))
    b.plotly_chart(px.line(trend, x="Year", y=["athletes", "events"], markers=True,
                           title="Growth of the Games"))
    st.dataframe(medals, hide_index=True)

with performance:
    metrics = pd.read_csv(REPORTS / "metrics/all_metrics.csv")
    ci = pd.read_csv(REPORTS / "metrics/confidence_intervals.csv", index_col=0)
    best = metrics.query("model == 'xgboost' and split == 'test'").iloc[0]
    base = metrics.query("model == 'baseline' and split == 'test'").iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Test PR-AUC", f"{best.pr_auc:.3f}", f"+{best.pr_auc - base.pr_auc:.3f} vs no skill")
    b.metric("95% interval", f"{ci.loc['pr_auc', 'low_95']:.3f}-{ci.loc['pr_auc', 'high_95']:.3f}")
    c.metric("Test ROC-AUC", f"{best.roc_auc:.3f}")
    d.metric("Lift in top 10%", f"{best['lift_top10%']:.1f}x")
    st.caption("Results of the nine-model comparison in the Colab notebook (test years 2014-2016).")

    split = st.radio("Split", ["test", "val", "train"], horizontal=True)
    table = metrics[metrics.split == split].sort_values("pr_auc", ascending=False)
    st.plotly_chart(px.bar(table, x="model", y="pr_auc", title=f"PR-AUC ({split})"))
    st.dataframe(table[["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "brier",
                        "fit_seconds"]].round(3), hide_index=True)
    for title, image in [("Curves", "curves"), ("Confusion matrices", "confusion_matrices"),
                         ("What drives the predictions", "shap_xgboost")]:
        with st.expander(title):
            st.image(str(REPORTS / f"plots/{image}.png"))

with predict:
    st.write("Pick an entry from the latest Games in the data. "
             "The model only sees history from earlier years.")
    a, b, c = st.columns(3)
    p_season = a.selectbox("Games season", ["Summer", "Winter"])
    season_rows = df[df.Season == p_season]
    year = int(season_rows.Year.max())
    games = season_rows[season_rows.Year == year]
    sport = b.selectbox("Sport", sorted(games.Sport.unique()))
    event = c.selectbox("Event", sorted(games.loc[games.Sport == sport, "Event"].unique()))
    entrants = games[games.Event == event]
    noc = a.selectbox("Country (NOC)", sorted(entrants.NOC.unique()))
    team = entrants[entrants.NOC == noc]
    names = dict(zip(team.ID, team.Name))
    athlete = b.selectbox("Athlete", [None, *names],
                          format_func=lambda i: "New athlete (no history)" if i is None else names[i])
    person = team[team.ID == athlete].iloc[0] if athlete is not None else None

    def default(column: str, fallback: float) -> int:
        value = person[column] if person is not None else entrants[column].median()
        return int(value) if pd.notna(value) else int(fallback)

    sexes = sorted(entrants.Sex.unique())
    sex = c.selectbox("Sex", sexes, index=sexes.index(person.Sex) if person is not None else 0)
    age = a.slider("Age", 10, 75, default("Age", 25), key=f"age-{athlete}-{event}")
    height = b.slider("Height (cm)", 120, 230, default("Height", 175), key=f"h-{athlete}-{event}")
    weight = c.slider("Weight (kg)", 25, 220, default("Weight", 70), key=f"w-{athlete}-{event}")

    entry = {
        "ID": athlete, "NOC": noc, "Sport": sport, "Event": event, "Sex": sex,
        "Season": p_season, "Year": year, "Age": age, "Height": height, "Weight": weight,
        "is_host": int(HOSTS.get(games.City.iloc[0]) == noc),
        "event_entrants": len(entrants), "event_nations": entrants.NOC.nunique(),
        "teammates_in_event": len(team), "noc_games_entries": int((games.NOC == noc).sum()),
    }
    pipe, meta = get_model()
    row = features_for(df, entry)
    p = probability(pipe, row)
    st.metric(f"Medal probability ({year} {p_season})", f"{p:.1%}")
    st.write("**Likely medal**" if p >= meta["threshold"] else "**Unlikely medal**",
             f"(decision threshold {meta['threshold']:.0%})")
    effects = explain(pipe, row)
    st.plotly_chart(px.bar(effects[::-1], x="effect", y="feature", orientation="h",
                           title="Why: push towards (+) or away from (-) a medal"))
