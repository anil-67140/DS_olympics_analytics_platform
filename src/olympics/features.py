"""Features. History columns only ever use years before the row's own year."""

import numpy as np
import pandas as pd

HISTORY = {"athlete": ["ID"], "noc": ["NOC"], "noc_sport": ["NOC", "Sport"],
           "noc_event": ["NOC", "Event"]}
CATEGORICAL = ["Sex", "Season", "NOC", "Sport", "Event"]
NUMERIC = ["Age", "Height", "Weight", "BMI", "Year", "is_host", "event_entrants",
           "event_nations", "teammates_in_event", "noc_games_entries"] + [
    f"{prefix}_prev_{stat}" for prefix in HISTORY for stat in ("entries", "medals", "rate")]
FEATURES = NUMERIC + CATEGORICAL


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all features to cleaned data (used for training)."""
    out = df.copy()
    parts = []
    for prefix, keys in HISTORY.items():
        g = out.groupby(keys + ["Year"])["won"].agg(["size", "sum"]).sort_index()
        # running total minus the current year = everything strictly before it
        prev = g.groupby(level=list(range(len(keys)))).cumsum() - g
        prev.columns = [f"{prefix}_prev_entries", f"{prefix}_prev_medals"]
        prev[f"{prefix}_prev_rate"] = (
            prev.iloc[:, 1] / prev.iloc[:, 0].replace(0, np.nan)).fillna(0)
        parts.append(out[keys + ["Year"]].join(prev, on=keys + ["Year"]).drop(columns=keys + ["Year"]))
    out = pd.concat([out] + parts, axis=1)
    out["event_entrants"] = out.groupby(["Games", "Event"])["ID"].transform("size")
    out["event_nations"] = out.groupby(["Games", "Event"])["NOC"].transform("nunique")
    out["teammates_in_event"] = out.groupby(["Games", "Event", "NOC"])["ID"].transform("size")
    out["noc_games_entries"] = out.groupby(["Games", "NOC"])["ID"].transform("size")
    out["BMI"] = out["Weight"] / (out["Height"] / 100) ** 2
    return out


def features_for(history: pd.DataFrame, entry: dict) -> pd.DataFrame:
    """Build one feature row for a new entry (used for predictions).

    `entry` holds the start-list facts: ID (None for a debut), NOC, Sport, Event, Sex,
    Season, Year, Age, Height, Weight, is_host and the four entry counts.
    """
    past = history[history["Year"] < entry["Year"]]
    row = {k: v for k, v in entry.items() if k != "ID"}
    for prefix, keys in HISTORY.items():
        mask = np.ones(len(past), dtype=bool)
        for key in keys:
            mask &= (past[key] == entry[key]).to_numpy()
        entries, medals = int(mask.sum()), int(past["won"].to_numpy()[mask].sum())
        row[f"{prefix}_prev_entries"] = entries
        row[f"{prefix}_prev_medals"] = medals
        row[f"{prefix}_prev_rate"] = medals / entries if entries else 0.0
    height, weight = entry.get("Height"), entry.get("Weight")
    row["BMI"] = weight / (height / 100) ** 2 if height and weight else np.nan
    frame = pd.DataFrame([row])[FEATURES]
    frame[NUMERIC] = frame[NUMERIC].astype(float)
    return frame
