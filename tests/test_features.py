import pandas as pd

from olympics.features import FEATURES, NUMERIC, add_features, features_for


def test_no_future_information(data):
    """Changing results from 2012 onwards must not change features up to 2012."""
    changed = data.copy()
    changed.loc[changed.Year >= 2012, "won"] = 1 - changed.loc[changed.Year >= 2012, "won"]
    keep = data.Year <= 2012
    pd.testing.assert_frame_equal(add_features(data).loc[keep, FEATURES],
                                  add_features(changed).loc[keep, FEATURES])


def test_serving_matches_training(data):
    """A prediction must build the same features as training did."""
    full = add_features(data)
    for _, r in full[full.Year == 2016].sample(10, random_state=1).iterrows():
        keys = ["ID", "NOC", "Sport", "Event", "Sex", "Season", "Year", "Age", "Height", "Weight",
                "is_host", "event_entrants", "event_nations", "teammates_in_event",
                "noc_games_entries"]
        served = features_for(data, {k: r[k] for k in keys})
        for column in NUMERIC:
            assert abs(served[column].iloc[0] - r[column]) < 1e-9, column
