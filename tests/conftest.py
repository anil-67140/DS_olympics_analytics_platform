import numpy as np
import pandas as pd
import pytest

from olympics.data import clean


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    """Small fake dataset with the real column names, so tests need no download."""
    rng = np.random.default_rng(0)
    rows = []
    for year in [1996, 2000, 2004, 2008, 2012, 2016]:
        for event in range(8):
            ids = rng.choice(200, 20, replace=False)
            for place, i in enumerate(ids):
                noc = ["USA", "GBR", "CHN", "BRA"][i % 4]
                rows.append({
                    "ID": i, "Name": f"Athlete {i}", "Sex": "MF"[i % 2], "Age": 20 + i % 15,
                    "Height": 160 + i % 35, "Weight": 55 + i % 40, "NOC": noc, "Team": noc,
                    "Games": f"{year} Summer", "Year": year, "Season": "Summer", "City": "London",
                    "Sport": f"Sport {event % 3}", "Event": f"Event {event}",
                    "Medal": ["Gold", "Silver", "Bronze"][place] if place < 3 else None,
                })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def data(raw) -> pd.DataFrame:
    return clean(raw)
