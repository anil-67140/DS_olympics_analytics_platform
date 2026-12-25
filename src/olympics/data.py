"""Load and clean the athlete-event data."""

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "athlete_events.csv"
DATA_REPO = "grasimus/olympic-data-analysis"
REQUIRED = {"ID", "Name", "Sex", "Age", "Height", "Weight", "NOC", "Games", "Year",
            "Season", "City", "Sport", "Event", "Medal"}

HOSTS = {
    "Athina": "GRE", "Paris": "FRA", "St. Louis": "USA", "London": "GBR", "Stockholm": "SWE",
    "Antwerpen": "BEL", "Chamonix": "FRA", "Amsterdam": "NED", "Sankt Moritz": "SUI",
    "Lake Placid": "USA", "Los Angeles": "USA", "Berlin": "GER", "Garmisch-Partenkirchen": "GER",
    "Helsinki": "FIN", "Oslo": "NOR", "Melbourne": "AUS", "Cortina d'Ampezzo": "ITA", "Roma": "ITA",
    "Squaw Valley": "USA", "Tokyo": "JPN", "Innsbruck": "AUT", "Mexico City": "MEX",
    "Grenoble": "FRA", "Munich": "FRG", "Sapporo": "JPN", "Montreal": "CAN", "Moskva": "URS",
    "Sarajevo": "YUG", "Calgary": "CAN", "Seoul": "KOR", "Albertville": "FRA", "Barcelona": "ESP",
    "Lillehammer": "NOR", "Atlanta": "USA", "Nagano": "JPN", "Sydney": "AUS",
    "Salt Lake City": "USA", "Torino": "ITA", "Beijing": "CHN", "Vancouver": "CAN",
    "Sochi": "RUS", "Rio de Janeiro": "BRA",
}


def download(path: Path = RAW_PATH) -> None:
    """Download the CSV from Hugging Face."""
    from huggingface_hub import HfApi, hf_hub_download

    for name in HfApi().list_repo_files(DATA_REPO, repo_type="dataset"):
        if name.lower().endswith(".csv"):
            local = hf_hub_download(DATA_REPO, name, repo_type="dataset")
            if REQUIRED <= set(pd.read_csv(local, nrows=5).columns):
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(local, path)
                return
    raise FileNotFoundError(f"No matching CSV found in {DATA_REPO}")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and art competitions, then add the target and host flag."""
    df = raw.drop_duplicates()
    df = df[df["Sport"] != "Art Competitions"].copy()
    df["won"] = df["Medal"].isin(["Gold", "Silver", "Bronze"]).astype(int)
    df["is_host"] = (df["City"].map(HOSTS) == df["NOC"]).astype(int)
    return df.sort_values(["Year", "Season", "Event", "ID"]).reset_index(drop=True)


def load(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        download(path)
    return clean(pd.read_csv(path))
