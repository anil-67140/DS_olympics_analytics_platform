"""Load the model, score one entry and explain the score."""

import json

import joblib
import pandas as pd
import xgboost

from .data import ROOT
from .train import train

MODEL_DIR = ROOT / "models"


def load_model(history: pd.DataFrame):
    """Use the saved model if there is one, otherwise train it (about a minute or less)."""
    path, meta_path = MODEL_DIR / "best_model.joblib", MODEL_DIR / "metadata.json"
    if path.exists() and meta_path.exists():
        return joblib.load(path), json.loads(meta_path.read_text())
    pipe, meta = train(history)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, path, compress=3)
    meta_path.write_text(json.dumps(meta, indent=2))
    return pipe, meta


def probability(pipe, row: pd.DataFrame) -> float:
    return float(pipe.predict_proba(row)[0, 1])


def explain(pipe, row: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """SHAP contributions (in log-odds) from XGBoost itself."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    contrib = model.get_booster().predict(
        xgboost.DMatrix(prep.transform(row)), pred_contribs=True,
        iteration_range=(0, model.best_iteration + 1))[0, :-1]
    out = pd.DataFrame({"feature": names, "effect": contrib})
    return out.reindex(out.effect.abs().sort_values(ascending=False).index).head(top)
