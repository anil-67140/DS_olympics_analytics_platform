"""Retrain the winning model (XGBoost): python -m olympics.train"""

import json

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from xgboost import XGBClassifier

from .data import ROOT, load
from .features import CATEGORICAL, FEATURES, NUMERIC, add_features

SEED = 42
TRAIN_END, VAL_END = 2008, 2012
# best of the four settings tried in the notebook (reports/metrics/all_trials.csv)
PARAMS = {"learning_rate": 0.05, "max_depth": 5, "min_child_weight": 10}


def split(data):
    return (data[data.Year <= TRAIN_END],
            data[(data.Year > TRAIN_END) & (data.Year <= VAL_END)],
            data[data.Year > VAL_END])


def train(data):
    """Fit on the past, stop early and pick the threshold on validation, score on test."""
    tr, va, te = split(add_features(data))
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), NUMERIC),
        ("cat", make_pipeline(TargetEncoder(target_type="binary", random_state=SEED),
                              StandardScaler()), CATEGORICAL),
    ])
    x_train = prep.fit_transform(tr[FEATURES], tr["won"])
    x_val = prep.transform(va[FEATURES])
    model = XGBClassifier(n_estimators=3000, early_stopping_rounds=100, eval_metric="aucpr",
                          tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, **PARAMS)
    model.fit(x_train, tr["won"], eval_set=[(x_val, va["won"])], verbose=False)
    pipe = Pipeline([("prep", prep), ("model", model)])

    p_val = pipe.predict_proba(va[FEATURES])[:, 1]
    precision, recall, thresholds = precision_recall_curve(va["won"], p_val)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    p_test = pipe.predict_proba(te[FEATURES])[:, 1]
    meta = {
        "model": "xgboost",
        "threshold": float(thresholds[np.argmax(f1[:-1])]),
        "val_pr_auc": float(average_precision_score(va["won"], p_val)),
        "test_pr_auc": float(average_precision_score(te["won"], p_test)),
        "test_roc_auc": float(roc_auc_score(te["won"], p_test)),
    }
    return pipe, meta


def main():
    pipe, meta = train(load())
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(pipe, out / "best_model.joblib", compress=3)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
