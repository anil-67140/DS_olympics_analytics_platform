from fastapi.testclient import TestClient

from api import main
from olympics.features import FEATURES, add_features
from olympics.predict import explain
from olympics.train import train

ENTRY = {"NOC": "USA", "Sport": "Sport 0", "Event": "Event 0", "Sex": "M", "Season": "Summer",
         "Year": 2016, "Age": 24, "Height": 180, "Weight": 75, "event_entrants": 20,
         "event_nations": 4, "teammates_in_event": 1, "noc_games_entries": 40}


def test_train_predict_and_serve(data, monkeypatch):
    pipe, meta = train(data)
    row = add_features(data)[FEATURES].tail(1)
    assert 0 <= pipe.predict_proba(row)[0, 1] <= 1
    assert len(explain(pipe, row)) == 8

    monkeypatch.setattr(main, "load", lambda: data)
    monkeypatch.setattr(main, "load_model", lambda history: (pipe, meta))
    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert 0 <= client.post("/predict", json=ENTRY).json()["probability"] <= 1
        assert client.post("/predict", json={**ENTRY, "Age": 5}).status_code == 422
