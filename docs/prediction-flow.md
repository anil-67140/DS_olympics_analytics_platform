# Prediction flow

The service rebuilds the history features for a new entry, using only earlier years.

```mermaid
sequenceDiagram
    actor Client
    participant API as FastAPI
    participant F as features_for
    participant M as XGBoost pipeline
    Client->>API: POST /predict
    API->>API: Validate input
    API->>F: Entry and historical data
    F-->>API: One feature row
    API->>M: Score
    M-->>API: Probability
    API-->>Client: probability and medal (yes or no)
```

The answer is "medal" when the probability reaches the saved threshold of about 0.25. A test checks that serving builds the same numeric features as training.

[Back to README](../README.md)
