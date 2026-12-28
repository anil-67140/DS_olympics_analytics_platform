# Architecture

The dashboard and the API share one Python package for data, features and predictions.

```mermaid
flowchart LR
    HF[(Hugging Face<br/>dataset)] --> D[data.py<br/>download and clean]
    U([User]) --> ST[Streamlit dashboard]
    C([API client]) --> API[FastAPI]
    ST --> SQL[DuckDB queries]
    SQL --> D
    ST --> P[predict.py<br/>score and explain]
    API --> F[features.py]
    ST --> F
    F --> D
    API --> P
    P --> M[(Saved XGBoost<br/>pipeline)]
    T[train.py] --> M
    R[(Reports from<br/>Colab run)] --> ST
```

[Back to README](../README.md)
