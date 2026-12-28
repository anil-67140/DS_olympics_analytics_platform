# Training pipeline

The Colab notebook compares a no-skill baseline with eight models. `train.py` retrains the chosen XGBoost model.

```mermaid
flowchart TD
    F[Features] --> S[Split by year]
    S --> P[Preprocess<br/>impute, target encode, scale]
    P --> M[Train baseline and 8 models<br/>a few settings each]
    M --> V[Pick best setting and model<br/>by validation PR-AUC]
    V --> TH[Pick threshold<br/>by validation F1]
    TH --> T[Score on test years]
    T --> R[Reports: metrics, curves,<br/>SHAP, confidence intervals]
    T --> SM[(Saved pipeline)]
```

[Back to README](../README.md)
