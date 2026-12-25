# 🏅 Olympic Medal Prediction

![CI](https://github.com/anil-67140/DS_olympics_analytics_platform/actions/workflows/ci.yml/badge.svg)

**Question:** before an event starts, what is the probability that an athlete wins a medal in it?

Built on 120 years of Olympic results (1896-2016, 271,116 rows): EDA, leakage-safe feature
engineering, a nine-model comparison, explainability, a dashboard and a REST API.

![Dashboard](reports/dashboard.png)

## Results

XGBoost was chosen on the validation years and then scored on the newest Games (2014-2016).

| Metric (test) | XGBoost | No-skill baseline |
|---|---|---|
| PR-AUC | **0.503** (95% interval 0.483-0.524) | 0.141 |
| ROC-AUC | 0.832 | 0.500 |
| Precision / recall | 0.53 / 0.47 | 0 / 0 |
| Lift in top 10% of picks | 3.9x | about 1x |

| Model | Test PR-AUC |
|---|---|
| XGBoost | 0.503 |
| Random Forest | 0.483 |
| KNN | 0.460 |
| Linear SVM | 0.459 |
| Logistic Regression | 0.456 |
| MLP neural network | 0.449 |
| Decision Tree | 0.408 |
| Gaussian Naive Bayes | 0.375 |
| Baseline | 0.141 |

PR-AUC is the main metric because only about 15% of entries win a medal, so accuracy is misleading.

## How it works

1. **Data:** downloaded from Hugging Face; duplicates and art competitions removed.
2. **Features (27):** athlete, event and country facts, plus medal history from *earlier years only*.
3. **Split by time:** train up to 2008, validate on 2010-2012, test on 2014-2016.
4. **Preprocessing:** median imputation with missing flags, cross-fitted target encoding,
   scaling, all fitted on training data only.
5. **Leakage check:** scrambling future medals must leave past features unchanged.
6. **Explainability:** permutation importance and SHAP values.

## Folder structure

```
├── app/dashboard.py          # Streamlit dashboard: explore, performance, predict
├── api/main.py               # FastAPI prediction service
├── src/olympics/
│   ├── data.py               # download and clean
│   ├── features.py           # features for training and for serving
│   ├── train.py              # retrain the winning model
│   ├── predict.py            # load, score and explain
│   └── queries.sql           # DuckDB analytics queries
├── notebooks/                # Colab notebook: EDA and nine-model comparison
├── reports/                  # results of the Colab run
│   ├── eda/                  # charts and tables
│   ├── metrics/              # every score and every setting tried
│   └── plots/                # curves, confusion matrices, SHAP
├── models/                   # dashboard model (created on first run)
├── tests/                    # leakage, train/serve consistency, API
├── .github/workflows/ci.yml  # lint and tests on every push
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

python -m olympics.train           # downloads the data and trains XGBoost
streamlit run app/dashboard.py     # http://localhost:8501
uvicorn api.main:app               # http://localhost:8000/docs
pytest && ruff check .
```

With Docker:

```bash
docker build -t olympics .
docker run -p 8501:8501 olympics
```

To repeat the full comparison, open the notebook in Google Colab with a T4 GPU and choose
**Run all**. It saves everything to Google Drive.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, DuckDB (SQL), Streamlit, Plotly, FastAPI,
Pydantic, pytest, Ruff, Docker, GitHub Actions.

## Limitations

- The data ends in 2016 and has no current form, injury or qualification information.
- Entry counts are taken from the recorded results and assumed to match the start list.
- The validation years are used for early stopping, the threshold and model choice, so
  validation scores are slightly optimistic. Test years are not used for any of these.
- Tree models overfit: XGBoost scores 0.67 PR-AUC on train and 0.51 on validation.
- Performance varies by sport, from about 0.17 PR-AUC (Snowboarding) to 0.79 (Ice Hockey).
