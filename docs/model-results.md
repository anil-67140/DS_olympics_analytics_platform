# Model results

Test years 2014 to 2016. The full numbers are in [reports/metrics](../reports/metrics).

## Model comparison

![Model comparison](../reports/plots/model_comparison.png)

## Precision-recall, ROC and calibration

![Curves](../reports/plots/curves.png)

## Confusion matrices

![Confusion matrices](../reports/plots/confusion_matrices.png)

## What drives the predictions

![SHAP values](../reports/plots/shap_xgboost.png)

![Permutation importance](../reports/plots/permutation_importance.png)

Country (NOC) and the country's past medal rate in the sport and event matter most. These show what the model relies on, not what causes medals.

[Back to README](../README.md)
