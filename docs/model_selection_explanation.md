# Model Selection Explanation (Based on `practical_ml_dl.ipynb` outputs)

## 1) Tabular Regression (Diabetes)
Observed results:
- Linear Regression: RMSE 53.8534, MAE 42.7941, R2 0.4526
- Random Forest Regressor: RMSE 54.8158, MAE 44.4701, R2 0.4329
- Polynomial Regression (deg=2): RMSE 55.6420, MAE 43.5817, R2 0.4156
- MLP Regressor: RMSE 56.9046, MAE 43.0594, R2 0.3888
- Decision Tree Regressor: RMSE 61.8276, MAE 48.7246, R2 0.2785

Why Linear Regression is best here:
- It has the lowest RMSE, so its typical prediction error is smallest on the test set.
- It also has the highest R2 among compared models, so it explains the most variance in this experiment.
- Diabetes dataset is relatively small; simpler models usually generalize better than high-capacity models on limited tabular data.
- More complex models (MLP, trees, polynomial features) can overfit noise when sample size is not large enough.

Why we can justify choosing Linear Regression even if "advanced" models exist:
- Model choice should be metric-driven on unseen data, not complexity-driven.
- If a simpler model gives equal or better test performance, it is preferred due to interpretability, stability, and lower maintenance.
- So "best" means best generalization for this dataset and split, not most sophisticated architecture.

## 2) Image Classification (Digits)
Observed results:
- Small CNN (Keras): Accuracy 0.9806, Macro-F1 0.9802
- MLP Classifier: Accuracy 0.9778, Macro-F1 0.9775
- Random Forest Classifier: Accuracy 0.9722, Macro-F1 0.9717
- Decision Tree Classifier: Accuracy 0.8250, Macro-F1 0.8230

Why CNN is best:
- CNN captures local spatial patterns (edges, strokes, shapes) directly from 2D pixel structure.
- MLP and tree models treat pixels more independently and cannot exploit translation/locality as efficiently.
- Gains are small but consistent in both Accuracy and Macro-F1, so CNN is strongest overall for image data.

## 3) Time-Series Forecasting (Sunspots via lag features)
Observed results:
- MLP Regressor: RMSE 18.5475, MAE 14.9421, R2 0.8730, MAPE 48.1495
- Dense NN (Keras): RMSE 19.3499, MAE 14.6911, R2 0.8617, MAPE 55.2606
- Linear Regression: RMSE 19.7249, MAE 14.9562, R2 0.8563, MAPE 42.1446
- Random Forest Regressor: RMSE 24.3793, MAE 18.0956, R2 0.7805, MAPE 45.5227

Why MLP is best by primary metric:
- Lowest RMSE and highest R2 indicate strongest fit for nonlinear temporal relationships in lag features.
- Sunspot dynamics are cyclic/nonlinear; MLP can model these patterns better than linear regression.

Important nuance:
- Linear Regression has the best MAPE (42.14%), so if relative percentage error is the business priority, linear may be preferred.
- Final model must match the chosen KPI: RMSE-focused => MLP; percentage-error-focused => Linear Regression.

## 4) RMSE/Loss Function Study (Tabular Neural Regressor)
Observed results:
- MSE loss: RMSE 54.3818, MAE 43.7055, R2 0.4418
- MAE loss: RMSE 57.1653, MAE 45.2322, R2 0.3832
- Huber loss: RMSE 57.5304, MAE 46.1952, R2 0.3753
- Log-Cosh loss: RMSE 57.6184, MAE 45.9093, R2 0.3734

Why MSE won here:
- Evaluation metric is RMSE, which directly aligns with minimizing squared errors.
- MSE penalizes large errors strongly, often improving RMSE when outliers are not dominant.
- Robust losses (MAE/Huber/Log-Cosh) are useful with heavy outliers, but they did not improve test RMSE in this run.

## 5) Clear Final Recommendation to Present
- Best tabular model (this notebook): Linear Regression, because it achieved the best RMSE and R2 with strong simplicity and interpretability.
- Best image model: Small CNN, because image data has spatial structure and CNN exploited it best.
- Best time-series model (RMSE criterion): MLP Regressor, because nonlinear lag relationships were captured better.
- Best training loss for this tabular NN experiment: MSE, because test RMSE was best.

## 6) "Why this model, not that model?" one-line defense
- We selected models based on test-set metrics and data characteristics, not on model complexity; therefore a simpler model (Linear Regression) is chosen where it generalizes best, while CNN/MLP are chosen where nonlinear or spatial structure gives measurable gains.
