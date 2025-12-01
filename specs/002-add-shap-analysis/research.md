# Research: SHAP Integration & Feature Importance

**Feature**: `002-add-shap-analysis`
**Status**: In Progress

## Unknowns & Decisions

### 1. SHAP Explainer Selection
**Question**: How to robustly select the correct SHAP explainer (Tree, Linear, Kernel) for a given model?
**Research**:
- `shap.Explainer` is the auto-selection interface, but it can be slow or fail if it defaults to KernelExplainer for everything.
- `shap.TreeExplainer`: Fast, for XGBoost, LightGBM, CatBoost, sklearn trees.
- `shap.LinearExplainer`: For linear models.
- `shap.KernelExplainer`: Model-agnostic, slow.
**Decision**:
- Try `shap.Explainer` first as it attempts auto-detection.
- If it fails or is known to be suboptimal for specific types (e.g. sklearn pipelines), we might need custom logic.
- **Strategy**: Use `shap.Explainer(model, X)`. It handles most cases. If `model` is a pipeline, we might need to pass the final estimator and transform X, but for MVP we'll assume `model` is the estimator or `shap` handles it.
- **Fallback**: If `shap.Explainer` fails, catch exception and suggest user check model compatibility.

### 2. Native Feature Importance Extraction
**Question**: How to extract feature importance consistently across different sklearn models?
**Research**:
- Tree models (RF, GBDT): `model.feature_importances_`
- Linear models (Logistic, SVM): `model.coef_` (needs absolute value and mapping to features).
- Pipelines: Need to access the final step.
**Decision**:
- Check for `feature_importances_` first.
- If not found, check for `coef_`. If `coef_` is 2D (n_classes, n_features), take mean/max or specific class. For binary, it's usually (1, n_features).
- If neither, return None or raise error for "Native" mode.

### 3. Plotting Integration
**Question**: How to integrate SHAP plots (which usually use matplotlib/ipython) into our `plotting.py` which returns axes?
**Research**:
- `shap.summary_plot` has `show=False` and `plot_type` arguments. It usually creates its own figure.
- We need to capture the plot or pass an axis if supported.
- **Constraint**: `shap` plotting functions are sometimes rigid.
**Decision**:
- For `shap.summary_plot`, use `show=False` and `matplotlib=True`. It draws on the current figure. We can create a figure/ax before calling it.
- For Feature Importance (bar chart), we will implement our own using `matplotlib` to ensure consistency with `plotting.py` style (returning `ax`).

## Dependencies
- `shap`: Add to `pyproject.toml`.
- `tqdm`: SHAP often uses it.

## Plan Updates
- Update `pyproject.toml` to include `shap`.
- Create `src/ml_insight_analyzer/explainer.py` to handle SHAP logic (separation of concerns).
- Update `InsightAnalyzer` to delegate to `explainer.py`.
