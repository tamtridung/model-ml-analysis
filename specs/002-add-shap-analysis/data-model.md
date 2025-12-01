# Data Model: SHAP Integration

## Entities

### 1. ModelExplainer
A new class responsible for generating explanations.

**Attributes**:
- `model`: The trained model object.
- `X`: The input features (DataFrame or Numpy array).
- `feature_names`: List of feature names (derived from X or auto-generated).
- `explainer`: The initialized SHAP explainer object.
- `shap_values`: Cached SHAP values.

**Methods**:
- `calculate_shap_values()`: Computes and stores SHAP values.
- `get_feature_importance(type="shap")`: Returns feature importance scores.
- `plot_shap_summary()`: Generates summary plot.
- `plot_feature_importance()`: Generates bar chart.

### 2. InsightAnalyzer (Updated)
Updated to hold reference to `ModelExplainer`.

**New Attributes**:
- `explainer`: Instance of `ModelExplainer` (optional).

**New Methods**:
- `explain_model()`: Delegates to `ModelExplainer`.
- `plot_feature_importance()`: Delegates to `ModelExplainer`.

## Data Structures

### SHAP Values
- **Format**: `shap.Explanation` object or `numpy.ndarray`.
- **Dimensions**: (n_samples, n_features).

### Feature Importance
- **Format**: Dictionary or DataFrame `{feature_name: score}`.
