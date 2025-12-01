# Feature Specification: SHAP Integration & Feature Importance

**Feature Branch**: `002-add-shap-analysis`
**Created**: 2025-11-30
**Status**: Draft
**Input**: "trong module này, tôi muốn tích hợp thêm các tính năng sau: + thư viện SHAP để phân tích các insight từ model và hiểu rõ hơn cách model ra quyết định + thêm plot feature importance"

## Clarifications

### Session 2025-11-30
- Q: Feature Importance Type? → A: **Both**. The system will support plotting both native model importance (if available) and SHAP-based feature importance.
- Q: API Integration? → A: **Add to `__init__`**. The `InsightAnalyzer` class will be updated to accept optional `model` and `X` (features) arguments in its constructor, making it the central hub for both performance and explanation analysis.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - SHAP Model Explanation (Priority: P1)

As a Data Scientist, I want to generate SHAP values and summary plots for my model and dataset, so that I can understand which features are driving the model's predictions globally and locally.

**Why this priority**: This is the core request ("understand how model makes decisions").

**Independent Test**:
- Train a simple model (e.g., XGBoost or Random Forest).
- Call the explanation method with the model and X data.
- Verify that SHAP values are returned and a summary plot is generated.

**Acceptance Scenarios**:

1. **Given** a trained model and input features (X), **When** the SHAP analysis is triggered, **Then** the system calculates SHAP values using the appropriate Explainer.
2. **Given** SHAP values, **When** the summary plot function is called, **Then** a beeswarm plot (or similar summary) is rendered showing feature impact.

---

### User Story 2 - Feature Importance Visualization (Priority: P2)

As a Data Scientist, I want to visualize feature importance as a bar chart, so that I can quickly identify the top contributing features.

**Why this priority**: Provides a high-level view of model drivers, complementing the detailed SHAP analysis.

**Independent Test**:
- Provide a model and dataset.
- Call the feature importance plotting function.
- Verify a bar chart is produced listing features by importance.

**Acceptance Scenarios**:

1. **Given** a trained model (with `feature_importances_` attribute) OR SHAP values, **When** the feature importance plot is requested, **Then** a bar chart is displayed showing the top N features.

---

### Edge Cases

- **Unsupported Models**: What happens if the user passes a model that SHAP doesn't support well? The system should catch exceptions and provide a clear error message or fallback to a generic explainer if possible.
- **Large Datasets**: SHAP calculation can be slow. The system should allow subsampling or warning the user for large datasets.
- **Missing Feature Names**: If X is a numpy array, feature names are missing. The system should generate default names (Feature 0, Feature 1...) or accept a list of names.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST integrate the `shap` library.
- **FR-002**: System MUST provide a method to calculate SHAP values given a model and input data (X). It should attempt to select the efficient Explainer (e.g., `TreeExplainer` for trees, `LinearExplainer` for linear models) or fallback to `KernelExplainer` (with a warning about speed).
- **FR-003**: System MUST provide a method to plot the SHAP summary (beeswarm plot).
- **FR-004**: System MUST provide a method to plot Feature Importance.
    - It MUST support **Native Importance** (using `model.feature_importances_` or `coef_`) if available.
    - It MUST support **SHAP Importance** (mean absolute SHAP values).
    - The user MUST be able to select which type to plot (defaulting to Native if available, else SHAP).
- **FR-005**: The `InsightAnalyzer` class MUST be updated to accept optional `model` and `X` (features) arguments in `__init__`.
    - `model`: The trained sklearn-compatible model object.
    - `X`: The input features (Pandas DataFrame or Numpy array) corresponding to `y_true`/`y_pred`.
    - These inputs are required for SHAP analysis but optional for basic metrics.

### Key Entities *(include if feature involves data)*

- **Model**: The trained machine learning model object (sklearn-compatible).
- **Features (X)**: The input dataframe or array used for prediction.
- **SHAP Values**: The calculated additive feature attributions.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: SHAP analysis runs successfully for standard sklearn models (LogisticRegression, RandomForest) and common libraries (XGBoost) without crashing.
- **SC-002**: Feature importance plots are generated in under 5 seconds for datasets with < 100 features.
- **SC-003**: Visualizations are returned as matplotlib axes/figures for easy integration into notebooks.

## Assumptions

- The user provides a model object that is compatible with SHAP (has `predict` or `predict_proba`).
- The input data `X` matches the format expected by the model.
- For `KernelExplainer`, the user accepts potential performance impact on large datasets.

