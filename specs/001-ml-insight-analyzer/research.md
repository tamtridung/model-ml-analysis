# Research: ML Insight Analyzer

**Feature**: ML Insight Analyzer Module
**Date**: 2025-11-30

## 1. Metric Calculation Strategy

### Decision
Use `scikit-learn.metrics` for all standard and imbalance metrics.

### Rationale
- **Standardization**: `scikit-learn` is the industry standard.
- **Reliability**: Well-tested implementations of complex metrics like ROC-AUC.
- **Performance**: Optimized C-extensions for calculation.

### Implementation Details
- **Standard**: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`.
- **Imbalance**: `average_precision_score` (PR-AUC), `balanced_accuracy_score`, `matthews_corrcoef`.
- **Confusion Matrix**: `confusion_matrix`.

## 2. Threshold Optimization Strategy

### Decision
Brute-force search over a fixed grid of thresholds (default 100 steps).

### Rationale
- **Non-Convexity**: Business value functions (profit/loss) are often non-convex and discontinuous (step functions based on hard classifications). Gradient-based methods may fail.
- **Simplicity**: Easy to implement and debug.
- **Performance**: Vectorized operations in numpy allow evaluating 100-1000 thresholds on 100k rows in milliseconds.

### Alternatives Considered
- **Scipy Optimize**: Overkill and potentially unstable for discrete outcomes.
- **Percentile-based**: Good for "top N" targeting, but less direct for "max profit" optimization.

## 3. Visualization Strategy

### Decision
Implement custom plotting functions using `matplotlib` and `seaborn`.

### Rationale
- **Control**: Full control over styling and layout.
- **Dependency Management**: Avoids adding niche libraries like `scikit-plot` or `yellowbrick` just for 2 charts.
- **Flexibility**: Can return Figure objects for user manipulation.

### Implementation Details
- **Lift Chart**: Calculate lift at deciles (or percentiles). Plot Lift vs. Population %.
- **Cumulative Gain**: Sort by probability, calculate cumulative true positives. Plot % Positives Captured vs. % Population Targeted.

## 4. Data Handling

### Decision
Internal conversion to Numpy arrays, but accept Pandas DataFrame/Series.

### Rationale
- **Performance**: Numpy is faster for numerical operations (metrics, thresholding).
- **UX**: Users prefer passing DataFrames with column names.
- **Validation**: Check for NaNs and infinite values upon ingestion.
