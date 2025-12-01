# Data Model: ML Insight Analyzer

## Entities

### 1. InsightAnalyzer
The main stateful class for performing analysis.

**State:**
- `y_true` (np.ndarray): Ground truth binary labels (0/1).
- `y_pred` (np.ndarray): Predicted probabilities (0.0-1.0).
- `dataset_name` (str, optional): Label for the dataset (e.g., "Test Set").

### 2. AnalysisResult
A rich object encapsulating the results of an analysis run.

**Attributes:**
- `metrics` (Dict[str, float]): Key-value pairs of calculated metrics.
- `confusion_matrix` (np.ndarray): 2x2 matrix for a specific threshold.
- `threshold` (float): The threshold used for these results (default 0.5 or optimized).
- `business_value` (float, optional): Calculated profit/loss if cost matrix provided.

**Methods:**
- `to_dict()`: Returns pure dictionary representation.
- `to_frame()`: Returns Pandas DataFrame representation (useful for comparing multiple results).
- `__repr__()`: Pretty-printed summary string.

### 3. CostMatrix
A dictionary defining the financial impact of classification outcomes.

**Structure:**
```python
{
    "tp": float,  # Benefit of True Positive (e.g., 50)
    "tn": float,  # Benefit of True Negative (e.g., 0)
    "fp": float,  # Cost of False Positive (e.g., -10)
    "fn": float   # Cost of False Negative (e.g., -50)
}
```

## Data Flow

1. **Ingestion**: User passes DataFrame/Array -> `InsightAnalyzer` validates and converts to `np.ndarray`.
2. **Analysis**: User calls `get_metrics()` -> System calculates metrics -> Returns `AnalysisResult`.
3. **Optimization**: User calls `optimize_threshold(cost_matrix)` -> System iterates thresholds -> Returns `AnalysisResult` at optimal threshold.
4. **Visualization**: User calls `plot_lift()` -> System calculates bins -> Returns `matplotlib.figure.Figure`.
