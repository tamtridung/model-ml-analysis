# ML Insight Analyzer

A comprehensive Python module for analyzing binary classification model results, specifically designed for imbalanced datasets and business value optimization.

This project be dev. by `SpecKit Github`.

## Features

- **Comprehensive Metrics**: Calculates standard (Accuracy, F1, ROC-AUC) and imbalance-specific metrics (PR-AUC, Balanced Accuracy, MCC).
- **Business Value Optimization**: Finds the optimal classification threshold based on a custom cost/benefit matrix.
- **Visualization**: Generates Confusion Matrices, ROC Curves, PR Curves, and Calibration Curves.
- **Model Explanation**: Integrates SHAP (SHapley Additive exPlanations) for model interpretability.
- **Feature Importance**: Visualizes feature importance using both native model attributes and SHAP values.
- **Flexible Input**: Accepts Pandas DataFrames/Series, Numpy arrays, or Lists.

## Installation

### Prerequisites
- Python 3.8+
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `shap`

### Install from Source
```bash
git clone https://github.com/yourusername/ml-insight-analyzer.git
cd ml-insight-analyzer
pip install .
```

## Quick Start

```python
from ml_insight_analyzer import InsightAnalyzer
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 1. Prepare Data
# Generate synthetic data
X = np.random.rand(1000, 5)
y = (X[:, 0] + X[:, 1] > 1).astype(int)
feature_names = ['Feature A', 'Feature B', 'Feature C', 'Feature D', 'Feature E']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train Model
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 3. Initialize Analyzer
# Pass model and X_test to enable SHAP and Feature Importance features
analyzer = InsightAnalyzer(
    y_true=y_test, 
    y_pred=y_pred_proba, 
    dataset_name="Demo Model",
    model=model,
    X=X_test,
    feature_names=feature_names
)

# 4. Get Metrics at default threshold
result = analyzer.get_metrics(threshold=0.5)
print("Metrics:", result.metrics)

# 5. Optimize Threshold for Business Value
# Define costs: TP gain=100, FP cost=-10, FN cost=-50
cost_matrix = {'tp': 100, 'fp': -10, 'tn': 0, 'fn': -50}
best_thresh = analyzer.find_best_threshold(metric="business_value", cost_matrix=cost_matrix)
print(f"Optimal Threshold: {best_thresh}")

# 6. Visualizations
import matplotlib.pyplot as plt

# ROC Curve
analyzer.plot_roc_curve()
plt.show()

# Confusion Matrix at optimal threshold
analyzer.plot_confusion_matrix(threshold=best_thresh)
plt.show()

# 7. Model Explanation
# SHAP Summary Plot
analyzer.explain_model(plot_type="dot")
plt.show()

# Feature Importance (SHAP)
analyzer.plot_feature_importance(method="shap", top_n=5)
plt.show()
```

## API Reference

### `InsightAnalyzer`

The main class for analysis.

**Initialization:**
```python
analyzer = InsightAnalyzer(
    y_true,           # Ground truth labels (0/1)
    y_pred,           # Predicted probabilities (0.0-1.0)
    dataset_name="Dataset",
    model=None,       # Optional: Trained model object (required for SHAP)
    X=None,           # Optional: Feature matrix (required for SHAP)
    feature_names=None # Optional: List of feature names
)
```

**Key Methods:**

*   `get_metrics(threshold=0.5)`: Returns a dictionary of metrics including Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Balanced Accuracy, and MCC.
*   `find_best_threshold(metric="f1", cost_matrix=None)`: Finds the threshold that maximizes a specific metric or business value.
*   `plot_roc_curve()`: Plots the Receiver Operating Characteristic curve.
*   `plot_pr_curve()`: Plots the Precision-Recall curve.
*   `plot_calibration_curve()`: Plots the calibration curve (reliability diagram).
*   `plot_confusion_matrix(threshold=0.5)`: Plots the confusion matrix.
*   `explain_model(plot_type="dot")`: Generates a SHAP summary plot. `plot_type` can be "dot", "bar", or "violin".
*   `plot_feature_importance(method="native", top_n=20)`: Plots feature importance. `method` can be "native" (using model attributes like `coef_` or `feature_importances_`) or "shap" (mean absolute SHAP values).

## Metrics Explained

*   **Accuracy**: Overall correctness of predictions.
*   **Precision**: Proportion of positive predictions that were actually correct.
*   **Recall (Sensitivity)**: Proportion of actual positives that were correctly identified.
*   **F1 Score**: Harmonic mean of Precision and Recall.
*   **ROC-AUC**: Area Under the ROC Curve. Measures ability to distinguish between classes.
*   **PR-AUC**: Area Under the Precision-Recall Curve. Better for imbalanced datasets.
*   **Balanced Accuracy**: Arithmetic mean of sensitivity and specificity.
*   **MCC (Matthews Correlation Coefficient)**: Correlation coefficient between observed and predicted binary classifications.

## Contributing

1.  Fork the repository.
2.  Create your feature branch (`git checkout -b feature/amazing-feature`).
3.  Commit your changes (`git commit -m 'Add some amazing feature'`).
4.  Push to the branch (`git push origin feature/amazing-feature`).
5.  Open a Pull Request.

## License

Distributed under the MIT License. See `LICENSE` for more information.
