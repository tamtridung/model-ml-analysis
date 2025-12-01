# Quickstart: SHAP Analysis

## Installation

```bash
pip install ml-insight-analyzer[shap]
```

## Usage

```python
from ml_insight_analyzer import InsightAnalyzer
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

# 1. Train a model
X, y = make_classification(n_samples=1000, n_features=10)
model = RandomForestClassifier()
model.fit(X, y)
y_pred_proba = model.predict_proba(X)[:, 1]

# 2. Initialize Analyzer with Model and X
analyzer = InsightAnalyzer(
    y_true=y, 
    y_pred=y_pred_proba, 
    model=model, 
    X=X
)

# 3. Plot Feature Importance (Native)
analyzer.plot_feature_importance(type="native")

# 4. Plot SHAP Summary
analyzer.plot_shap_summary()
```
