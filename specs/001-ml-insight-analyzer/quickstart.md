# Quickstart: ML Insight Analyzer

## Installation

```bash
pip install ml-insight-analyzer
```

## Basic Usage

```python
import pandas as pd
from ml_insight_analyzer import InsightAnalyzer

# 1. Load Data
df = pd.read_csv("predictions.csv")
y_true = df["target"]
y_pred = df["probability"]

# 2. Initialize Analyzer
analyzer = InsightAnalyzer(y_true, y_pred)

# 3. Get Standard Metrics (at threshold 0.5)
result = analyzer.get_metrics(threshold=0.5)
print(result)
# Output:
# Accuracy: 0.95
# Precision: 0.80
# Recall: 0.75
# F1: 0.77
# ROC-AUC: 0.98
# ...
```

## Business Value Optimization

```python
# Define costs (negative) and benefits (positive)
cost_matrix = {
    "tp": 100,   # Gain from catching a fraudster
    "tn": 0,     # No gain/loss from ignoring a normal user
    "fp": -10,   # Cost of investigating a false alarm
    "fn": -500   # Cost of missing a fraudster
}

# Find optimal threshold
opt_result = analyzer.optimize_threshold(cost_matrix)

print(f"Optimal Threshold: {opt_result.threshold}")
print(f"Max Profit: ${opt_result.business_value}")
```

## Visualization

```python
import matplotlib.pyplot as plt

# Generate Lift Chart
fig_lift = analyzer.plot_lift()
plt.show()

# Generate Cumulative Gain Chart
fig_gain = analyzer.plot_cumulative_gain()
plt.show()
```
