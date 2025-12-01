import pytest
import pandas as pd
import numpy as np
from ml_insight_analyzer import InsightAnalyzer
from sklearn.linear_model import LogisticRegression

def test_basic_workflow(sample_data_pandas):
    y_true, y_pred = sample_data_pandas
    
    # 1. Initialize
    analyzer = InsightAnalyzer(y_true, y_pred, dataset_name="Integration Test")
    
    # 2. Get Metrics
    result = analyzer.get_metrics(threshold=0.5)
    
    # 3. Verify Result
    assert result.threshold == 0.5
    assert result.metrics["accuracy"] == 1.0
    assert result.metrics["roc_auc"] == 1.0
    
    # 4. Export
    data_dict = result.to_dict()
    assert isinstance(data_dict, dict)
    
    df = result.to_frame()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1

def test_imbalanced_workflow(imbalanced_data):
    y_true, y_pred = imbalanced_data
    analyzer = InsightAnalyzer(y_true, y_pred)
    
    result = analyzer.get_metrics(threshold=0.3)
    
    assert "pr_auc" in result.metrics
    assert "balanced_accuracy" in result.metrics
    assert result.threshold == 0.3

def test_shap_workflow():
    # Create simple synthetic data
    X = np.random.rand(100, 5)
    y_true = (X[:, 0] + X[:, 1] > 1).astype(int)
    
    # Train a simple model
    model = LogisticRegression()
    model.fit(X, y_true)
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    # Initialize Analyzer with model and X
    analyzer = InsightAnalyzer(y_true, y_pred_proba, model=model, X=X)
    
    # Run explanation (mocking plotting to avoid GUI issues)
    from unittest.mock import patch
    with patch("matplotlib.pyplot.show"), patch("shap.summary_plot"):
        analyzer.explain_model()
        analyzer.plot_feature_importance(method='shap')
        analyzer.plot_feature_importance(method='native')
    
    assert analyzer.explainer is not None
