import pytest
import numpy as np
import pandas as pd
from ml_insight_analyzer.analyzer import InsightAnalyzer
from unittest.mock import MagicMock

def test_analyzer_init_numpy(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    analyzer = InsightAnalyzer(y_true, y_pred)
    assert isinstance(analyzer.y_true, np.ndarray)
    assert isinstance(analyzer.y_pred_proba, np.ndarray)
    assert len(analyzer.y_true) == len(analyzer.y_pred_proba)

def test_analyzer_init_pandas(sample_data_pandas):
    y_true, y_pred = sample_data_pandas
    analyzer = InsightAnalyzer(y_true, y_pred)
    assert isinstance(analyzer.y_true, np.ndarray)
    assert isinstance(analyzer.y_pred_proba, np.ndarray)

def test_analyzer_init_list():
    y_true = [0, 1, 0]
    y_pred = [0.1, 0.9, 0.2]
    analyzer = InsightAnalyzer(y_true, y_pred)
    assert isinstance(analyzer.y_true, np.ndarray)
    assert isinstance(analyzer.y_pred_proba, np.ndarray)

def test_analyzer_shape_mismatch():
    y_true = [0, 1]
    y_pred = [0.1, 0.9, 0.2]
    with pytest.raises(ValueError, match="Shape mismatch"):
        InsightAnalyzer(y_true, y_pred)

def test_analyzer_invalid_values_nan():
    y_true = [0, 1]
    y_pred = [0.1, np.nan]
    with pytest.raises(ValueError, match="contains NaNs"):
        InsightAnalyzer(y_true, y_pred)

def test_analyzer_invalid_values_inf():
    y_true = [0, 1]
    y_pred = [0.1, np.inf]
    with pytest.raises(ValueError, match="contains NaNs"):
        InsightAnalyzer(y_true, y_pred)

def test_analyzer_invalid_range_pred():
    y_true = [0, 1]
    y_pred = [0.1, 1.5]
    with pytest.raises(ValueError, match="must be probabilities"):
        InsightAnalyzer(y_true, y_pred)

def test_analyzer_invalid_labels():
    y_true = [0, 2]
    y_pred = [0.1, 0.9]
    with pytest.raises(ValueError, match="binary labels"):
        InsightAnalyzer(y_true, y_pred)

def test_analyzer_init_with_model_and_X(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    model = MagicMock()
    X = np.random.rand(len(y_true), 2)
    
    analyzer = InsightAnalyzer(y_true, y_pred, model=model, X=X)
    assert analyzer.explainer is not None
    assert analyzer.explainer.model == model

def test_explain_model_delegation(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    model = MagicMock()
    X = np.random.rand(len(y_true), 2)
    
    analyzer = InsightAnalyzer(y_true, y_pred, model=model, X=X)
    analyzer.explainer = MagicMock()
    
    analyzer.explain_model()
    analyzer.explainer.plot_shap_summary.assert_called_once()

def test_explain_model_no_explainer(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    analyzer = InsightAnalyzer(y_true, y_pred)
    
    with pytest.raises(ValueError, match="Model and X must be provided"):
        analyzer.explain_model()

def test_plot_feature_importance_delegation(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    model = MagicMock()
    X = np.random.rand(len(y_true), 2)
    
    analyzer = InsightAnalyzer(y_true, y_pred, model=model, X=X)
    analyzer.explainer = MagicMock()
    
    analyzer.plot_feature_importance()
    analyzer.explainer.plot_feature_importance.assert_called_once()
