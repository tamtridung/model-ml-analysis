import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from ml_insight_analyzer.explainer import ModelExplainer

@pytest.fixture
def sample_data():
    X = np.array([[1, 2], [3, 4], [5, 6]])
    y = np.array([0, 1, 0])
    model = LogisticRegression()
    model.fit(X, y)
    return model, X

def test_explainer_init_numpy(sample_data):
    model, X = sample_data
    explainer = ModelExplainer(model, X)
    
    assert explainer.model == model
    assert np.array_equal(explainer.X, X)
    assert explainer.feature_names == ["Feature 0", "Feature 1"]

def test_explainer_init_pandas(sample_data):
    model, X = sample_data
    df = pd.DataFrame(X, columns=["Age", "Income"])
    explainer = ModelExplainer(model, df)
    
    assert explainer.model == model
    pd.testing.assert_frame_equal(explainer.X, df)
    assert explainer.feature_names == ["Age", "Income"]

def test_explainer_init_custom_names(sample_data):
    model, X = sample_data
    names = ["F1", "F2"]
    explainer = ModelExplainer(model, X, feature_names=names)
    
    assert explainer.feature_names == names

def test_explainer_init_invalid_names(sample_data):
    model, X = sample_data
    names = ["F1"] # Too few
    with pytest.raises(ValueError):
        ModelExplainer(model, X, feature_names=names)

from unittest.mock import MagicMock, patch
import matplotlib.pyplot as plt

# ... existing code ...

@patch("ml_insight_analyzer.explainer.shap")
def test_calculate_shap_values(mock_shap, sample_data):
    model, X = sample_data
    explainer = ModelExplainer(model, X)
    
    # Mock the explainer and its call
    mock_explainer_instance = MagicMock()
    mock_shap.Explainer.return_value = mock_explainer_instance
    mock_shap_values = MagicMock()
    mock_explainer_instance.return_value = mock_shap_values
    
    result = explainer.calculate_shap_values()
    
    assert result == mock_shap_values
    mock_shap.Explainer.assert_called_once_with(model, X)
    mock_explainer_instance.assert_called_once_with(X)
    assert explainer.shap_values == mock_shap_values

@patch("ml_insight_analyzer.explainer.shap")
@patch("ml_insight_analyzer.explainer.plt")
def test_plot_shap_summary(mock_plt, mock_shap, sample_data):
    model, X = sample_data
    explainer = ModelExplainer(model, X)
    
    # Pre-set shap values to avoid calculation
    explainer.shap_values = MagicMock()
    
    explainer.plot_shap_summary()
    
    mock_shap.summary_plot.assert_called_once()
    call_args = mock_shap.summary_plot.call_args
    assert call_args[0][0] == explainer.shap_values
    assert call_args[0][1] is explainer.X
    assert call_args[1]['feature_names'] == explainer.feature_names
    assert call_args[1]['show'] is False

@patch("ml_insight_analyzer.explainer.shap")
@patch("ml_insight_analyzer.explainer.plt")
def test_plot_shap_summary_with_ax(mock_plt, mock_shap, sample_data):
    model, X = sample_data
    explainer = ModelExplainer(model, X)
    explainer.shap_values = MagicMock()
    
    mock_ax = MagicMock()
    explainer.plot_shap_summary(ax=mock_ax)
    
    mock_plt.sca.assert_called_once_with(mock_ax)
    mock_shap.summary_plot.assert_called_once()

def test_get_feature_importance_native_linear(sample_data):
    model, X = sample_data
    # LogisticRegression has coef_
    explainer = ModelExplainer(model, X)
    df = explainer.get_feature_importance(method="native")
    
    assert "feature" in df.columns
    assert "importance" in df.columns
    assert len(df) == 2
    assert df.iloc[0]["importance"] >= df.iloc[1]["importance"]

def test_get_feature_importance_native_tree():
    X = np.array([[1, 2], [3, 4]])
    model = MagicMock()
    model.feature_importances_ = np.array([0.2, 0.8])
    
    explainer = ModelExplainer(model, X)
    df = explainer.get_feature_importance(method="native")
    
    assert df.iloc[0]["feature"] == "Feature 1" # 0.8
    assert df.iloc[0]["importance"] == 0.8

def test_get_feature_importance_shap(sample_data):
    model, X = sample_data
    explainer = ModelExplainer(model, X)
    
    # Mock shap values: (n_samples, n_features)
    # Feature 0: all 1s -> mean 1
    # Feature 1: all 2s -> mean 2
    mock_vals = np.array([[1, 2], [1, 2], [1, 2]])
    explainer.shap_values = mock_vals
    
    df = explainer.get_feature_importance(method="shap")
    
    assert df.iloc[0]["feature"] == "Feature 1"
    assert df.iloc[0]["importance"] == 2.0

@patch("ml_insight_analyzer.explainer.plt")
def test_plot_feature_importance(mock_plt, sample_data):
    model, X = sample_data
    explainer = ModelExplainer(model, X)
    
    # Mock get_feature_importance to avoid calculation
    mock_df = pd.DataFrame({
        "feature": ["F1", "F2"],
        "importance": [0.8, 0.2]
    })
    explainer.get_feature_importance = MagicMock(return_value=mock_df)
    
    mock_ax = MagicMock()
    explainer.plot_feature_importance(ax=mock_ax)
    
    mock_ax.barh.assert_called_once()
    mock_ax.set_title.assert_called_with("Feature Importance (native)")
