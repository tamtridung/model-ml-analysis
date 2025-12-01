import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from ml_insight_analyzer.plotting import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_pr_curve,
    plot_calibration_curve
)

@pytest.fixture
def sample_data():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.4, 0.6])
    y_pred = np.array([0, 0, 1, 1, 0, 1])
    return y_true, y_pred, y_pred_proba

@patch("ml_insight_analyzer.plotting.plt")
@patch("ml_insight_analyzer.plotting.sns")
def test_plot_confusion_matrix(mock_sns, mock_plt, sample_data):
    y_true, y_pred, _ = sample_data
    
    # Mock axes
    mock_ax = MagicMock()
    mock_plt.subplots.return_value = (MagicMock(), mock_ax)
    
    ax = plot_confusion_matrix(y_true, y_pred)
    
    assert mock_sns.heatmap.called
    assert ax == mock_ax

@patch("ml_insight_analyzer.plotting.plt")
def test_plot_roc_curve(mock_plt, sample_data):
    y_true, _, y_pred_proba = sample_data
    
    mock_ax = MagicMock()
    mock_plt.subplots.return_value = (MagicMock(), mock_ax)
    
    ax = plot_roc_curve(y_true, y_pred_proba)
    
    assert mock_ax.plot.called
    assert mock_ax.set_title.called

@patch("ml_insight_analyzer.plotting.plt")
def test_plot_pr_curve(mock_plt, sample_data):
    y_true, _, y_pred_proba = sample_data
    
    mock_ax = MagicMock()
    mock_plt.subplots.return_value = (MagicMock(), mock_ax)
    
    ax = plot_pr_curve(y_true, y_pred_proba)
    
    assert mock_ax.plot.called
    assert mock_ax.set_xlabel.called

@patch("ml_insight_analyzer.plotting.plt")
def test_plot_calibration_curve(mock_plt, sample_data):
    y_true, _, y_pred_proba = sample_data
    
    mock_ax = MagicMock()
    mock_plt.subplots.return_value = (MagicMock(), mock_ax)
    
    ax = plot_calibration_curve(y_true, y_pred_proba)
    
    assert mock_ax.plot.called
    assert mock_ax.set_ylabel.called
