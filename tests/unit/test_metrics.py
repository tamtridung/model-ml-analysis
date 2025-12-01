import pytest
import numpy as np
from ml_insight_analyzer.metrics import calculate_metrics, get_confusion_matrix

def test_calculate_metrics_standard(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    metrics = calculate_metrics(y_true, y_pred, threshold=0.5)
    
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    
    # Based on sample data:
    # y_true: [0, 1, 0, 1, 0, 1, 0, 0, 1, 1] (5 pos, 5 neg)
    # y_pred: [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1, 0.85, 0.95]
    # Threshold 0.5 -> y_pred_binary: [0, 1, 0, 1, 0, 1, 0, 0, 1, 1]
    # Perfect predictions
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0

def test_calculate_metrics_imbalance(imbalanced_data):
    y_true, y_pred = imbalanced_data
    metrics = calculate_metrics(y_true, y_pred, threshold=0.5)
    
    assert "pr_auc" in metrics
    assert "balanced_accuracy" in metrics
    assert "mcc" in metrics

def test_calculate_metrics_single_class():
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0.1, 0.2, 0.3])
    metrics = calculate_metrics(y_true, y_pred)
    
    assert np.isnan(metrics["roc_auc"])
    assert np.isnan(metrics["pr_auc"])
    # Accuracy should be 1.0 if threshold > 0.3
    # With threshold 0.5, predictions are all 0, so accuracy 1.0
    assert metrics["accuracy"] == 1.0

def test_get_confusion_matrix(sample_data_numpy):
    y_true, y_pred = sample_data_numpy
    cm = get_confusion_matrix(y_true, y_pred, threshold=0.5)
    assert cm.shape == (2, 2)
    # Perfect predictions
    # TN=5, FP=0, FN=0, TP=5
    assert cm[0, 0] == 5
    assert cm[0, 1] == 0
    assert cm[1, 0] == 0
    assert cm[1, 1] == 5
