import pytest
import numpy as np
from ml_insight_analyzer.optimization import find_optimal_threshold, calculate_business_value

@pytest.fixture
def sample_data():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    # Probabilities designed to have clear cutoffs
    # 0s: 0.1, 0.2, 0.4
    # 1s: 0.6, 0.8, 0.9
    y_pred_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.4, 0.6])
    return y_true, y_pred_proba

def test_calculate_business_value(sample_data):
    y_true, y_pred_proba = sample_data
    cost_matrix = {'tp': 10, 'fp': -5, 'tn': 2, 'fn': -10}
    
    # Threshold 0.5:
    # Preds: [0, 0, 1, 1, 0, 1] -> Matches Truth exactly
    # TP=3, TN=3, FP=0, FN=0
    # Value = 3*10 + 3*2 = 36
    value = calculate_business_value(y_true, y_pred_proba, 0.5, cost_matrix)
    assert value == 36.0

    # Threshold 0.0: All 1s
    # Preds: [1, 1, 1, 1, 1, 1]
    # TP=3, FP=3, TN=0, FN=0
    # Value = 3*10 + 3*(-5) = 15
    value = calculate_business_value(y_true, y_pred_proba, 0.0, cost_matrix)
    assert value == 15.0

def test_find_optimal_threshold_f1(sample_data):
    y_true, y_pred_proba = sample_data
    # Perfect separation at 0.5
    thresh = find_optimal_threshold(y_true, y_pred_proba, metric="f1")
    # Should be around 0.5 or between 0.4 and 0.6
    assert 0.4 < thresh <= 0.6

def test_find_optimal_threshold_business(sample_data):
    y_true, y_pred_proba = sample_data
    cost_matrix = {'tp': 100, 'fp': -10, 'tn': 0, 'fn': 0}
    # High reward for TP, small penalty for FP -> Should prefer lower threshold to catch all positives
    # But here 0.5 gives perfect separation, so it's still optimal.
    
    # Let's try a case where we want to be very aggressive
    # y_true: [0, 1]
    # y_prob: [0.4, 0.6]
    # If TP=100, FP=-1, we should pick threshold < 0.6 to get the TP.
    # If we pick < 0.4, we get FP. 100 - 1 = 99.
    # If we pick > 0.6, we get FN. 0.
    
    thresh = find_optimal_threshold(y_true, y_pred_proba, metric="business_value", cost_matrix=cost_matrix)
    assert 0.4 < thresh <= 0.6

def test_find_optimal_threshold_error():
    y_true = np.array([0, 1])
    y_pred = np.array([0.2, 0.8])
    with pytest.raises(ValueError):
        find_optimal_threshold(y_true, y_pred, metric="business_value") # Missing cost_matrix

    with pytest.raises(ValueError):
        find_optimal_threshold(y_true, y_pred, metric="unknown_metric")
