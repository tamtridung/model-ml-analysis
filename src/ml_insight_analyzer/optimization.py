import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, Union
from sklearn.metrics import precision_recall_curve, f1_score, matthews_corrcoef, accuracy_score, confusion_matrix

def calculate_business_value(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float,
    cost_matrix: Dict[str, float]
) -> float:
    """
    Calculate the total business value for a given threshold and cost matrix.
    
    Args:
        y_true: Ground truth labels.
        y_pred_proba: Predicted probabilities.
        threshold: Classification threshold.
        cost_matrix: Dictionary with values for 'tp', 'fp', 'tn', 'fn'.
        
    Returns:
        Total business value (profit/loss).
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    value = (
        tp * cost_matrix.get('tp', 0) +
        fp * cost_matrix.get('fp', 0) +
        tn * cost_matrix.get('tn', 0) +
        fn * cost_matrix.get('fn', 0)
    )
    return float(value)

def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
    cost_matrix: Optional[Dict[str, float]] = None
) -> float:
    """
    Find the optimal classification threshold based on a specific metric or cost matrix.
    
    Args:
        y_true: Ground truth labels (0 or 1).
        y_pred_proba: Predicted probabilities for the positive class.
        metric: Metric to optimize ('f1', 'accuracy', 'mcc', 'business_value').
        cost_matrix: Dictionary with costs/values for 'tp', 'fp', 'tn', 'fn'.
                     Required if metric is 'business_value'.
                     
    Returns:
        Optimal threshold value (float between 0 and 1).
    """
    # Get all unique probability values as potential thresholds
    # Add 0 and 1 to the list of thresholds to check
    thresholds = np.unique(y_pred_proba)
    thresholds = np.append(thresholds, [0.0, 1.0])
    thresholds = np.sort(thresholds)
    
    # For large datasets, we might want to downsample thresholds or use linspace
    if len(thresholds) > 1000:
        thresholds = np.linspace(0, 1, 1001)
        
    best_threshold = 0.5
    best_score = -float('inf')
    
    # Optimization loop
    for thresh in thresholds:
        # Skip 0 and 1 if they are not useful for the specific metric logic (optional, but safe to keep)
        
        y_pred = (y_pred_proba >= thresh).astype(int)
        
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "accuracy":
            score = accuracy_score(y_true, y_pred)
        elif metric == "mcc":
            score = matthews_corrcoef(y_true, y_pred)
        elif metric == "business_value":
            if cost_matrix is None:
                raise ValueError("cost_matrix is required for business_value metric")
            score = calculate_business_value(y_true, y_pred_proba, thresh, cost_matrix)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
            
        if score > best_score:
            best_score = score
            best_threshold = thresh
            
    return float(best_threshold)
