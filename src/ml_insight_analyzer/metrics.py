from typing import Dict, Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """
    Calculate standard and imbalance-specific metrics.
    
    Args:
        y_true: Binary labels (0/1).
        y_pred: Probabilities (0.0-1.0).
        threshold: Threshold for converting probabilities to binary labels.
        
    Returns:
        Dictionary of metrics.
    """
    # Convert probabilities to binary predictions
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    metrics = {}
    
    # Standard Metrics
    metrics["accuracy"] = accuracy_score(y_true, y_pred_binary)
    # zero_division=0 to handle cases where TP+FP=0 or TP+FN=0
    metrics["precision"] = precision_score(y_true, y_pred_binary, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred_binary, zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred_binary, zero_division=0)
    
    # ROC-AUC requires probabilities, not binary predictions
    # Handle case where only one class is present in y_true
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred)
    else:
        metrics["roc_auc"] = np.nan
        
    # Imbalance Metrics
    if len(np.unique(y_true)) > 1:
        metrics["pr_auc"] = average_precision_score(y_true, y_pred)
    else:
        metrics["pr_auc"] = np.nan
        
    metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred_binary)
    metrics["mcc"] = matthews_corrcoef(y_true, y_pred_binary)
    
    return metrics

def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Generate confusion matrix.
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred_binary)
