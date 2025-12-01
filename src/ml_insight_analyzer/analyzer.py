from typing import Union, Dict, Optional, Any, List
import numpy as np
import pandas as pd
from .report import AnalysisResult
from .metrics import calculate_metrics, get_confusion_matrix
from .optimization import find_optimal_threshold
from .plotting import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_pr_curve,
    plot_calibration_curve
)
from .explainer import ModelExplainer
import matplotlib.pyplot as plt

class InsightAnalyzer:
    """
    Main class for analyzing binary classification model predictions.
    """
    def __init__(
        self, 
        y_true: Union[pd.Series, np.ndarray, list], 
        y_pred: Union[pd.Series, np.ndarray, list],
        dataset_name: str = "Dataset",
        model: Any = None,
        X: Union[pd.DataFrame, np.ndarray, None] = None,
        feature_names: Optional[List[str]] = None
    ):
        """
        Initialize the analyzer with ground truth and predictions.
        
        Args:
            y_true: Binary labels (0/1).
            y_pred: Probabilities (0.0-1.0).
            dataset_name: Optional name for the dataset.
            model: Optional trained model object for explanation.
            X: Optional input features for explanation.
            feature_names: Optional list of feature names.
        
        Raises:
            ValueError: If shapes mismatch or values are invalid.
        """
        self.dataset_name = dataset_name
        self.y_true = self._validate_input(y_true, "y_true")
        self.y_pred_proba = self._validate_input(y_pred, "y_pred")
        self.feature_names = feature_names
        
        if self.y_true.shape != self.y_pred_proba.shape:
            raise ValueError(f"Shape mismatch: y_true {self.y_true.shape} != y_pred {self.y_pred_proba.shape}")
            
        # Check for NaNs or Infs
        if not np.isfinite(self.y_true).all():
            raise ValueError("y_true contains NaNs or infinite values.")
        if not np.isfinite(self.y_pred_proba).all():
            raise ValueError("y_pred contains NaNs or infinite values.")
            
        # Check values range
        if not np.all(np.isin(self.y_true, [0, 1])):
            # Allow float 0.0 and 1.0 but warn or just check unique values?
            # Strict check for binary 0/1
            unique_vals = np.unique(self.y_true)
            for v in unique_vals:
                if v not in [0, 1]:
                     raise ValueError("y_true must contain only binary labels (0 and 1).")
        
        if self.y_pred_proba.min() < 0 or self.y_pred_proba.max() > 1:
            raise ValueError("y_pred must be probabilities between 0 and 1.")

        # Initialize Explainer if model and X are provided
        self.explainer = None
        if model is not None and X is not None:
            self.explainer = ModelExplainer(model, X, feature_names)

    def _validate_input(self, data: Union[pd.Series, np.ndarray, list], name: str) -> np.ndarray:
        """Convert input to numpy array."""
        if isinstance(data, (pd.Series, pd.DataFrame)):
            return data.to_numpy().flatten()
        elif isinstance(data, list):
            return np.array(data)
        elif isinstance(data, np.ndarray):
            return data.flatten()
        else:
            raise TypeError(f"{name} must be a list, numpy array, or pandas Series.")

    def get_metrics(self, threshold: float = 0.5) -> AnalysisResult:
        """
        Calculate standard and imbalance metrics at a specific threshold.
        """
        metrics = calculate_metrics(self.y_true, self.y_pred_proba, threshold)
        cm = get_confusion_matrix(self.y_true, self.y_pred_proba, threshold)
        
        return AnalysisResult(
            metrics=metrics,
            confusion_matrix=cm,
            threshold=threshold
        )

    def find_best_threshold(
        self,
        metric: str = "f1",
        cost_matrix: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Find the optimal threshold for the current dataset.
        
        Args:
            metric: Metric to optimize ('f1', 'accuracy', 'mcc', 'business_value').
            cost_matrix: Dictionary with costs for 'tp', 'fp', 'tn', 'fn'.
            
        Returns:
            Optimal threshold value.
        """
        return find_optimal_threshold(self.y_true, self.y_pred_proba, metric, cost_matrix)

    def plot_confusion_matrix(
        self,
        threshold: float = 0.5,
        title: str = "Confusion Matrix",
        cmap: str = "Blues",
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot the confusion matrix for a given threshold.
        """
        y_pred = (self.y_pred_proba >= threshold).astype(int)
        return plot_confusion_matrix(self.y_true, y_pred, title, cmap, ax)

    def plot_roc_curve(
        self,
        title: str = "ROC Curve",
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot the ROC curve.
        """
        return plot_roc_curve(self.y_true, self.y_pred_proba, title, ax)

    def plot_pr_curve(
        self,
        title: str = "Precision-Recall Curve",
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot the Precision-Recall curve.
        """
        return plot_pr_curve(self.y_true, self.y_pred_proba, title, ax)

    def plot_calibration_curve(
        self,
        n_bins: int = 10,
        title: str = "Calibration Curve",
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot the calibration curve.
        """
        return plot_calibration_curve(self.y_true, self.y_pred_proba, n_bins, title, ax)

    def explain_model(self, plot_type: str = "dot", ax: Optional[plt.Axes] = None,
                      feature_names: Optional[List[str]] = None
                      ) -> None:
        """
        Generate SHAP summary plot.
        
        Args:
            plot_type: Type of plot ('dot', 'bar', 'violin').
            ax: Optional matplotlib axes.
            feature_names: Optional list of feature names.
        """
        if self.explainer is None:
            raise ValueError("Model and X must be provided to explain model.")
        
        if feature_names is None:
            feature_names = self.feature_names
        

        self.explainer.plot_shap_summary(plot_type, ax, feature_names)

    def plot_feature_importance(
        self, 
        method: str = "native", 
        top_n: int = 20, 
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot feature importance.
        
        Args:
            method: 'native' or 'shap'.
            top_n: Number of top features to show.
            ax: Optional matplotlib axes.
            
        Returns:
            Matplotlib axes.
        """
        if self.explainer is None:
            raise ValueError("Model and X must be provided to plot feature importance.")
        return self.explainer.plot_feature_importance(method, top_n, ax)
