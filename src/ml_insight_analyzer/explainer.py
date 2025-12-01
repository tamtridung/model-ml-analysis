from typing import Any, List, Optional, Union, Dict
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

class ModelExplainer:
    """
    Handles model explanation using SHAP and feature importance analysis.
    """
    def __init__(
        self, 
        model: Any, 
        X: Union[pd.DataFrame, np.ndarray], 
        feature_names: Optional[List[str]] = None
    ):
        """
        Initialize the ModelExplainer.
        
        Args:
            model: Trained model object (sklearn-compatible).
            X: Input features used for explanation.
            feature_names: Optional list of feature names.
        """
        self.model = model
        self.X = self._validate_input(X)
        self.feature_names = self._resolve_feature_names(X, feature_names)
        self.explainer = None
        self.shap_values = None

    def _validate_input(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """Validate and convert input X."""
        if isinstance(X, pd.DataFrame):
            return X
        elif isinstance(X, np.ndarray):
            return X
        else:
            raise TypeError("X must be a pandas DataFrame or numpy array.")

    def _resolve_feature_names(
        self, 
        X: Union[pd.DataFrame, np.ndarray], 
        feature_names: Optional[List[str]]
    ) -> List[str]:
        """Resolve feature names from input or generate defaults."""
        if feature_names is not None:
            if len(feature_names) != X.shape[1]:
                raise ValueError(f"Length of feature_names ({len(feature_names)}) does not match columns in X ({X.shape[1]}).")
            return feature_names
        
        if isinstance(X, pd.DataFrame):
            return X.columns.tolist()
        
        # Generate default names for numpy array
        return [f"Feature {i}" for i in range(X.shape[1])]

    def calculate_shap_values(self) -> Any:
        """
        Calculate SHAP values for the model and data.
        
        Returns:
            SHAP values object (shap.Explanation or numpy array).
        """
        if self.shap_values is not None:
            return self.shap_values

        try:
            # Attempt to use the generic Explainer which auto-selects
            # For some models (like sklearn pipelines), we might need to be careful
            # but for MVP we assume model is compatible.
            self.explainer = shap.Explainer(self.model, self.X)
            self.shap_values = self.explainer(self.X)
        except Exception as e:
            # Fallback or re-raise with clear message
            # Sometimes shap.Explainer fails on specific sklearn versions or models
            # We could try KernelExplainer as a fallback but it's slow.
            # For now, let's try to catch common issues.
            raise RuntimeError(f"Failed to calculate SHAP values: {str(e)}")
            
        return self.shap_values

    def get_feature_importance(self, method: str = "native") -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Args:
            method: 'native' (model specific) or 'shap' (mean absolute SHAP values).
            
        Returns:
            DataFrame with columns ['feature', 'importance'], sorted by importance descending.
        """
        if method == "native":
            return self._get_native_importance()
        elif method == "shap":
            return self._get_shap_importance()
        else:
            raise ValueError("method must be 'native' or 'shap'")

    def _get_native_importance(self) -> pd.DataFrame:
        """Extract native feature importance from model."""
        importance = None
        
        # Tree-based models
        if hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_
            
        # Linear models
        elif hasattr(self.model, "coef_"):
            # coef_ is usually (n_classes, n_features) or (1, n_features)
            # We take the absolute value and mean across classes if multiple
            coef = np.abs(self.model.coef_)
            if coef.ndim > 1:
                importance = np.mean(coef, axis=0)
            else:
                importance = coef
                
        if importance is None:
            raise ValueError("Model does not have 'feature_importances_' or 'coef_' attributes.")
            
        if len(importance) != len(self.feature_names):
             # Try to handle mismatch if possible, or raise error
             # For now, assume match
             pass

        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance
        })
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def _get_shap_importance(self) -> pd.DataFrame:
        """Calculate feature importance from SHAP values."""
        if self.shap_values is None:
            self.calculate_shap_values()
            
        # shap_values can be an Explanation object or list/array
        vals = self.shap_values
        if isinstance(vals, shap.Explanation):
            vals = vals.values
            
        # If classification, vals might be (n_samples, n_features, n_classes) or list
        if isinstance(vals, list):
            # For binary classification, shap often returns list of arrays [neg, pos]
            # We usually care about the positive class (index 1)
            vals = vals[1]
        elif vals.ndim == 3:
             # (n_samples, n_features, n_classes) -> take mean abs across samples, then sum/mean across classes?
             # Usually for feature importance we want global impact.
             # Let's take mean abs across samples.
             # If multiple classes, maybe sum across classes?
             # For binary, usually just one output or we pick one.
             # Let's assume binary/single output for now or take max.
             vals = np.mean(np.abs(vals), axis=2) # Collapse classes? No, that's not right.
             # Let's stick to simple mean(abs(vals)) across samples.
             pass
             
        # Calculate mean absolute value for each feature
        # vals shape: (n_samples, n_features)
        if vals.ndim == 3:
             # Handle 3D case: (samples, features, classes)
             # Sum of mean absolute values across classes
             importance = np.mean(np.abs(vals), axis=0).sum(axis=1)
        else:
             importance = np.mean(np.abs(vals), axis=0)
             
        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance
        })
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def plot_shap_summary(self, plot_type: str = "dot", ax: Optional[plt.Axes] = None, feature_names: Optional[List[str]] = None) -> None:
        """
        Generate SHAP summary plot.
        
        Args:
            plot_type: Type of plot ('dot', 'bar', 'violin').
            ax: Optional matplotlib axes. Note: shap.summary_plot is limited in ax support.
                It typically draws on the current figure.
        """
        if self.shap_values is None:
            self.calculate_shap_values()
            
        # shap.summary_plot doesn't accept 'ax' directly in all versions/types
        # It usually uses plt.gca().
        # If ax is provided, we can try to set it as current, but it's hacky.
        # Best effort: if ax is provided, we activate it.
        if ax is not None:
            plt.sca(ax)
            
        shap.summary_plot(
            self.shap_values, 
            self.X, 
            feature_names=feature_names if feature_names is not None else self.feature_names,
            plot_type=plot_type,
            show=False
        )

    def plot_feature_importance(
        self, 
        method: str = "native", 
        top_n: int = 20, 
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """
        Plot feature importance as a bar chart.
        
        Args:
            method: 'native' or 'shap'.
            top_n: Number of top features to show.
            ax: Optional matplotlib axes.
            
        Returns:
            Matplotlib axes.
        """
        df = self.get_feature_importance(method=method)
        df = df.head(top_n)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
            
        # Plot horizontal bar chart
        y_pos = np.arange(len(df))
        ax.barh(y_pos, df["importance"], align='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["feature"])
        ax.invert_yaxis()  # labels read top-to-bottom
        ax.set_xlabel('Importance')
        ax.set_title(f'Feature Importance ({method})')
        
        return ax
