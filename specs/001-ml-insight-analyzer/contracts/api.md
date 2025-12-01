# API Contract: ML Insight Analyzer

## Class: `InsightAnalyzer`

```python
class InsightAnalyzer:
    def __init__(self, y_true: Union[pd.Series, np.ndarray], y_pred: Union[pd.Series, np.ndarray]):
        """
        Initialize the analyzer with ground truth and predictions.
        
        Args:
            y_true: Binary labels (0/1).
            y_pred: Probabilities (0.0-1.0).
        
        Raises:
            ValueError: If shapes mismatch or values are invalid.
        """
        pass

    def get_metrics(self, threshold: float = 0.5) -> AnalysisResult:
        """
        Calculate standard and imbalance metrics at a specific threshold.
        
        Args:
            threshold: Probability threshold for binary classification.
            
        Returns:
            AnalysisResult object containing metrics.
        """
        pass

    def optimize_threshold(self, cost_matrix: Dict[str, float], step: float = 0.01) -> AnalysisResult:
        """
        Find the threshold that maximizes business value.
        
        Args:
            cost_matrix: Dict with keys 'tp', 'tn', 'fp', 'fn'.
            step: Step size for brute-force search (default 0.01).
            
        Returns:
            AnalysisResult object at the optimal threshold.
        """
        pass

    def plot_lift(self, bins: int = 10) -> matplotlib.figure.Figure:
        """
        Generate a Lift Chart.
        
        Args:
            bins: Number of deciles/bins.
            
        Returns:
            Matplotlib Figure object.
        """
        pass

    def plot_cumulative_gain(self) -> matplotlib.figure.Figure:
        """
        Generate a Cumulative Gain Chart.
        
        Returns:
            Matplotlib Figure object.
        """
        pass
```

## Class: `AnalysisResult`

```python
class AnalysisResult:
    def __init__(self, metrics: Dict[str, float], confusion_matrix: np.ndarray, threshold: float):
        pass

    def to_dict(self) -> Dict[str, Any]:
        """Return dictionary representation."""
        pass

    def to_frame(self) -> pd.DataFrame:
        """Return single-row DataFrame representation."""
        pass
```
