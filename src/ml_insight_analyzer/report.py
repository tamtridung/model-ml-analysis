from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

class AnalysisResult:
    """
    Encapsulates the results of an analysis run.
    """
    def __init__(
        self, 
        metrics: Dict[str, float], 
        confusion_matrix: Optional[np.ndarray] = None, 
        threshold: float = 0.5,
        business_value: Optional[float] = None
    ):
        self.metrics = metrics
        self.confusion_matrix = confusion_matrix
        self.threshold = threshold
        self.business_value = business_value

    def to_dict(self) -> Dict[str, Any]:
        """Return dictionary representation."""
        data = self.metrics.copy()
        data["threshold"] = self.threshold
        if self.business_value is not None:
            data["business_value"] = self.business_value
        return data

    def to_frame(self) -> pd.DataFrame:
        """Return single-row DataFrame representation."""
        return pd.DataFrame([self.to_dict()])

    def __repr__(self) -> str:
        """Pretty-printed summary string."""
        lines = ["Analysis Result:"]
        lines.append(f"  Threshold: {self.threshold:.4f}")
        if self.business_value is not None:
            lines.append(f"  Business Value: {self.business_value:.2f}")
        lines.append("  Metrics:")
        for k, v in self.metrics.items():
            lines.append(f"    {k}: {v:.4f}")
        return "\n".join(lines)
