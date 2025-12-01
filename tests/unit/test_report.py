import pytest
import numpy as np
import pandas as pd
from ml_insight_analyzer.report import AnalysisResult

def test_analysis_result_initialization():
    metrics = {"accuracy": 0.9}
    result = AnalysisResult(metrics=metrics)
    assert result.metrics == metrics
    assert result.threshold == 0.5
    assert result.confusion_matrix is None
    assert result.business_value is None

def test_analysis_result_to_dict():
    metrics = {"accuracy": 0.9, "f1": 0.8}
    result = AnalysisResult(metrics=metrics, threshold=0.6, business_value=100.0)
    data = result.to_dict()
    assert data["accuracy"] == 0.9
    assert data["f1"] == 0.8
    assert data["threshold"] == 0.6
    assert data["business_value"] == 100.0

def test_analysis_result_to_frame():
    metrics = {"accuracy": 0.9}
    result = AnalysisResult(metrics=metrics)
    df = result.to_frame()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.iloc[0]["accuracy"] == 0.9
    assert df.iloc[0]["threshold"] == 0.5

def test_analysis_result_repr():
    metrics = {"accuracy": 0.9}
    result = AnalysisResult(metrics=metrics, business_value=50.0)
    repr_str = repr(result)
    assert "Analysis Result:" in repr_str
    assert "Threshold: 0.5000" in repr_str
    assert "Business Value: 50.00" in repr_str
    assert "accuracy: 0.9000" in repr_str
