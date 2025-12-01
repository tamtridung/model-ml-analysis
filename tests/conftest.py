import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def sample_data_pandas():
    """Returns a tuple of (y_true, y_pred) as Pandas Series."""
    y_true = pd.Series([0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
    y_pred = pd.Series([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1, 0.85, 0.95])
    return y_true, y_pred

@pytest.fixture
def sample_data_numpy():
    """Returns a tuple of (y_true, y_pred) as Numpy arrays."""
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
    y_pred = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.1, 0.85, 0.95])
    return y_true, y_pred

@pytest.fixture
def imbalanced_data():
    """Returns a tuple of (y_true, y_pred) with class imbalance."""
    # 90 negatives, 10 positives
    y_true = np.array([0]*90 + [1]*10)
    # Random predictions
    rng = np.random.default_rng(42)
    y_pred = rng.random(100)
    return y_true, y_pred
