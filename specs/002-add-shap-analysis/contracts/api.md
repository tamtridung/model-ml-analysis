# API Contract: ModelExplainer

## Class: `ModelExplainer`

### `__init__`
```python
def __init__(self, model: Any, X: Union[pd.DataFrame, np.ndarray], feature_names: Optional[List[str]] = None)
```
- **model**: Trained model object.
- **X**: Input features.
- **feature_names**: Optional list of feature names.

### `calculate_shap_values`
```python
def calculate_shap_values(self) -> Any
```
- Returns: SHAP values object (shap.Explanation or numpy array).

### `get_feature_importance`
```python
def get_feature_importance(self, type: str = "native") -> pd.DataFrame
```
- **type**: "native" or "shap".
- Returns: DataFrame with columns ["feature", "importance"].

### `plot_shap_summary`
```python
def plot_shap_summary(self, plot_type: str = "dot", ax: Optional[plt.Axes] = None) -> None
```
- **plot_type**: "dot", "bar", "violin".
- **ax**: Optional matplotlib axes (might not be supported by all shap plots).

### `plot_feature_importance`
```python
def plot_feature_importance(self, type: str = "native", top_n: int = 20, ax: Optional[plt.Axes] = None) -> plt.Axes
```
- **type**: "native" or "shap".
- **top_n**: Number of top features to show.
- Returns: Matplotlib axes.
