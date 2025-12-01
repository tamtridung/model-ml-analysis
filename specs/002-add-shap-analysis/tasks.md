# Tasks: SHAP Integration & Feature Importance

**Feature Branch**: `002-add-shap-analysis`
**Status**: Completed

## Phase 1: Setup
- [x] T001 Add `shap` dependency to `pyproject.toml` and install

## Phase 2: Foundational (ModelExplainer)
- [x] T002 Create `src/ml_insight_analyzer/explainer.py` with `ModelExplainer` class skeleton
- [x] T003 Implement `ModelExplainer.__init__` with input validation (model, X, feature_names)
- [x] T004 Create `tests/unit/test_explainer.py` with basic initialization tests

## Phase 3: User Story 1 - SHAP Model Explanation
- [x] T005 [US1] Implement `calculate_shap_values` in `src/ml_insight_analyzer/explainer.py` using `shap.Explainer`
- [x] T006 [US1] Implement `plot_shap_summary` in `src/ml_insight_analyzer/explainer.py` wrapping `shap.summary_plot`
- [x] T007 [US1] Add tests for SHAP calculation and plotting in `tests/unit/test_explainer.py`

## Phase 4: User Story 2 - Feature Importance Visualization
- [x] T008 [US2] Implement `get_feature_importance` in `src/ml_insight_analyzer/explainer.py` (Native & SHAP logic)
- [x] T009 [US2] Implement `plot_feature_importance` in `src/ml_insight_analyzer/explainer.py` (Matplotlib bar chart)
- [x] T010 [US2] Add tests for feature importance extraction and plotting in `tests/unit/test_explainer.py`

## Phase 5: Integration
- [x] T011 Update `InsightAnalyzer.__init__` in `src/ml_insight_analyzer/analyzer.py` to accept `model` and `X`
- [x] T012 Add `explain_model` and `plot_feature_importance` delegation methods to `src/ml_insight_analyzer/analyzer.py`
- [x] T013 Update `tests/unit/test_analyzer.py` to verify integration
- [x] T014 Update `tests/integration/test_workflow.py` to include SHAP analysis steps

## Phase 6: Polish & Documentation
- [x] T015 Update `README.md` with SHAP usage examples
- [x] T016 Update `examples/demo.ipynb` with SHAP analysis section

## Dependencies

- **T001** (Setup) blocks everything.
- **T002-T004** (Foundational) block US1 and US2.
- **US1** (T005-T007) and **US2** (T008-T010) can be done in parallel.
- **Integration** (T011-T014) requires US1 and US2.
- **Polish** (T015-T016) requires Integration.

## Parallel Execution Examples

- **Developer A**: Works on US1 (T005-T007) - SHAP calculation.
- **Developer B**: Works on US2 (T008-T010) - Feature Importance.

## Implementation Strategy

1.  **Setup**: Get the environment ready.
2.  **Core Class**: Build the `ModelExplainer` to encapsulate all new logic.
3.  **Features**: Implement SHAP and Feature Importance logic within `ModelExplainer`.
4.  **Integration**: Expose this functionality through the main `InsightAnalyzer` class.
5.  **Verification**: Ensure everything works together in the integration test and demo notebook.
