# Tasks: ML Insight Analyzer Module

**Feature Branch**: `001-ml-insight-analyzer`
**Status**: Draft

## Phase 1: Setup
*Goal: Initialize project structure and dependencies.*

- [x] T001 Create project directory structure `src/ml_insight_analyzer` and `tests/`
- [x] T002 Create `pyproject.toml` with dependencies (numpy, pandas, scikit-learn, matplotlib, seaborn)
- [x] T003 Create `src/ml_insight_analyzer/__init__.py` exposing main classes
- [x] T004 Create `tests/conftest.py` with shared fixtures (sample datasets)

## Phase 2: Foundational
*Goal: Core data structures and validation logic.*

- [x] T005 Create `AnalysisResult` class in `src/ml_insight_analyzer/report.py` with `to_dict` and `to_frame` stubs
- [x] T006 Implement `InsightAnalyzer.__init__` in `src/ml_insight_analyzer/analyzer.py` with input validation (numpy/pandas conversion)
- [x] T007 [P] Implement `AnalysisResult.to_dict` and `AnalysisResult.to_frame` methods
- [x] T008 [P] Implement `AnalysisResult.__repr__` for pretty printing
- [x] T009 Create unit tests for `AnalysisResult` in `tests/unit/test_report.py`
- [x] T010 Create unit tests for `InsightAnalyzer` initialization and validation in `tests/unit/test_analyzer.py`

## Phase 3: Basic Performance Analysis (User Story 1)
*Goal: Calculate standard and imbalance-specific metrics.*

- [ ] T011 [US1] Implement standard metrics (Accuracy, Precision, Recall, F1, ROC-AUC) in `src/ml_insight_analyzer/metrics.py`
- [ ] T012 [US1] Implement imbalance metrics (PR-AUC, Balanced Acc, MCC) in `src/ml_insight_analyzer/metrics.py`
- [ ] T013 [US1] Implement `InsightAnalyzer.get_metrics` method integrating `metrics.py`
- [ ] T014 [US1] Create unit tests for metric calculations in `tests/unit/test_metrics.py`
- [ ] T015 [US1] Create integration test for `get_metrics` with sample data in `tests/integration/test_workflow.py`

## Phase 4: Business Value Analysis (User Story 2)
*Goal: Optimize thresholds based on cost/benefit matrix.*

- [ ] T016 [US2] Implement `calculate_business_value` function in `src/ml_insight_analyzer/optimization.py`
- [ ] T017 [US2] Implement `find_optimal_threshold` using brute-force search in `src/ml_insight_analyzer/optimization.py`
- [ ] T018 [US2] Implement `InsightAnalyzer.optimize_threshold` method
- [ ] T019 [US2] Create unit tests for optimization logic in `tests/unit/test_optimization.py`
- [ ] T020 [US2] Create integration test for threshold optimization in `tests/integration/test_workflow.py`

## Phase 5: Visualization (User Story 3)
*Goal: Generate Lift and Cumulative Gain charts.*

- [ ] T021 [US3] Implement `plot_lift_curve` in `src/ml_insight_analyzer/plotting.py`
- [ ] T022 [US3] Implement `plot_cumulative_gain_curve` in `src/ml_insight_analyzer/plotting.py`
- [ ] T023 [US3] Implement `InsightAnalyzer.plot_lift` and `InsightAnalyzer.plot_cumulative_gain` methods
- [ ] T024 [US3] Create smoke tests for plotting functions (verify Figure object returned) in `tests/unit/test_plotting.py`

## Phase 6: Polish & Cross-Cutting
*Goal: Documentation, edge cases, and final cleanup.*

- [ ] T025 Handle edge cases: Extreme imbalance (division by zero protection) in `metrics.py`
- [ ] T026 Handle edge cases: NaN/Inf values in input data validation
- [ ] T027 Add docstrings to all public methods following Google/NumPy style
- [ ] T028 Create `README.md` with usage examples from `quickstart.md`
- [ ] T029 Run full test suite and verify coverage

## Dependencies

- **Phase 1** blocks all other phases.
- **Phase 2** blocks Phase 3, 4, 5.
- **Phase 3** (Metrics) is independent of Phase 4 and 5.
- **Phase 4** (Optimization) depends on Phase 3 (needs metrics for comparison, though logic is separate).
- **Phase 5** (Visualization) is independent.

## Parallel Execution Opportunities

- **T007, T008** (Report methods) can be done in parallel with **T006** (Analyzer init).
- **Phase 3, 4, 5** can be developed in parallel by different developers once Phase 2 is complete.
- **T011** (Standard metrics) and **T012** (Imbalance metrics) can be implemented in parallel.
- **T021** (Lift) and **T022** (Gain) can be implemented in parallel.

## Implementation Strategy

1. **MVP (Phase 1-3)**: Deliver a working module that loads data and calculates core metrics. This satisfies the most critical user need (P1).
2. **Business Value (Phase 4)**: Add the optimization layer to provide the "insight" part of the module.
3. **Visualization (Phase 5)**: Add charts for better stakeholder communication.
