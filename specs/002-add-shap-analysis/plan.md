# Implementation Plan: SHAP Integration & Feature Importance

**Branch**: `002-add-shap-analysis` | **Date**: 2025-11-30 | **Spec**: [spec.md](spec.md)

## Summary

Integrate `shap` library to provide model explanations and feature importance visualizations. Update `InsightAnalyzer` to handle model and feature inputs.

## Technical Context

**Language/Version**: Python 3.10+
**Primary Dependencies**: `shap`, `matplotlib`, `numpy`, `pandas`, `scikit-learn`
**Testing**: `pytest`
**Project Type**: Python Library

## Constitution Check

- **Library-First**: Yes, functionality encapsulated in `ModelExplainer`.
- **Test-First**: Yes, unit tests planned before integration.

## Project Structure

```text
src/ml_insight_analyzer/
├── explainer.py         # NEW: Handles SHAP and feature importance
├── analyzer.py          # UPDATE: Integrate explainer
├── plotting.py          # UPDATE: Add support for new plots if needed
tests/
├── unit/
│   ├── test_explainer.py # NEW: Tests for ModelExplainer
```

## Phases

### Phase 1: Setup
- [ ] Add `shap` to `pyproject.toml`.
- [ ] Install dependencies.

### Phase 2: Core Logic (ModelExplainer)
- [ ] Create `src/ml_insight_analyzer/explainer.py`.
- [ ] Implement `ModelExplainer` class structure.
- [ ] Implement `calculate_shap_values` using `shap.Explainer`.
- [ ] Implement `get_feature_importance` (Native & SHAP).

### Phase 3: Visualization
- [ ] Implement `plot_shap_summary` (wrapping `shap.summary_plot`).
- [ ] Implement `plot_feature_importance` (bar chart using matplotlib).

### Phase 4: Integration
- [ ] Update `InsightAnalyzer.__init__` to accept `model` and `X`.
- [ ] Add delegation methods to `InsightAnalyzer`.

### Phase 5: Testing
- [ ] Create `tests/unit/test_explainer.py`.
- [ ] Update `tests/unit/test_analyzer.py` to test new init and delegation.
- [ ] Update `tests/integration/test_workflow.py` with SHAP scenario.

### Phase 6: Documentation
- [ ] Update `README.md` with SHAP examples.
- [ ] Update `examples/demo.ipynb` to demonstrate new features.
<!--
  ACTION REQUIRED: Replace the placeholder tree below with the concrete layout
  for this feature. Delete unused options and expand the chosen structure with
  real paths (e.g., apps/admin, packages/something). The delivered plan must
  not include Option labels.
-->

```text
# [REMOVE IF UNUSED] Option 1: Single project (DEFAULT)
src/
├── models/
├── services/
├── cli/
└── lib/

tests/
├── contract/
├── integration/
└── unit/

# [REMOVE IF UNUSED] Option 2: Web application (when "frontend" + "backend" detected)
backend/
├── src/
│   ├── models/
│   ├── services/
│   └── api/
└── tests/

frontend/
├── src/
│   ├── components/
│   ├── pages/
│   └── services/
└── tests/

# [REMOVE IF UNUSED] Option 3: Mobile + API (when "iOS/Android" detected)
api/
└── [same as backend above]

ios/ or android/
└── [platform-specific structure: feature modules, UI flows, platform tests]
```

**Structure Decision**: [Document the selected structure and reference the real
directories captured above]

## Complexity Tracking

> **Fill ONLY if Constitution Check has violations that must be justified**

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| [e.g., 4th project] | [current need] | [why 3 projects insufficient] |
| [e.g., Repository pattern] | [specific problem] | [why direct DB access insufficient] |
