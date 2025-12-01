# Feature Specification: ML Insight Analyzer Module

**Feature Branch**: `001-ml-insight-analyzer`  
**Created**: 2025-11-30  
**Status**: Draft  
**Input**: User description: "Tôi muốn tạo một module có thể sử dụng nó để phân tích kết quả từ pre-trained model để tìm các business insight từ nó. Tôi sẽ sử dụng module này cho các project xây dựng model ML của công ty. Chủ yếu các project này là binary classification và rất imbalance classes."

## Clarifications

### Session 2025-11-30
- Q: API Structure? → A: **Class-based (OOP)**. The module will expose a main Analyzer class that stores data and configuration state, allowing multiple analysis methods to be called on the same dataset.
- Q: Input Data Format? → A: **Flexible (Pandas & Numpy)**. The system will accept both Pandas DataFrames/Series and Numpy arrays, converting them internally to a unified format for processing.
- Q: Visualization Library? → A: **Matplotlib/Seaborn**. The module will generate static plots using Matplotlib/Seaborn, ensuring compatibility with standard Python data science environments.
- Q: Report Output Format? → A: **Hybrid (Rich Object)**. Analysis methods will return a custom result object (e.g., `AnalysisResult`) that encapsulates metrics and provides methods to export to Dict, DataFrame, or print a summary.
- Q: Threshold Optimization Strategy? → A: **Brute Force Search**. The system will evaluate business value at fixed step intervals (e.g., 0.01) across the 0-1 probability range to find the global optimum, ensuring robustness for non-convex cost functions.

## User Scenarios & Testing *(mandatory)*

<!--
  IMPORTANT: User stories should be PRIORITIZED as user journeys ordered by importance.
  Each user story/journey must be INDEPENDENTLY TESTABLE - meaning if you implement just ONE of them,
  you should still have a viable MVP (Minimum Viable Product) that delivers value.
  
  Assign priorities (P1, P2, P3, etc.) to each story, where P1 is the most critical.
  Think of each story as a standalone slice of functionality that can be:
  - Developed independently
  - Tested independently
  - Deployed independently
  - Demonstrated to users independently
-->

### User Story 1 - Basic Performance Analysis (Priority: P1)

As a Data Scientist, I want to load model predictions and true labels to generate a performance report with standard and imbalance-specific metrics, so that I can evaluate the model's baseline effectiveness.

**Why this priority**: This is the foundational capability. Without calculating metrics, no further analysis or insight is possible.

**Independent Test**: Can be tested by providing a sample CSV with predictions and labels and verifying the output report contains correct metric values.

**Acceptance Scenarios**:

1. **Given** a dataset with predictions (probabilities) and true labels (0/1), **When** the analysis function is called, **Then** it returns a dictionary/object containing Accuracy, Precision, Recall, F1, and ROC-AUC.
2. **Given** an imbalanced dataset (e.g., 1:100), **When** the analysis function is called, **Then** it also returns PR-AUC, Balanced Accuracy, and Matthews Correlation Coefficient.

---

### User Story 2 - Business Value Analysis (Priority: P2)

As a Data Scientist, I want to define a cost/benefit matrix (costs for FP/FN, benefits for TP/TN) to calculate the expected profit/loss at different thresholds, so that I can optimize the model for business impact rather than just technical accuracy.

**Why this priority**: This directly addresses the "business insight" goal of the feature. It translates technical metrics into business terms.

**Independent Test**: Can be tested by providing a cost matrix and verifying the calculated profit/loss matches manual calculations for a small dataset.

**Acceptance Scenarios**:

1. **Given** a cost matrix (e.g., FP=-10, TP=50) and model predictions, **When** the optimization function is called, **Then** it returns the optimal probability threshold that maximizes total profit.
2. **Given** a cost matrix, **When** the analysis is run, **Then** it generates a table showing expected value at various threshold increments (e.g., 0.1, 0.2... 0.9).

---

### User Story 3 - Visualization of Lift and Gain (Priority: P3)

As a Data Scientist, I want to generate Lift and Cumulative Gain charts, so that I can visually demonstrate how much better the model is compared to random targeting to stakeholders.

**Why this priority**: Visualizations are crucial for communication with non-technical stakeholders, but the core numerical analysis (P1, P2) is more critical for the DS's own work.

**Independent Test**: Can be tested by generating the plots and verifying they render correctly and reflect the underlying data trends.

**Acceptance Scenarios**:

1. **Given** model predictions, **When** the visualization function is called, **Then** it produces a Lift Chart showing the lift at different deciles.
2. **Given** model predictions, **When** the visualization function is called, **Then** it produces a Cumulative Gain Chart showing the percentage of targets captured at different population percentages.

---

### Edge Cases

- **Extreme Imbalance**: What happens when the positive class is extremely rare (e.g., 0 samples in a batch or < 0.1%)? The system should handle division-by-zero errors in metric calculations gracefully (e.g., return NaN or 0 with a warning).
- **All Same Predictions**: What happens if the model predicts the same probability for all examples? The system should still function and report metrics (likely poor ones) without crashing.
- **Missing Values**: How does the system handle NaNs in predictions or labels? The system should validate input and either error out clearly or drop invalid rows with a warning.

## Requirements *(mandatory)*

<!--
  ACTION REQUIRED: The content in this section represents placeholders.
  Fill them out with the right functional requirements.
-->

### Functional Requirements

- **FR-001**: System MUST be implemented as a stateful class (e.g., `InsightAnalyzer`) that accepts input data containing model predictions (probabilities) and true labels. It MUST support both Pandas DataFrame/Series and Numpy array formats.
- **FR-002**: System MUST calculate standard binary classification metrics: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- **FR-003**: System MUST calculate imbalance-specific metrics: PR-AUC (Precision-Recall Area Under Curve), Balanced Accuracy, and Matthews Correlation Coefficient.
- **FR-004**: System MUST return analysis results as a rich object (e.g., `AnalysisResult`) that supports export to Dictionary and Pandas DataFrame formats, and provides a printable summary.
- **FR-005**: System MUST generate a Confusion Matrix for any user-specified probability threshold.
- **FR-006**: System MUST allow users to define a cost/benefit matrix specifying the financial impact of True Positives, True Negatives, False Positives, and False Negatives.
- **FR-006**: System MUST calculate the expected business value (profit/loss) across a range of probability thresholds based on the provided cost matrix.
- **FR-007**: System MUST identify and report the optimal probability threshold that maximizes the expected business value using a brute-force search strategy with a configurable step size (default 0.01).
- **FR-008**: System MUST generate data points and plots for Lift Charts and Cumulative Gain Charts using Matplotlib or Seaborn.

### Key Entities *(include if feature involves data)*

- **Prediction Dataset**: Represents the input data containing model scores and ground truth labels.
- **Cost Matrix**: Represents the business rules for financial impact of classification outcomes (TP, TN, FP, FN).
- **AnalysisResult**: A rich object encapsulating calculated metrics and insights, with methods for export and display.

## Success Criteria *(mandatory)*

<!--
  ACTION REQUIRED: Define measurable success criteria.
  These must be technology-agnostic and measurable.
-->

### Measurable Outcomes

- **SC-001**: Module can process a dataset of 100,000 rows to generate full metrics report in under 5 seconds on standard hardware.
- **SC-002**: Optimization function identifies a threshold that yields higher business value than the default 0.5 threshold for 90% of tested imbalanced datasets.
- **SC-003**: System supports imbalance ratios up to 1:1000 without numerical errors (e.g., division by zero) in metric calculations.
- **SC-004**: Generated visualizations (Lift/Gain) are returned as Matplotlib Figure objects, renderable in notebooks and saveable to disk.

## Assumptions

- Input data is provided in a standard tabular structure (Pandas or Numpy).
- Predictions are probabilities (0-1) representing the likelihood of the positive class.
- Binary classification targets are encoded as 0 (negative) and 1 (positive).
- The user has basic knowledge of Machine Learning concepts.
