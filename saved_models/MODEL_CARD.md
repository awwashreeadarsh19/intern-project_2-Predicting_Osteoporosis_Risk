# Osteoporosis Classification Model Card

## Project

Predicting Osteoporosis Risk

Organization: First Quadrant Labs

Model Version: 1.0.0

## Primary Model

Algorithm: Decision Tree Classifier

Feature Configuration: Age Only

Number of Predictors: 1

Classification Threshold: 0.50

## Intended Use

Research and educational demonstration of binary
classification of recorded osteoporosis status.

## Training and Evaluation

Training Observations: 1565

Held-Out Test Observations: 393

Primary Optimization Metric: F1-score

Nested Out-of-Fold F1: 0.9057

## Held-Out Test Performance

Accuracy: 91.60%

Precision: 100.00%

Recall: 83.16%

F1-score: 0.9081

Specificity: 100.00%

ROC-AUC: 0.9268

Average Precision: 0.9500

MCC: 0.8440

True Negatives: 197

False Positives: 0

False Negatives: 33

True Positives: 163

## Additional Validation

Overlapping Age Range: 18-38 years

Overlapping-Age Test Recall: 37.74%

Overlapping-Age Test F1: 0.5479

Unseen-Age Validation F1: 0.7729

Unseen Overlapping-Age F1: 0.3740

## Limitations

- Age-related class separation.
- Dataset-specific age patterns.
- Limited unseen-age generalizability.
- Low positive-case detection in younger observations.
- Repeated and inconsistent patient identifiers.
- Limited additional categorical predictive information.
- No longitudinal information.
- No independent external clinical validation.
- Full-dataset exploratory analysis before splitting.

## Restrictions

Not intended for clinical diagnosis, treatment decisions,
clinical screening or future disease risk prediction.

Estimated probabilities are dataset-specific model outputs
and are not clinically validated personal risk estimates.