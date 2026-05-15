# epileptic_seizure_recognition Analysis

## Baseline Result

- Best preprocessing pipeline: `pipeline_b`
- Best baseline PR-AUC: 0.9483
- Best baseline F1: 0.8661
- Preprocessing-order effect on PR-AUC: 0.7438 (meaningful)

## Regularization Result

- Best regularizer: `elasticnet`
- Best cross-validated PR-AUC: 0.9580 +/- 0.0066
- Test PR-AUC: 0.9494
- Coefficient sparsity: 0.0000

## Imbalance Result

- Highest recall came from `smote` with `l1`
- Recall / Precision / PR-AUC: 0.9739 / 0.8072 / 0.9543
- Highest precision came from `none` with `elasticnet`
- Recall / Precision / PR-AUC: 0.7826 / 0.9424 / 0.9494

## Interpretation

- If the best pipeline differs from other datasets, preprocessing order is not universally optimal.
- If the highest-recall imbalance strategy sacrifices a lot of precision, say that the method improved sensitivity at the cost of false positives.
- Use the sparsity score to explain whether L1 or Elastic Net acted as implicit feature selection.