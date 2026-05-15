# chbmit_processed Analysis

## Baseline Result

- Best preprocessing pipeline: `pipeline_b`
- Best baseline PR-AUC: 0.6273
- Best baseline F1: 0.5467
- Preprocessing-order effect on PR-AUC: 0.0426 (meaningful)

## Regularization Result

- Best regularizer: `l1`
- Best cross-validated PR-AUC: 0.6158 +/- 0.0191
- Test PR-AUC: 0.6277
- Coefficient sparsity: 0.0000

## Imbalance Result

- Highest recall came from `none` with `l1`
- Recall / Precision / PR-AUC: 0.5125 / 0.5868 / 0.6277
- Highest precision came from `none` with `l2`
- Recall / Precision / PR-AUC: 0.5117 / 0.5876 / 0.6278

## Interpretation

- If the best pipeline differs from other datasets, preprocessing order is not universally optimal.
- If the highest-recall imbalance strategy sacrifices a lot of precision, say that the method improved sensitivity at the cost of false positives.
- Use the sparsity score to explain whether L1 or Elastic Net acted as implicit feature selection.