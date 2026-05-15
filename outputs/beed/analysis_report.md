# beed Analysis

## Baseline Result

- Best preprocessing pipeline: `pipeline_b`
- Best baseline PR-AUC: 0.9987
- Best baseline F1: 0.9843
- Preprocessing-order effect on PR-AUC: 0.2248 (meaningful)

## Regularization Result

- Best regularizer: `elasticnet`
- Best cross-validated PR-AUC: 0.9990 +/- 0.0001
- Test PR-AUC: 0.9987
- Coefficient sparsity: 0.0000

## Imbalance Result

- Highest recall came from `none` with `elasticnet`
- Recall / Precision / PR-AUC: 0.9892 / 0.9786 / 0.9987
- Highest precision came from `smote` with `l1`
- Recall / Precision / PR-AUC: 0.9733 / 0.9865 / 0.9987

## Interpretation

- If the best pipeline differs from other datasets, preprocessing order is not universally optimal.
- If the highest-recall imbalance strategy sacrifices a lot of precision, say that the method improved sensitivity at the cost of false positives.
- Use the sparsity score to explain whether L1 or Elastic Net acted as implicit feature selection.