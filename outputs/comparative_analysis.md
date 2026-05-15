# Comparative Analysis

## Q1. Does preprocessing order affect results?

Only slightly. The same pipeline won on every dataset, so preprocessing order was not a major differentiator here.

## Q2. Which regularisation generalises best across datasets?

`elasticnet` was the most stable winner across datasets based on cross-validated PR-AUC.

## Q3. Does Elastic Net consistently outperform L1/L2?

No. Elastic Net did not dominate every dataset, so it should not be claimed as universally best.

## Q4. How does imbalance handling interact with regularisation?

The strongest recall boost came from `smote` with `l2`, improving recall by 0.1870 relative to the no-balancing baseline.

## Winner Counts

- Pipeline winners: {'pipeline_b': 3}
- Regularizer winners: {'elasticnet': 2, 'l1': 1}
