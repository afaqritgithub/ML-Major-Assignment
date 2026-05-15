# Epileptic Seizure Logistic Regression Study

This repository is prepared for submission of the seizure-detection assignment. It includes the final code, final datasets configuration, and the final generated results.

## Final Deliverables

- [run_experiments.py](/F:/ML%20Semester%20Assignment/run_experiments.py): main command-line entry point
- [src/seizure_lr](/F:/ML%20Semester%20Assignment/src/seizure_lr): full implementation
- [configs/datasets.example.json](/F:/ML%20Semester%20Assignment/configs/datasets.example.json): dataset configuration used for the real run
- [docs/dataset_selection.md](/F:/ML%20Semester%20Assignment/docs/dataset_selection.md): dataset rationale
- [outputs_final](/F:/ML%20Semester%20Assignment/outputs_final): final result tables and figures

## Datasets Used

1. `Epileptic Seizure Recognition`
2. `BEED`
3. `CHB-MIT` processed seizure/non-seizure CSV export

## Run

To reproduce the final experiment:

```powershell
python run_experiments.py --config configs/datasets.example.json --output-dir outputs_final
```

## Final Output Contents

Each dataset folder inside [outputs_final](/F:/ML%20Semester%20Assignment/outputs_final) contains:

- `dataset_summary.csv`
- `baseline_metrics.csv`
- `regularization_study.csv`
- `imbalance_study.csv`
- `analysis_report.md`
- validation and learning curves
- pipeline, regularization, and tradeoff plots

The root of [outputs_final](/F:/ML%20Semester%20Assignment/outputs_final) contains:

- `comparative_summary.csv`
- `comparative_analysis.md`
- `imbalance_interaction_summary.csv`
- summary comparison figures

## Label Mapping

- `Epileptic Seizure Recognition`: seizure if `y == 1`
- `BEED`: seizure if `y != 0`
- `CHB-MIT`: seizure if filename contains `_seizures`
