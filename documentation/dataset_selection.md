# Dataset Selection

This project is built around three complementary seizure datasets so the report can compare preprocessing and regularization across different data regimes.

## Selected Datasets

| Dataset                                 | Why it is useful                                                                 | Size / imbalance                                                                                            | Feature characteristics                                                                                        | Source                                                                                         |
| --------------------------------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Epileptic Seizure Recognition           | Classic benchmark for fast experimentation and strong baseline comparisons       | 11,500 one-second windows, with seizure as roughly 1 out of 5 classes in the common binary mapping          | 178-point windowed EEG segments; flattened time-series style input                                             | [Kaggle](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition)          |
| BEED: Bangalore EEG Epilepsy Dataset    | Newer compact benchmark with lower feature count and a different class structure | UCI lists 8,000 instances and 16 features plus label; four classes are evenly described in the dataset card | Multivariate tabular EEG-channel features, better suited to feature interactions and PCA than raw long windows | [UCI](https://archive.ics.uci.edu/dataset/1134)                                                |
| Preprocessed CHB-MIT Scalp EEG Database | Clinically important seizure benchmark in a directly usable preprocessed format  | Large multi-file seizure/non-seizure export used here as a sampled 12,000-row binary dataset                | Preprocessed multichannel EEG-derived tabular time-series export with paired seizure and non-seizure files     | [IEEE DataPort](https://ieee-dataport.org/open-access/preprocessed-chb-mit-scalp-eeg-database) |

## Why This Mix Is Strong

1. It covers both `time-series` and `tabular/extracted` feature settings.
2. It includes both relatively balanced and clearly imbalanced binary seizure tasks.
3. It gives the report a believable reason for testing whether preprocessing order and regularization behave consistently across different EEG representations.

## Justification Details

### 1. Epileptic Seizure Recognition

- Kaggle describes it as a reshaped version of the well-known EEG seizure benchmark.
- The original 500 recordings were divided into 23 chunks each, producing 11,500 windows.
- In the usual binary setup, only class `1` is seizure and classes `2-5` are non-seizure, creating a meaningful imbalance problem.
- This dataset is ideal for checking whether simple preprocessing order changes the performance of logistic regression on moderately high-dimensional windows.

### 2. BEED

- UCI lists 8,000 instances and 16 EEG-channel features plus the target column.
- The lower dimensionality makes it a strong counterpoint to the 178-point seizure-recognition windows.
- Because the dataset card describes four categories with a healthy class and three seizure-related classes, it supports a report discussion about label binarization assumptions.
- It is useful for showing that PCA or engineered features may help differently on compact channel-wise inputs than on longer flattened windows.

### 3. Preprocessed CHB-MIT

- The dataset used in this project was taken from the IEEE DataPort preprocessed CHB-MIT release.
- It is still the most clinically realistic dataset in the set and naturally motivates denoising, feature extraction, and generalization analysis.
- It is especially useful for discussing how preprocessing and regularization behave on EEG-derived features collected from many seizure and non-seizure recordings rather than one compact benchmark table.
