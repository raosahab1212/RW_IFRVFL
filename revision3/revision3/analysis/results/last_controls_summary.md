# Names used in these tables

- **Ens-RW**: your ensemble of ten RW-IFRVFL networks. **Ens-RVFL**: the same ensemble with the weighting off.
- **edRWIFRVFL-AE-ext**, **edRWIFRVFL-CNN1D-ext**: your autoencoder and CNN models. **-off**: the same models with the weighting off.
- **-ext**: tuned with the longer range of ridge penalties. No ending: the original range.
- **Family A**: weighting on against off. **Family B**: your ensemble against six related methods. **Family C**: the same for the ensemble without weighting.
- **p** is unadjusted. **holm_p** is adjusted within its family.
- **All draws**: 10 noise draws on nine small datasets, 3 on five large ones. **draw 0**: the first draw.

Source: https://github.com/khurshidKhan2111/r3/actions/runs/51511317651 (24,250 folds, 24 December 2026)

# Last controls

## Comparisons at 30-40% label noise, all draws, accuracy

| family | model | reference | difference_pp | low_pp | high_pp | wins | ties | losses | p | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | edRWIFRVFL-AE-ext | edRWIFRVFL-AE-off | 0.3478 | -0.1572 | 0.8280 | 9 | 0 | 5 | 0.1189 | 0.2378 |
| A | edRWIFRVFL-CNN1D-ext | edRWIFRVFL-CNN1D-off | 0.1490 | -0.3520 | 0.6338 | 8 | 0 | 6 | 0.5016 | 0.5016 |
| B | Ens-RW | RVFL-ext | 0.9736 | 0.1979 | 1.6814 | 11 | 0 | 3 | 0.0203 | 0.0830 |
| B | Ens-RW | edRVFL-ext | 0.9218 | 0.0680 | 1.7633 | 10 | 0 | 4 | 0.0785 | 0.0830 |
| B | Ens-RW | edRVFL-FIS-K-ext | 1.2962 | 0.2922 | 2.5589 | 11 | 0 | 3 | 0.0166 | 0.0830 |
| B | Ens-RW | edRVFL-FIS-C-ext | 1.7401 | 0.7205 | 2.8688 | 12 | 0 | 2 | 0.0067 | 0.0403 |
| B | Ens-RW | WedRVFL | 1.4138 | 0.5523 | 2.2361 | 12 | 0 | 2 | 0.0166 | 0.0830 |
| B | Ens-RW | IFRVFLC-ext | 0.9433 | 0.2260 | 1.6383 | 11 | 0 | 3 | 0.0353 | 0.0830 |
| C | Ens-RVFL | RVFL-ext | 0.8614 | 0.1935 | 1.5679 | 11 | 0 | 3 | 0.0166 | 0.0830 |
| C | Ens-RVFL | edRVFL-ext | 0.8097 | -0.1618 | 1.8155 | 9 | 0 | 5 | 0.1937 | 0.2080 |
| C | Ens-RVFL | edRVFL-FIS-K-ext | 1.1841 | 0.0340 | 2.7190 | 11 | 0 | 3 | 0.1040 | 0.2080 |
| C | Ens-RVFL | edRVFL-FIS-C-ext | 1.6279 | 0.5340 | 2.9933 | 13 | 0 | 1 | 0.0040 | 0.0242 |
| C | Ens-RVFL | WedRVFL | 1.3017 | 0.3520 | 2.3243 | 9 | 0 | 5 | 0.0419 | 0.1675 |
| C | Ens-RVFL | IFRVFLC-ext | 0.8311 | 0.0647 | 1.5072 | 11 | 0 | 3 | 0.0494 | 0.1675 |
| Variants against one RVFL | edRWIFRVFL-AE-ext | RVFL-ext | 0.4155 | -0.1635 | 0.9685 | 10 | 0 | 4 | 0.1937 | 0.7749 |
| Variants against one RVFL | edRWIFRVFL-AE-off | RVFL-ext | 0.0677 | -0.3189 | 0.4360 | 9 | 0 | 5 | 0.7609 | 1.0000 |
| Variants against one RVFL | edRWIFRVFL-CNN1D-ext | RVFL-ext | 0.3153 | -0.2015 | 0.8544 | 7 | 0 | 7 | 0.3258 | 0.9774 |
| Variants against one RVFL | edRWIFRVFL-CNN1D-off | RVFL-ext | 0.1663 | -0.2364 | 0.6422 | 7 | 0 | 7 | 0.7148 | 1.0000 |

## Accuracy by dataset, 30-40% label noise, all draws

| dataset | IFRVFLC-ext | WedRVFL | edRVFL-FIS-C-ext | edRVFL-FIS-K-ext | edRVFL-ext | edRWIFRVFL-AE-ext | edRWIFRVFL-AE-off | edRWIFRVFL-CNN1D-ext | edRWIFRVFL-CNN1D-off | Ens-RW | Ens-RVFL | RVFL-ext |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adult | 80.52 | 81.31 | 82.24 | 82.31 | 81.52 | 80.66 | 82.61 | 81.62 | 83.27 | 82.67 | 83.34 | 82.41 |
| australian | 81.14 | 82.32 | 81.70 | 80.94 | 82.60 | 82.25 | 81.76 | 82.60 | 81.82 | 82.48 | 82.00 | 81.59 |
| breast | 57.00 | 58.14 | 57.68 | 58.35 | 57.97 | 59.07 | 58.31 | 57.58 | 56.61 | 59.89 | 58.41 | 57.00 |
| diabetes | 73.06 | 72.77 | 73.98 | 73.97 | 73.89 | 73.63 | 74.09 | 73.77 | 74.23 | 73.85 | 74.19 | 74.28 |
| heart | 74.20 | 71.24 | 71.06 | 72.09 | 71.15 | 72.09 | 71.30 | 73.22 | 72.00 | 72.83 | 73.13 | 71.74 |
| horse-colic | 67.31 | 68.95 | 67.45 | 70.78 | 70.69 | 70.36 | 68.15 | 69.19 | 67.94 | 70.76 | 68.91 | 68.67 |
| ionosphere | 74.92 | 78.40 | 74.03 | 76.19 | 78.76 | 76.17 | 75.49 | 76.50 | 77.17 | 76.55 | 77.22 | 74.65 |
| magic | 83.23 | 81.58 | 82.83 | 82.86 | 82.94 | 84.48 | 84.42 | 84.18 | 84.30 | 84.03 | 84.10 | 84.25 |
| mammographic | 79.34 | 77.11 | 78.33 | 78.53 | 77.60 | 78.87 | 78.93 | 78.77 | 78.49 | 79.78 | 80.27 | 79.27 |
| monk-2 | 77.26 | 74.52 | 70.60 | 70.09 | 75.38 | 75.57 | 75.58 | 74.30 | 75.47 | 77.88 | 79.41 | 75.51 |
| mushroom | 98.50 | 97.63 | 98.57 | 98.31 | 98.11 | 99.39 | 98.48 | 99.31 | 98.39 | 99.32 | 98.75 | 98.40 |
| phoneme | 78.00 | 78.17 | 78.99 | 79.03 | 78.32 | 79.98 | 80.39 | 79.07 | 79.89 | 76.68 | 77.36 | 79.23 |
| pima | 70.02 | 67.34 | 68.43 | 68.20 | 67.43 | 69.40 | 69.01 | 69.86 | 69.64 | 71.66 | 71.60 | 70.65 |
| wisconsin | 91.31 | 89.74 | 88.76 | 89.21 | 89.76 | 89.27 | 87.81 | 89.82 | 88.49 | 90.64 | 88.76 | 87.74 |

## Lead of RW-IFRVFL at 30-40% label noise by penalty range, draw 0

| penalties | model | reference | difference_pp | low_pp | high_pp | wins | ties | losses | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | RW-IFRVFL | RVFL | 1.2040 | -0.0914 | 2.5171 | 8 | 0 | 6 | 0.1531 |
| original | RW-IFRVFL | edRVFL | 4.3309 | 1.8496 | 6.9734 | 11 | 0 | 3 | 0.0085 |
| original | RW-IFRVFL | edRVFL-FIS-K | 0.2387 | -1.2286 | 1.6027 | 8 | 0 | 6 | 0.6698 |
| original | RW-IFRVFL | edRVFL-FIS-C | 0.9527 | -0.3473 | 2.1417 | 9 | 1 | 4 | 0.1677 |
| longer | RW-IFRVFL-ext | RVFL-ext | -0.3537 | -1.3781 | 0.4521 | 6 | 0 | 8 | 0.8077 |
| longer | RW-IFRVFL-ext | edRVFL-ext | 0.2866 | -0.9689 | 1.2330 | 10 | 0 | 4 | 0.1189 |
| longer | RW-IFRVFL-ext | edRVFL-FIS-K-ext | -0.1600 | -1.7903 | 1.2878 | 9 | 0 | 5 | 0.6698 |
| longer | RW-IFRVFL-ext | edRVFL-FIS-C-ext | 0.4770 | -0.8280 | 1.5480 | 11 | 0 | 3 | 0.1937 |

## Folds at 30-40% noise that chose the strongest original penalty (%)

| model | strongest_pct |
| --- | --- |
| RVFL | 43.21 |
| RW-IFRVFL | 25.71 |
| edRVFL | 48.57 |
| edRVFL-FIS-C | 51.07 |
| edRVFL-FIS-K | 54.64 |
