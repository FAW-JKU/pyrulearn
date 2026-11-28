# Losses and criteria in rule boosting

## Setup

**Full run.** Quick sanity check instead: `python demos/loss_comparison.py`.

`ENDER` with each loss and each impurity criterion (12 combinations: logistic / CS, logistic / GD, logistic / GB, logistic / Newton, exponential / CS, exponential / GD, exponential / GB, exponential / Newton, exponential / SM, sigmoid / CS, sigmoid / GD, sigmoid / GB).
The loss is what the model minimizes, and it gives a rule its weight; the criterion is how a
candidate rule's reduction of the loss is estimated while it is grown (CS: the loss change for a
constant step of 0.2; GD: the gradient; GB: the gradient over the square root of the covered
weight; Newton: the gradient over the square root of the summed second derivative; SM: the exact
reduction with the exact weight, exponential loss only). Otherwise ENDER's defaults: shrinkage
0.1, subsample 0.25, no L2 penalty.

Each configuration is fit once per fold with 500 rules and scored after
0, 10, 25, 50, 100, 250, 500 rules (stage 0: the default rule alone). Measures on the test fold:
accuracy; the log-loss (the logistic loss at the model's scores, common to all); the
configuration's own loss relative to that of its default rule (the loss-minimization curve);
the numbers of rules and of conditions (the default rule not counted).

Averages over the datasets: accuracies and losses as arithmetic means of the means over the folds;
rules and conditions as shifted geometric means, exp(mean(log(x + 1))) - 1, so that the large
datasets don't dominate.

44 two-class datasets: `SPECT`, `Titanic`, `banknote-authentication`, `blood-transfusion-service-center`, `breast-cancer`, `breast-w`, `churn`, `climate-model-simulation-crashes`, `colic`, `compas-two-years`, `credit-approval`, `credit-g`, `cylinder-bands`, `diabetes`, `dresses-sales`, `heart-c`, `heart-h`, `heart-statlog`, `heloc`, `hepatitis`, `ilpd`, `ionosphere`, `kc1`, `kc2`, `kr-vs-kp`, `mofn-3-7-10`, `molecular-biology_promoters`, `monks-problems-1`, `monks-problems-2`, `monks-problems-3`, `mushroom`, `ozone-level-8hr`, `pc1`, `pc3`, `pc4`, `phoneme`, `qsar-biodeg`, `sick`, `sonar`, `spambase`, `tic-tac-toe`, `vote`, `wdbc`, `wilt`. Protocol: 10-fold
stratified cross-validation, one `DataSpec` per training fold
(`TreeDiscretizer(max_intervals=8)`). Each fit is capped at 1800s.

## Summary

Per configuration, after 10, 100, 500 rules: accuracy, log-loss and the configuration's own loss relative to its default rule's.

| loss | criterion | accuracy@10 | accuracy@100 | accuracy@500 | log-loss@10 | log-loss@100 | log-loss@500 | own loss@10 | own loss@100 | own loss@500 | conditions@500 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| logistic | CS | 80.74% | 85.32% | 86.62% | 0.4752 | 0.3297 | 0.2979 | 0.827 | 0.585 | 0.535 | 1635.5 |
| logistic | GD | 80.68% | 85.15% | 86.39% | 0.4765 | 0.3330 | 0.3025 | 0.830 | 0.591 | 0.544 | 1693.9 |
| logistic | GB | 81.28% | 86.10% | 87.01% | 0.4768 | 0.3342 | 0.2949 | 0.831 | 0.595 | 0.530 | 1343.1 |
| logistic | Newton | 81.06% | 85.97% | 87.09% | 0.4760 | 0.3275 | 0.2921 | 0.828 | 0.580 | 0.524 | 1192.1 |
| exponential | CS | 80.97% | 85.62% | 86.77% | 0.5108 | 0.3638 | 0.3099 | 0.829 | 0.628 | 0.814 | 1533.1 |
| exponential | GD | 80.89% | 85.33% | 86.33% | 0.5142 | 0.3739 | 0.3176 | 0.835 | 0.639 | 0.782 | 1672.3 |
| exponential | GB | 81.77% | 86.32% | 87.06% | 0.5157 | 0.3732 | 0.3129 | 0.833 | 0.625 | 0.632 | 1338.3 |
| exponential | Newton | 81.00% | 86.05% | 87.11% | 0.5061 | 0.3560 | 0.3013 | 0.822 | 0.621 | 0.884 | 1139.7 |
| exponential | SM | 80.25% | 85.83% | 86.89% | 0.5105 | 0.3623 | 0.3052 | 0.833 | 0.636 | 0.894 | 673.6 |
| sigmoid | CS | 68.21% | 79.81% | 84.32% | 0.6243 | 0.4777 | 0.5883 | 0.952 | 0.642 | 0.374 | 539.6 |
| sigmoid | GD | 68.21% | 79.18% | 84.35% | 0.6243 | 0.4788 | 0.5914 | 0.952 | 0.642 | 0.372 | 553.8 |
| sigmoid | GB | 68.70% | 79.68% | 84.21% | 0.6270 | 0.4609 | 0.4222 | 0.957 | 0.672 | 0.413 | 705.0 |

Own loss: the configuration's loss on the test fold, relative to that of its default rule (1: no better than the default rule). Conditions: shifted geometric mean.

![curves](loss_comparison_plots/loss_comparison_curves.png)

## Ranks

Mean accuracy rank after 10 rules: exponential / GB 3.84, logistic / GB 4.51, logistic / Newton 5.22, exponential / GD 5.77, exponential / CS 5.85, logistic / GD 5.91, exponential / Newton 6.01, logistic / CS 6.30, exponential / SM 6.57, sigmoid / GB 9.27, sigmoid / CS 9.38, sigmoid / GD 9.38.

Mean accuracy rank after 100 rules: logistic / GB 4.05, exponential / GB 4.11, logistic / Newton 4.50, exponential / Newton 5.20, exponential / SM 5.67, logistic / GD 5.72, exponential / CS 5.83, logistic / CS 5.93, exponential / GD 6.35, sigmoid / CS 9.94, sigmoid / GD 10.31, sigmoid / GB 10.39.

Mean accuracy rank after 500 rules: logistic / Newton 5.01, exponential / GB 5.10, exponential / Newton 5.14, logistic / GB 5.43, exponential / SM 5.77, exponential / CS 5.93, logistic / CS 6.05, logistic / GD 6.75, exponential / GD 7.44, sigmoid / GD 8.31, sigmoid / CS 8.42, sigmoid / GB 8.65.

## Per stage

| loss | criterion | rules | accuracy | log-loss | own loss | rules (geo.) | conditions (geo.) |
|---|---|--:|--:|--:|--:|--:|--:|
| logistic | CS | 0 | 68.21% | 0.5746 | 1.000 | 0.0 | 0.0 |
| logistic | CS | 10 | 80.74% | 0.4752 | 0.827 | 8.5 | 27.0 |
| logistic | CS | 25 | 82.89% | 0.4101 | 0.718 | 20.1 | 66.0 |
| logistic | CS | 50 | 84.25% | 0.3639 | 0.642 | 39.6 | 137.0 |
| logistic | CS | 100 | 85.32% | 0.3297 | 0.585 | 79.1 | 290.4 |
| logistic | CS | 250 | 86.38% | 0.3045 | 0.545 | 195.1 | 789.1 |
| logistic | CS | 500 | 86.62% | 0.2979 | 0.535 | 379.7 | 1635.5 |
| logistic | GD | 0 | 68.21% | 0.5746 | 1.000 | 0.0 | 0.0 |
| logistic | GD | 10 | 80.68% | 0.4765 | 0.830 | 8.5 | 27.2 |
| logistic | GD | 25 | 82.84% | 0.4119 | 0.722 | 19.9 | 67.2 |
| logistic | GD | 50 | 84.33% | 0.3660 | 0.646 | 39.7 | 142.3 |
| logistic | GD | 100 | 85.15% | 0.3330 | 0.591 | 79.7 | 307.0 |
| logistic | GD | 250 | 86.23% | 0.3094 | 0.554 | 195.6 | 833.1 |
| logistic | GD | 500 | 86.39% | 0.3025 | 0.544 | 375.3 | 1693.9 |
| logistic | GB | 0 | 68.21% | 0.5746 | 1.000 | 0.0 | 0.0 |
| logistic | GB | 10 | 81.28% | 0.4768 | 0.831 | 8.8 | 25.3 |
| logistic | GB | 25 | 83.27% | 0.4134 | 0.726 | 20.8 | 61.9 |
| logistic | GB | 50 | 84.64% | 0.3681 | 0.651 | 40.3 | 124.3 |
| logistic | GB | 100 | 86.10% | 0.3342 | 0.595 | 77.3 | 255.3 |
| logistic | GB | 250 | 86.88% | 0.3057 | 0.548 | 182.9 | 666.3 |
| logistic | GB | 500 | 87.01% | 0.2949 | 0.530 | 344.4 | 1343.1 |
| logistic | Newton | 0 | 68.21% | 0.5746 | 1.000 | 0.0 | 0.0 |
| logistic | Newton | 10 | 81.06% | 0.4760 | 0.828 | 8.7 | 25.3 |
| logistic | Newton | 25 | 82.99% | 0.4112 | 0.720 | 20.3 | 60.4 |
| logistic | Newton | 50 | 84.49% | 0.3639 | 0.641 | 38.7 | 116.8 |
| logistic | Newton | 100 | 85.97% | 0.3275 | 0.580 | 74.1 | 232.7 |
| logistic | Newton | 250 | 87.02% | 0.2988 | 0.533 | 174.9 | 590.0 |
| logistic | Newton | 500 | 87.09% | 0.2921 | 0.524 | 332.9 | 1192.1 |
| exponential | CS | 0 | 68.21% | 0.5989 | 1.000 | 0.0 | 0.0 |
| exponential | CS | 10 | 80.97% | 0.5108 | 0.829 | 8.8 | 27.5 |
| exponential | CS | 25 | 83.02% | 0.4490 | 0.731 | 21.0 | 69.0 |
| exponential | CS | 50 | 84.82% | 0.4026 | 0.668 | 41.4 | 142.1 |
| exponential | CS | 100 | 85.62% | 0.3638 | 0.628 | 80.7 | 291.8 |
| exponential | CS | 250 | 86.43% | 0.3270 | 0.638 | 193.4 | 756.1 |
| exponential | CS | 500 | 86.77% | 0.3099 | 0.814 | 371.5 | 1533.1 |
| exponential | GD | 0 | 68.21% | 0.5989 | 1.000 | 0.0 | 0.0 |
| exponential | GD | 10 | 80.89% | 0.5142 | 0.835 | 8.7 | 28.1 |
| exponential | GD | 25 | 82.88% | 0.4561 | 0.741 | 20.9 | 72.2 |
| exponential | GD | 50 | 84.42% | 0.4116 | 0.679 | 41.5 | 153.6 |
| exponential | GD | 100 | 85.33% | 0.3739 | 0.639 | 81.8 | 323.6 |
| exponential | GD | 250 | 86.18% | 0.3357 | 0.640 | 195.8 | 837.8 |
| exponential | GD | 500 | 86.33% | 0.3176 | 0.782 | 372.2 | 1672.3 |
| exponential | GB | 0 | 68.21% | 0.5989 | 1.000 | 0.0 | 0.0 |
| exponential | GB | 10 | 81.77% | 0.5157 | 0.833 | 9.1 | 27.0 |
| exponential | GB | 25 | 83.61% | 0.4546 | 0.735 | 21.9 | 66.4 |
| exponential | GB | 50 | 85.35% | 0.4108 | 0.671 | 42.2 | 132.5 |
| exponential | GB | 100 | 86.32% | 0.3732 | 0.625 | 80.4 | 266.2 |
| exponential | GB | 250 | 86.97% | 0.3340 | 0.599 | 186.8 | 669.1 |
| exponential | GB | 500 | 87.06% | 0.3129 | 0.632 | 349.2 | 1338.3 |
| exponential | Newton | 0 | 68.21% | 0.5989 | 1.000 | 0.0 | 0.0 |
| exponential | Newton | 10 | 81.00% | 0.5061 | 0.822 | 8.7 | 25.0 |
| exponential | Newton | 25 | 83.11% | 0.4420 | 0.721 | 20.4 | 59.8 |
| exponential | Newton | 50 | 84.88% | 0.3955 | 0.660 | 38.5 | 116.3 |
| exponential | Newton | 100 | 86.05% | 0.3560 | 0.621 | 72.2 | 228.1 |
| exponential | Newton | 250 | 86.87% | 0.3185 | 0.645 | 166.7 | 567.6 |
| exponential | Newton | 500 | 87.11% | 0.3013 | 0.884 | 315.2 | 1139.7 |
| exponential | SM | 0 | 68.21% | 0.5989 | 1.000 | 0.0 | 0.0 |
| exponential | SM | 10 | 80.25% | 0.5105 | 0.833 | 8.1 | 18.5 |
| exponential | SM | 25 | 82.67% | 0.4493 | 0.735 | 18.2 | 44.3 |
| exponential | SM | 50 | 84.30% | 0.4027 | 0.674 | 32.3 | 81.1 |
| exponential | SM | 100 | 85.83% | 0.3623 | 0.636 | 57.3 | 150.5 |
| exponential | SM | 250 | 86.86% | 0.3237 | 0.655 | 122.6 | 350.5 |
| exponential | SM | 500 | 86.89% | 0.3052 | 0.894 | 220.3 | 673.6 |
| sigmoid | CS | 0 | 68.21% | 0.6617 | 1.000 | 0.0 | 0.0 |
| sigmoid | CS | 10 | 68.21% | 0.6243 | 0.952 | 6.7 | 16.5 |
| sigmoid | CS | 25 | 69.75% | 0.5782 | 0.885 | 13.3 | 33.5 |
| sigmoid | CS | 50 | 73.71% | 0.5248 | 0.785 | 21.9 | 56.5 |
| sigmoid | CS | 100 | 79.81% | 0.4777 | 0.642 | 37.6 | 99.8 |
| sigmoid | CS | 250 | 82.84% | 0.5079 | 0.459 | 84.2 | 239.1 |
| sigmoid | CS | 500 | 84.32% | 0.5883 | 0.374 | 174.8 | 539.6 |
| sigmoid | GD | 0 | 68.21% | 0.6617 | 1.000 | 0.0 | 0.0 |
| sigmoid | GD | 10 | 68.21% | 0.6243 | 0.952 | 6.6 | 16.3 |
| sigmoid | GD | 25 | 69.65% | 0.5783 | 0.885 | 13.1 | 33.1 |
| sigmoid | GD | 50 | 73.31% | 0.5251 | 0.785 | 21.7 | 56.0 |
| sigmoid | GD | 100 | 79.18% | 0.4788 | 0.642 | 37.3 | 98.9 |
| sigmoid | GD | 250 | 82.78% | 0.5103 | 0.458 | 83.9 | 238.4 |
| sigmoid | GD | 500 | 84.35% | 0.5914 | 0.372 | 177.3 | 553.8 |
| sigmoid | GB | 0 | 68.21% | 0.6617 | 1.000 | 0.0 | 0.0 |
| sigmoid | GB | 10 | 68.70% | 0.6270 | 0.957 | 7.1 | 18.7 |
| sigmoid | GB | 25 | 69.90% | 0.5829 | 0.896 | 14.5 | 38.6 |
| sigmoid | GB | 50 | 72.65% | 0.5267 | 0.806 | 25.2 | 68.6 |
| sigmoid | GB | 100 | 79.68% | 0.4609 | 0.672 | 46.1 | 128.7 |
| sigmoid | GB | 250 | 82.69% | 0.4202 | 0.494 | 111.0 | 329.4 |
| sigmoid | GB | 500 | 84.21% | 0.4222 | 0.413 | 219.9 | 705.0 |

## Per dataset (mean across folds, after 500 rules)

| dataset | learner | accuracy | log-loss | conditions |
|---|---|--:|--:|--:|
| SPECT | exponential / CS | 84.62% | 0.3902 | 946.6 |
| SPECT | exponential / GB | 83.86% | 0.3990 | 1183.6 |
| SPECT | exponential / GD | 85.00% | 0.3988 | 1010.0 |
| SPECT | exponential / Newton | 84.63% | 0.3882 | 633.9 |
| SPECT | exponential / SM | 84.25% | 0.3918 | 394.1 |
| SPECT | logistic / CS | 84.63% | 0.3806 | 1123.1 |
| SPECT | logistic / GB | 83.86% | 0.3811 | 1313.8 |
| SPECT | logistic / GD | 85.37% | 0.3757 | 1139.5 |
| SPECT | logistic / Newton | 83.86% | 0.3927 | 916.1 |
| SPECT | sigmoid / CS | 79.42% | 1.3027 | 41.3 |
| SPECT | sigmoid / GB | 79.42% | 0.5518 | 588.2 |
| SPECT | sigmoid / GD | 79.42% | 1.2998 | 41.1 |
| Titanic | exponential / CS | 80.37% | 0.4892 | 1459.3 |
| Titanic | exponential / GB | 79.83% | 0.4922 | 1434.0 |
| Titanic | exponential / GD | 79.37% | 0.4985 | 1561.2 |
| Titanic | exponential / Newton | 80.21% | 0.4864 | 1312.5 |
| Titanic | exponential / SM | 80.21% | 0.4877 | 834.1 |
| Titanic | logistic / CS | 80.14% | 0.4446 | 1552.2 |
| Titanic | logistic / GB | 79.45% | 0.4438 | 1480.6 |
| Titanic | logistic / GD | 79.60% | 0.4504 | 1532.4 |
| Titanic | logistic / Newton | 79.45% | 0.4445 | 1376.9 |
| Titanic | sigmoid / CS | 79.30% | 0.7773 | 407.1 |
| Titanic | sigmoid / GB | 78.99% | 0.5754 | 652.0 |
| Titanic | sigmoid / GD | 79.30% | 0.7796 | 409.8 |
| banknote-authentication | exponential / CS | 98.76% | 0.0443 | 574.4 |
| banknote-authentication | exponential / GB | 99.13% | 0.0560 | 1045.4 |
| banknote-authentication | exponential / GD | 98.76% | 0.0547 | 568.7 |
| banknote-authentication | exponential / Newton | 99.05% | 0.0360 | 419.7 |
| banknote-authentication | exponential / SM | 99.05% | 0.0358 | 336.6 |
| banknote-authentication | logistic / CS | 98.76% | 0.0360 | 578.0 |
| banknote-authentication | logistic / GB | 98.98% | 0.0444 | 974.0 |
| banknote-authentication | logistic / GD | 98.69% | 0.0414 | 574.1 |
| banknote-authentication | logistic / Newton | 99.05% | 0.0322 | 461.4 |
| banknote-authentication | sigmoid / CS | 93.95% | 0.1624 | 103.2 |
| banknote-authentication | sigmoid / GB | 93.95% | 0.1938 | 122.4 |
| banknote-authentication | sigmoid / GD | 93.95% | 0.1595 | 123.3 |
| blood-transfusion-service-center | exponential / CS | 77.80% | 0.5197 | 647.6 |
| blood-transfusion-service-center | exponential / GB | 77.80% | 0.5196 | 716.7 |
| blood-transfusion-service-center | exponential / GD | 77.67% | 0.5239 | 575.5 |
| blood-transfusion-service-center | exponential / Newton | 78.06% | 0.5176 | 576.6 |
| blood-transfusion-service-center | exponential / SM | 78.06% | 0.5181 | 376.3 |
| blood-transfusion-service-center | logistic / CS | 77.53% | 0.4899 | 688.7 |
| blood-transfusion-service-center | logistic / GB | 78.20% | 0.4913 | 652.8 |
| blood-transfusion-service-center | logistic / GD | 77.93% | 0.4909 | 592.1 |
| blood-transfusion-service-center | logistic / Newton | 77.80% | 0.4932 | 689.7 |
| blood-transfusion-service-center | sigmoid / CS | 76.61% | 1.4788 | 87.1 |
| blood-transfusion-service-center | sigmoid / GB | 76.61% | 0.7986 | 143.7 |
| blood-transfusion-service-center | sigmoid / GD | 76.61% | 1.4993 | 82.5 |
| breast-cancer | exponential / CS | 73.09% | 0.5644 | 1880.7 |
| breast-cancer | exponential / GB | 73.74% | 0.5756 | 1023.3 |
| breast-cancer | exponential / GD | 72.03% | 0.5649 | 2288.5 |
| breast-cancer | exponential / Newton | 72.02% | 0.5703 | 1097.6 |
| breast-cancer | exponential / SM | 72.02% | 0.5720 | 422.9 |
| breast-cancer | logistic / CS | 72.39% | 0.5619 | 2030.8 |
| breast-cancer | logistic / GB | 73.39% | 0.5739 | 1048.2 |
| breast-cancer | logistic / GD | 72.38% | 0.5620 | 2217.3 |
| breast-cancer | logistic / Newton | 73.40% | 0.5758 | 1044.4 |
| breast-cancer | sigmoid / CS | 74.14% | 0.8201 | 1457.0 |
| breast-cancer | sigmoid / GB | 74.11% | 0.6466 | 1345.0 |
| breast-cancer | sigmoid / GD | 74.48% | 0.8275 | 1460.0 |
| breast-w | exponential / CS | 97.00% | 0.1055 | 1855.5 |
| breast-w | exponential / GB | 97.14% | 0.1238 | 1122.7 |
| breast-w | exponential / GD | 96.71% | 0.1061 | 2052.2 |
| breast-w | exponential / Newton | 96.14% | 0.1085 | 1103.7 |
| breast-w | exponential / SM | 96.14% | 0.1088 | 512.2 |
| breast-w | logistic / CS | 96.85% | 0.1146 | 1957.3 |
| breast-w | logistic / GB | 97.28% | 0.1088 | 1339.2 |
| breast-w | logistic / GD | 97.00% | 0.1154 | 2115.0 |
| breast-w | logistic / Newton | 96.28% | 0.1157 | 1006.6 |
| breast-w | sigmoid / CS | 97.14% | 0.1095 | 1280.6 |
| breast-w | sigmoid / GB | 97.28% | 0.1150 | 1405.4 |
| breast-w | sigmoid / GD | 97.14% | 0.1098 | 1342.1 |
| churn | exponential / CS | 92.62% | 0.2821 | 3604.6 |
| churn | exponential / GB | 93.56% | 0.2635 | 2303.9 |
| churn | exponential / GD | 90.46% | 0.3039 | 4609.7 |
| churn | exponential / Newton | 93.46% | 0.2624 | 2950.9 |
| churn | exponential / SM | 93.56% | 0.2586 | 2112.8 |
| churn | logistic / CS | 93.04% | 0.2115 | 3644.7 |
| churn | logistic / GB | 93.88% | 0.1918 | 1923.7 |
| churn | logistic / GD | 91.96% | 0.2288 | 4313.5 |
| churn | logistic / Newton | 93.68% | 0.1946 | 2372.1 |
| churn | sigmoid / CS | 88.08% | 0.5259 | 2083.2 |
| churn | sigmoid / GB | 87.82% | 0.3442 | 1882.9 |
| churn | sigmoid / GD | 88.10% | 0.5242 | 2154.9 |
| climate-model-simulation-crashes | exponential / CS | 93.15% | 0.1773 | 1854.4 |
| climate-model-simulation-crashes | exponential / GB | 93.70% | 0.1847 | 839.5 |
| climate-model-simulation-crashes | exponential / GD | 92.41% | 0.1821 | 2147.6 |
| climate-model-simulation-crashes | exponential / Newton | 94.07% | 0.1681 | 1102.0 |
| climate-model-simulation-crashes | exponential / SM | 94.26% | 0.1677 | 612.9 |
| climate-model-simulation-crashes | logistic / CS | 92.96% | 0.1952 | 2033.2 |
| climate-model-simulation-crashes | logistic / GB | 93.15% | 0.1877 | 882.0 |
| climate-model-simulation-crashes | logistic / GD | 92.59% | 0.1993 | 2214.6 |
| climate-model-simulation-crashes | logistic / Newton | 94.63% | 0.1778 | 1127.8 |
| climate-model-simulation-crashes | sigmoid / CS | 91.48% | 0.6590 | 850.7 |
| climate-model-simulation-crashes | sigmoid / GB | 91.30% | 0.3572 | 752.1 |
| climate-model-simulation-crashes | sigmoid / GD | 91.48% | 0.6712 | 836.3 |
| colic | exponential / CS | 84.80% | 0.4104 | 1396.0 |
| colic | exponential / GB | 84.79% | 0.4069 | 950.3 |
| colic | exponential / GD | 85.08% | 0.4139 | 1397.9 |
| colic | exponential / Newton | 84.26% | 0.4106 | 1030.4 |
| colic | exponential / SM | 83.44% | 0.4153 | 451.5 |
| colic | logistic / CS | 84.80% | 0.3965 | 1432.1 |
| colic | logistic / GB | 84.52% | 0.3861 | 1022.6 |
| colic | logistic / GD | 85.35% | 0.3990 | 1395.4 |
| colic | logistic / Newton | 84.51% | 0.4039 | 1011.6 |
| colic | sigmoid / CS | 85.08% | 0.4652 | 653.3 |
| colic | sigmoid / GB | 85.88% | 0.4018 | 804.6 |
| colic | sigmoid / GD | 85.62% | 0.4687 | 654.2 |
| compas-two-years | exponential / CS | 68.11% | 0.6234 | 1601.7 |
| compas-two-years | exponential / GB | 68.17% | 0.6229 | 1650.0 |
| compas-two-years | exponential / GD | 68.07% | 0.6260 | 2419.1 |
| compas-two-years | exponential / Newton | 68.28% | 0.6219 | 1520.8 |
| compas-two-years | exponential / SM | 68.36% | 0.6238 | 955.7 |
| compas-two-years | logistic / CS | 67.96% | 0.6051 | 1975.6 |
| compas-two-years | logistic / GB | 68.07% | 0.6058 | 1769.7 |
| compas-two-years | logistic / GD | 68.07% | 0.6075 | 2426.9 |
| compas-two-years | logistic / Newton | 68.11% | 0.6058 | 1635.5 |
| compas-two-years | sigmoid / CS | 67.11% | 0.9385 | 1496.5 |
| compas-two-years | sigmoid / GB | 67.24% | 0.7395 | 1536.0 |
| compas-two-years | sigmoid / GD | 67.28% | 0.9489 | 1522.7 |
| credit-approval | exponential / CS | 86.67% | 0.3451 | 2555.4 |
| credit-approval | exponential / GB | 86.09% | 0.3630 | 1573.3 |
| credit-approval | exponential / GD | 86.52% | 0.3531 | 2857.3 |
| credit-approval | exponential / Newton | 86.67% | 0.3407 | 1699.8 |
| credit-approval | exponential / SM | 86.81% | 0.3430 | 878.5 |
| credit-approval | logistic / CS | 86.81% | 0.3201 | 2619.9 |
| credit-approval | logistic / GB | 85.65% | 0.3278 | 1613.6 |
| credit-approval | logistic / GD | 86.96% | 0.3200 | 2777.7 |
| credit-approval | logistic / Newton | 86.38% | 0.3191 | 1572.0 |
| credit-approval | sigmoid / CS | 85.80% | 0.4131 | 1407.3 |
| credit-approval | sigmoid / GB | 85.94% | 0.3475 | 1450.6 |
| credit-approval | sigmoid / GD | 85.80% | 0.4166 | 1367.3 |
| credit-g | exponential / CS | 76.00% | 0.5020 | 3029.7 |
| credit-g | exponential / GB | 76.40% | 0.5075 | 2137.1 |
| credit-g | exponential / GD | 76.70% | 0.5018 | 3680.2 |
| credit-g | exponential / Newton | 75.80% | 0.5003 | 1904.0 |
| credit-g | exponential / SM | 75.80% | 0.5132 | 952.3 |
| credit-g | logistic / CS | 76.00% | 0.4839 | 3348.2 |
| credit-g | logistic / GB | 75.10% | 0.4834 | 2186.0 |
| credit-g | logistic / GD | 76.50% | 0.4823 | 3651.6 |
| credit-g | logistic / Newton | 75.90% | 0.4830 | 1969.0 |
| credit-g | sigmoid / CS | 74.50% | 0.6126 | 3025.7 |
| credit-g | sigmoid / GB | 71.60% | 0.5763 | 2325.1 |
| credit-g | sigmoid / GD | 74.70% | 0.6188 | 3060.4 |
| cylinder-bands | exponential / CS | 80.74% | 0.4363 | 3750.0 |
| cylinder-bands | exponential / GB | 81.48% | 0.4783 | 1872.7 |
| cylinder-bands | exponential / GD | 80.19% | 0.4298 | 5128.7 |
| cylinder-bands | exponential / Newton | 79.07% | 0.4588 | 1672.5 |
| cylinder-bands | exponential / SM | 77.96% | 0.4921 | 527.9 |
| cylinder-bands | logistic / CS | 80.19% | 0.4014 | 4295.7 |
| cylinder-bands | logistic / GB | 81.67% | 0.4277 | 1983.1 |
| cylinder-bands | logistic / GD | 80.56% | 0.3986 | 5175.1 |
| cylinder-bands | logistic / Newton | 80.00% | 0.4185 | 1613.4 |
| cylinder-bands | sigmoid / CS | 77.41% | 0.4643 | 4626.7 |
| cylinder-bands | sigmoid / GB | 74.07% | 0.5299 | 1548.9 |
| cylinder-bands | sigmoid / GD | 77.04% | 0.4638 | 4891.7 |
| diabetes | exponential / CS | 74.48% | 0.4952 | 1664.8 |
| diabetes | exponential / GB | 75.13% | 0.5000 | 1626.7 |
| diabetes | exponential / GD | 75.26% | 0.5019 | 1865.7 |
| diabetes | exponential / Newton | 74.61% | 0.4918 | 1235.9 |
| diabetes | exponential / SM | 74.87% | 0.4941 | 772.0 |
| diabetes | logistic / CS | 74.74% | 0.4871 | 1826.5 |
| diabetes | logistic / GB | 73.96% | 0.4880 | 1669.9 |
| diabetes | logistic / GD | 75.13% | 0.4881 | 1878.3 |
| diabetes | logistic / Newton | 74.87% | 0.4919 | 1404.6 |
| diabetes | sigmoid / CS | 75.65% | 0.6855 | 1169.8 |
| diabetes | sigmoid / GB | 74.88% | 0.5683 | 1202.9 |
| diabetes | sigmoid / GD | 76.04% | 0.6881 | 1160.7 |
| dresses-sales | exponential / CS | 63.20% | 0.6603 | 2828.7 |
| dresses-sales | exponential / GB | 62.80% | 0.6584 | 1238.4 |
| dresses-sales | exponential / GD | 61.00% | 0.6608 | 3762.0 |
| dresses-sales | exponential / Newton | 63.20% | 0.6575 | 1339.8 |
| dresses-sales | exponential / SM | 62.40% | 0.6624 | 373.1 |
| dresses-sales | logistic / CS | 62.20% | 0.6791 | 3310.7 |
| dresses-sales | logistic / GB | 63.40% | 0.6705 | 1297.5 |
| dresses-sales | logistic / GD | 60.80% | 0.6770 | 3760.0 |
| dresses-sales | logistic / Newton | 63.20% | 0.6717 | 1252.4 |
| dresses-sales | sigmoid / CS | 63.40% | 0.8340 | 3413.4 |
| dresses-sales | sigmoid / GB | 63.20% | 0.7228 | 1807.8 |
| dresses-sales | sigmoid / GD | 63.40% | 0.8366 | 3507.5 |
| heart-c | exponential / CS | 81.90% | 0.4126 | 1652.9 |
| heart-c | exponential / GB | 83.54% | 0.4238 | 1423.6 |
| heart-c | exponential / GD | 81.57% | 0.4191 | 1739.9 |
| heart-c | exponential / Newton | 82.56% | 0.4117 | 1161.7 |
| heart-c | exponential / SM | 82.86% | 0.4134 | 591.2 |
| heart-c | logistic / CS | 82.87% | 0.4173 | 1714.3 |
| heart-c | logistic / GB | 82.54% | 0.4110 | 1476.3 |
| heart-c | logistic / GD | 83.19% | 0.4140 | 1747.0 |
| heart-c | logistic / Newton | 81.89% | 0.4204 | 1173.1 |
| heart-c | sigmoid / CS | 83.53% | 0.4036 | 1151.7 |
| heart-c | sigmoid / GB | 84.49% | 0.3864 | 1276.9 |
| heart-c | sigmoid / GD | 82.87% | 0.4053 | 1154.8 |
| heart-h | exponential / CS | 80.60% | 0.4292 | 1448.9 |
| heart-h | exponential / GB | 80.95% | 0.4199 | 1003.9 |
| heart-h | exponential / GD | 80.93% | 0.4347 | 1606.9 |
| heart-h | exponential / Newton | 81.59% | 0.4147 | 976.9 |
| heart-h | exponential / SM | 81.60% | 0.4003 | 504.7 |
| heart-h | logistic / CS | 81.28% | 0.4344 | 1541.0 |
| heart-h | logistic / GB | 80.95% | 0.4152 | 1046.4 |
| heart-h | logistic / GD | 79.59% | 0.4360 | 1626.1 |
| heart-h | logistic / Newton | 81.62% | 0.4096 | 971.0 |
| heart-h | sigmoid / CS | 80.61% | 0.5354 | 934.9 |
| heart-h | sigmoid / GB | 80.95% | 0.4410 | 1067.1 |
| heart-h | sigmoid / GD | 80.61% | 0.5392 | 947.9 |
| heart-statlog | exponential / CS | 81.11% | 0.4212 | 1608.7 |
| heart-statlog | exponential / GB | 81.11% | 0.4359 | 1388.0 |
| heart-statlog | exponential / GD | 81.48% | 0.4265 | 1696.7 |
| heart-statlog | exponential / Newton | 80.00% | 0.4101 | 1136.0 |
| heart-statlog | exponential / SM | 81.48% | 0.4160 | 563.4 |
| heart-statlog | logistic / CS | 81.48% | 0.4192 | 1652.2 |
| heart-statlog | logistic / GB | 82.22% | 0.4158 | 1431.4 |
| heart-statlog | logistic / GD | 81.48% | 0.4254 | 1700.5 |
| heart-statlog | logistic / Newton | 81.48% | 0.4293 | 1148.9 |
| heart-statlog | sigmoid / CS | 84.07% | 0.4040 | 1186.3 |
| heart-statlog | sigmoid / GB | 84.44% | 0.3925 | 1227.4 |
| heart-statlog | sigmoid / GD | 84.81% | 0.4035 | 1199.7 |
| heloc | exponential / CS | 71.87% | 0.5746 | 3538.5 |
| heloc | exponential / GB | 72.12% | 0.5761 | 4184.5 |
| heloc | exponential / GD | 72.29% | 0.5772 | 4872.6 |
| heloc | exponential / Newton | 72.07% | 0.5747 | 3796.3 |
| heloc | exponential / SM | 71.77% | 0.5786 | 2651.5 |
| heloc | logistic / CS | 72.35% | 0.5473 | 4288.6 |
| heloc | logistic / GB | 72.16% | 0.5493 | 4222.2 |
| heloc | logistic / GD | 72.23% | 0.5489 | 4796.7 |
| heloc | logistic / Newton | 72.02% | 0.5493 | 4081.7 |
| heloc | sigmoid / CS | 70.81% | 0.9632 | 3416.5 |
| heloc | sigmoid / GB | 70.75% | 0.7247 | 4005.3 |
| heloc | sigmoid / GD | 70.81% | 0.9660 | 3469.6 |
| hepatitis | exponential / CS | 80.88% | 0.4130 | 934.6 |
| hepatitis | exponential / GB | 81.54% | 0.3971 | 613.2 |
| hepatitis | exponential / GD | 80.83% | 0.4096 | 1008.7 |
| hepatitis | exponential / Newton | 82.79% | 0.4092 | 604.3 |
| hepatitis | exponential / SM | 82.79% | 0.3983 | 262.9 |
| hepatitis | logistic / CS | 79.54% | 0.4624 | 989.6 |
| hepatitis | logistic / GB | 81.50% | 0.4183 | 637.4 |
| hepatitis | logistic / GD | 79.54% | 0.4663 | 1020.7 |
| hepatitis | logistic / Newton | 82.79% | 0.4562 | 588.6 |
| hepatitis | sigmoid / CS | 82.00% | 0.4526 | 667.6 |
| hepatitis | sigmoid / GB | 85.21% | 0.3796 | 466.8 |
| hepatitis | sigmoid / GD | 81.38% | 0.4588 | 680.5 |
| ilpd | exponential / CS | 71.02% | 0.5292 | 1868.8 |
| ilpd | exponential / GB | 71.70% | 0.5347 | 1474.6 |
| ilpd | exponential / GD | 70.32% | 0.5345 | 2266.9 |
| ilpd | exponential / Newton | 70.85% | 0.5236 | 1167.5 |
| ilpd | exponential / SM | 71.71% | 0.5201 | 556.7 |
| ilpd | logistic / CS | 69.98% | 0.5375 | 2129.3 |
| ilpd | logistic / GB | 72.55% | 0.5301 | 1486.4 |
| ilpd | logistic / GD | 69.99% | 0.5347 | 2286.2 |
| ilpd | logistic / Newton | 71.87% | 0.5280 | 1389.9 |
| ilpd | sigmoid / CS | 71.01% | 0.8226 | 1660.2 |
| ilpd | sigmoid / GB | 70.84% | 0.6720 | 1176.0 |
| ilpd | sigmoid / GD | 71.18% | 0.8357 | 1650.3 |
| ionosphere | exponential / CS | 93.73% | 0.1717 | 1503.6 |
| ionosphere | exponential / GB | 93.44% | 0.1834 | 1310.9 |
| ionosphere | exponential / GD | 94.87% | 0.1715 | 1563.5 |
| ionosphere | exponential / Newton | 93.73% | 0.1661 | 1164.6 |
| ionosphere | exponential / SM | 94.29% | 0.1719 | 764.5 |
| ionosphere | logistic / CS | 94.29% | 0.1741 | 1518.9 |
| ionosphere | logistic / GB | 92.87% | 0.1751 | 1310.7 |
| ionosphere | logistic / GD | 94.30% | 0.1754 | 1573.1 |
| ionosphere | logistic / Newton | 93.72% | 0.1704 | 1070.8 |
| ionosphere | sigmoid / CS | 92.87% | 0.2213 | 1020.6 |
| ionosphere | sigmoid / GB | 92.29% | 0.2321 | 886.5 |
| ionosphere | sigmoid / GD | 93.15% | 0.2178 | 1064.9 |
| kc1 | exponential / CS | 85.92% | 0.3922 | 1614.6 |
| kc1 | exponential / GB | 85.73% | 0.3888 | 1627.4 |
| kc1 | exponential / GD | 85.49% | 0.3967 | 1990.3 |
| kc1 | exponential / Newton | 85.54% | 0.3911 | 1210.5 |
| kc1 | exponential / SM | 85.44% | 0.3928 | 783.6 |
| kc1 | logistic / CS | 85.92% | 0.3453 | 2098.9 |
| kc1 | logistic / GB | 85.87% | 0.3463 | 1645.5 |
| kc1 | logistic / GD | 85.73% | 0.3475 | 2164.9 |
| kc1 | logistic / Newton | 85.73% | 0.3450 | 1553.7 |
| kc1 | sigmoid / CS | 85.63% | 0.8044 | 1260.9 |
| kc1 | sigmoid / GB | 85.54% | 0.4788 | 1132.0 |
| kc1 | sigmoid / GD | 85.49% | 0.8115 | 1270.6 |
| kc2 | exponential / CS | 84.84% | 0.4095 | 1238.2 |
| kc2 | exponential / GB | 84.45% | 0.4095 | 1003.7 |
| kc2 | exponential / GD | 84.45% | 0.4104 | 1424.1 |
| kc2 | exponential / Newton | 84.07% | 0.4094 | 846.5 |
| kc2 | exponential / SM | 83.11% | 0.4129 | 481.5 |
| kc2 | logistic / CS | 84.26% | 0.3808 | 1495.5 |
| kc2 | logistic / GB | 84.26% | 0.3894 | 1097.3 |
| kc2 | logistic / GD | 84.26% | 0.3794 | 1560.8 |
| kc2 | logistic / Newton | 83.68% | 0.3881 | 941.5 |
| kc2 | sigmoid / CS | 84.46% | 0.6077 | 1057.6 |
| kc2 | sigmoid / GB | 84.84% | 0.4201 | 957.2 |
| kc2 | sigmoid / GD | 84.46% | 0.6110 | 1053.2 |
| kr-vs-kp | exponential / CS | 99.09% | 0.0605 | 2034.6 |
| kr-vs-kp | exponential / GB | 99.56% | 0.0521 | 1803.7 |
| kr-vs-kp | exponential / GD | 98.69% | 0.0876 | 2305.2 |
| kr-vs-kp | exponential / Newton | 99.47% | 0.0437 | 1324.2 |
| kr-vs-kp | exponential / SM | 99.53% | 0.0435 | 932.0 |
| kr-vs-kp | logistic / CS | 99.06% | 0.0500 | 1885.2 |
| kr-vs-kp | logistic / GB | 99.47% | 0.0444 | 1568.4 |
| kr-vs-kp | logistic / GD | 98.72% | 0.0659 | 2140.4 |
| kr-vs-kp | logistic / Newton | 99.44% | 0.0384 | 1112.8 |
| kr-vs-kp | sigmoid / CS | 94.15% | 0.2119 | 154.1 |
| kr-vs-kp | sigmoid / GB | 94.09% | 0.2161 | 320.9 |
| kr-vs-kp | sigmoid / GD | 94.31% | 0.2057 | 186.4 |
| mofn-3-7-10 | exponential / CS | 100.00% | 0.1017 | 137.8 |
| mofn-3-7-10 | exponential / GB | 100.00% | 0.0901 | 616.0 |
| mofn-3-7-10 | exponential / GD | 100.00% | 0.1058 | 69.6 |
| mofn-3-7-10 | exponential / Newton | 100.00% | 0.0679 | 313.9 |
| mofn-3-7-10 | exponential / SM | 100.00% | 0.0674 | 568.7 |
| mofn-3-7-10 | logistic / CS | 100.00% | 0.0691 | 122.3 |
| mofn-3-7-10 | logistic / GB | 100.00% | 0.0643 | 668.6 |
| mofn-3-7-10 | logistic / GD | 100.00% | 0.0712 | 73.0 |
| mofn-3-7-10 | logistic / Newton | 100.00% | 0.0487 | 336.1 |
| mofn-3-7-10 | sigmoid / CS | 84.89% | 0.2032 | 74.7 |
| mofn-3-7-10 | sigmoid / GB | 83.31% | 0.2842 | 222.7 |
| mofn-3-7-10 | sigmoid / GD | 85.12% | 0.2035 | 67.2 |
| molecular-biology_promoters | exponential / CS | 93.55% | 0.1875 | 1013.3 |
| molecular-biology_promoters | exponential / GB | 93.45% | 0.2191 | 875.6 |
| molecular-biology_promoters | exponential / GD | 91.55% | 0.1953 | 1142.2 |
| molecular-biology_promoters | exponential / Newton | 93.45% | 0.1885 | 630.3 |
| molecular-biology_promoters | exponential / SM | 93.45% | 0.2154 | 228.1 |
| molecular-biology_promoters | logistic / CS | 92.55% | 0.1820 | 1054.6 |
| molecular-biology_promoters | logistic / GB | 93.55% | 0.2117 | 901.6 |
| molecular-biology_promoters | logistic / GD | 91.55% | 0.1881 | 1156.2 |
| molecular-biology_promoters | logistic / Newton | 94.36% | 0.1774 | 631.2 |
| molecular-biology_promoters | sigmoid / CS | 92.55% | 0.2584 | 842.8 |
| molecular-biology_promoters | sigmoid / GB | 91.64% | 0.2966 | 608.8 |
| molecular-biology_promoters | sigmoid / GD | 92.55% | 0.2597 | 906.0 |
| monks-problems-1 | exponential / CS | 100.00% | 0.0007 | 567.7 |
| monks-problems-1 | exponential / GB | 100.00% | 0.0003 | 916.2 |
| monks-problems-1 | exponential / GD | 100.00% | 0.0130 | 394.3 |
| monks-problems-1 | exponential / Newton | 100.00% | 0.0001 | 695.1 |
| monks-problems-1 | exponential / SM | 100.00% | 0.0001 | 649.9 |
| monks-problems-1 | logistic / CS | 100.00% | 0.0265 | 594.1 |
| monks-problems-1 | logistic / GB | 100.00% | 0.0202 | 929.4 |
| monks-problems-1 | logistic / GD | 100.00% | 0.0571 | 431.6 |
| monks-problems-1 | logistic / Newton | 100.00% | 0.0130 | 780.7 |
| monks-problems-1 | sigmoid / CS | 74.64% | 1.2570 | 23.3 |
| monks-problems-1 | sigmoid / GB | 74.64% | 0.4422 | 460.1 |
| monks-problems-1 | sigmoid / GD | 74.64% | 1.2588 | 22.2 |
| monks-problems-2 | exponential / CS | 65.73% | 0.5913 | 934.2 |
| monks-problems-2 | exponential / GB | 68.90% | 0.5673 | 1512.9 |
| monks-problems-2 | exponential / GD | 63.25% | 0.6129 | 642.0 |
| monks-problems-2 | exponential / Newton | 70.23% | 0.5515 | 1405.9 |
| monks-problems-2 | exponential / SM | 68.56% | 0.5573 | 1408.4 |
| monks-problems-2 | logistic / CS | 65.40% | 0.5764 | 843.6 |
| monks-problems-2 | logistic / GB | 68.23% | 0.5494 | 1502.2 |
| monks-problems-2 | logistic / GD | 64.74% | 0.5903 | 641.7 |
| monks-problems-2 | logistic / Newton | 68.72% | 0.5409 | 1486.7 |
| monks-problems-2 | sigmoid / CS | 65.72% | 2.3918 | 97.6 |
| monks-problems-2 | sigmoid / GB | 65.72% | 1.0012 | 1055.3 |
| monks-problems-2 | sigmoid / GD | 65.72% | 2.3966 | 95.7 |
| monks-problems-3 | exponential / CS | 98.74% | 0.1046 | 642.0 |
| monks-problems-3 | exponential / GB | 98.20% | 0.0810 | 734.8 |
| monks-problems-3 | exponential / GD | 98.56% | 0.1156 | 510.8 |
| monks-problems-3 | exponential / Newton | 98.74% | 0.0959 | 717.1 |
| monks-problems-3 | exponential / SM | 98.56% | 0.0960 | 617.7 |
| monks-problems-3 | logistic / CS | 98.92% | 0.0738 | 653.3 |
| monks-problems-3 | logistic / GB | 97.84% | 0.0706 | 695.1 |
| monks-problems-3 | logistic / GD | 98.92% | 0.0734 | 530.7 |
| monks-problems-3 | logistic / Newton | 97.84% | 0.0834 | 798.6 |
| monks-problems-3 | sigmoid / CS | 96.40% | 0.1549 | 8.2 |
| monks-problems-3 | sigmoid / GB | 96.40% | 0.1307 | 28.4 |
| monks-problems-3 | sigmoid / GD | 96.40% | 0.1538 | 11.5 |
| mushroom | exponential / CS | 100.00% | 0.0000 | 1036.8 |
| mushroom | exponential / GB | 99.98% | 0.0014 | 474.6 |
| mushroom | exponential / GD | 100.00% | 0.0000 | 1996.8 |
| mushroom | exponential / Newton | 100.00% | 0.0000 | 350.7 |
| mushroom | exponential / SM | 100.00% | 0.0000 | 170.4 |
| mushroom | logistic / CS | 100.00% | 0.0001 | 816.3 |
| mushroom | logistic / GB | 100.00% | 0.0012 | 466.6 |
| mushroom | logistic / GD | 100.00% | 0.0000 | 1658.7 |
| mushroom | logistic / Newton | 100.00% | 0.0004 | 440.1 |
| mushroom | sigmoid / CS | 99.38% | 0.0435 | 284.6 |
| mushroom | sigmoid / GB | 98.72% | 0.1015 | 204.3 |
| mushroom | sigmoid / GD | 99.73% | 0.0338 | 376.1 |
| ozone-level-8hr | exponential / CS | 94.08% | 0.1619 | 4309.7 |
| ozone-level-8hr | exponential / GB | 94.12% | 0.1781 | 1668.0 |
| ozone-level-8hr | exponential / GD | 93.41% | 0.1674 | 5511.0 |
| ozone-level-8hr | exponential / Newton | 94.20% | 0.1616 | 2291.2 |
| ozone-level-8hr | exponential / SM | 94.04% | 0.1707 | 1174.8 |
| ozone-level-8hr | logistic / CS | 93.80% | 0.1780 | 5100.4 |
| ozone-level-8hr | logistic / GB | 94.12% | 0.1673 | 1717.1 |
| ozone-level-8hr | logistic / GD | 93.57% | 0.1845 | 5888.5 |
| ozone-level-8hr | logistic / Newton | 94.28% | 0.1613 | 2308.5 |
| ozone-level-8hr | sigmoid / CS | 93.69% | 0.4457 | 1846.1 |
| ozone-level-8hr | sigmoid / GB | 93.84% | 0.2740 | 1227.6 |
| ozone-level-8hr | sigmoid / GD | 93.69% | 0.4535 | 1832.8 |
| pc1 | exponential / CS | 93.24% | 0.2208 | 1488.4 |
| pc1 | exponential / GB | 93.42% | 0.2204 | 1087.1 |
| pc1 | exponential / GD | 92.88% | 0.2311 | 1606.0 |
| pc1 | exponential / Newton | 93.87% | 0.2133 | 1223.1 |
| pc1 | exponential / SM | 93.69% | 0.2148 | 873.3 |
| pc1 | logistic / CS | 93.06% | 0.1914 | 1678.2 |
| pc1 | logistic / GB | 93.24% | 0.1974 | 858.4 |
| pc1 | logistic / GD | 92.97% | 0.1977 | 1729.2 |
| pc1 | logistic / Newton | 93.51% | 0.1865 | 1171.8 |
| pc1 | sigmoid / CS | 93.33% | 0.4160 | 509.3 |
| pc1 | sigmoid / GB | 93.15% | 0.2710 | 477.7 |
| pc1 | sigmoid / GD | 93.24% | 0.4233 | 507.3 |
| pc3 | exponential / CS | 89.00% | 0.2870 | 2491.0 |
| pc3 | exponential / GB | 89.63% | 0.2916 | 1665.6 |
| pc3 | exponential / GD | 89.25% | 0.2901 | 3022.6 |
| pc3 | exponential / Newton | 89.89% | 0.2843 | 1475.4 |
| pc3 | exponential / SM | 89.31% | 0.2893 | 843.3 |
| pc3 | logistic / CS | 89.25% | 0.2618 | 2958.5 |
| pc3 | logistic / GB | 89.12% | 0.2662 | 1605.2 |
| pc3 | logistic / GD | 88.87% | 0.2635 | 3175.5 |
| pc3 | logistic / Newton | 89.25% | 0.2596 | 1710.7 |
| pc3 | sigmoid / CS | 89.70% | 0.7513 | 1018.7 |
| pc3 | sigmoid / GB | 89.63% | 0.3922 | 865.5 |
| pc3 | sigmoid / GD | 89.70% | 0.7722 | 988.0 |
| pc4 | exponential / CS | 90.19% | 0.2037 | 2512.8 |
| pc4 | exponential / GB | 89.99% | 0.2286 | 1921.2 |
| pc4 | exponential / GD | 89.85% | 0.2127 | 3083.4 |
| pc4 | exponential / Newton | 90.40% | 0.1998 | 1553.1 |
| pc4 | exponential / SM | 90.40% | 0.2073 | 844.3 |
| pc4 | logistic / CS | 89.85% | 0.1997 | 2859.9 |
| pc4 | logistic / GB | 89.85% | 0.2095 | 2127.9 |
| pc4 | logistic / GD | 89.64% | 0.2050 | 3198.0 |
| pc4 | logistic / Newton | 90.33% | 0.1955 | 1777.2 |
| pc4 | sigmoid / CS | 90.05% | 0.5099 | 1025.7 |
| pc4 | sigmoid / GB | 90.05% | 0.3759 | 846.4 |
| pc4 | sigmoid / GD | 90.12% | 0.5146 | 1047.3 |
| phoneme | exponential / CS | 83.99% | 0.3841 | 1565.2 |
| phoneme | exponential / GB | 84.84% | 0.3820 | 2060.9 |
| phoneme | exponential / GD | 83.29% | 0.3999 | 1644.9 |
| phoneme | exponential / Newton | 84.94% | 0.3724 | 1785.1 |
| phoneme | exponential / SM | 84.73% | 0.3698 | 1693.0 |
| phoneme | logistic / CS | 84.31% | 0.3449 | 1683.7 |
| phoneme | logistic / GB | 85.07% | 0.3407 | 2041.1 |
| phoneme | logistic / GD | 83.49% | 0.3536 | 1614.3 |
| phoneme | logistic / Newton | 85.08% | 0.3336 | 1937.2 |
| phoneme | sigmoid / CS | 79.00% | 0.6392 | 833.2 |
| phoneme | sigmoid / GB | 80.92% | 0.4551 | 1124.2 |
| phoneme | sigmoid / GD | 78.96% | 0.6529 | 834.3 |
| qsar-biodeg | exponential / CS | 86.55% | 0.3260 | 3099.0 |
| qsar-biodeg | exponential / GB | 86.74% | 0.3695 | 2211.8 |
| qsar-biodeg | exponential / GD | 86.36% | 0.3289 | 3898.5 |
| qsar-biodeg | exponential / Newton | 86.17% | 0.3308 | 1747.7 |
| qsar-biodeg | exponential / SM | 86.54% | 0.3518 | 701.2 |
| qsar-biodeg | logistic / CS | 86.55% | 0.3046 | 3491.5 |
| qsar-biodeg | logistic / GB | 86.92% | 0.3265 | 2363.0 |
| qsar-biodeg | logistic / GD | 86.55% | 0.3070 | 3991.4 |
| qsar-biodeg | logistic / Newton | 86.17% | 0.3177 | 1748.6 |
| qsar-biodeg | sigmoid / CS | 83.70% | 0.3910 | 2763.6 |
| qsar-biodeg | sigmoid / GB | 81.52% | 0.4014 | 2037.9 |
| qsar-biodeg | sigmoid / GD | 84.08% | 0.3875 | 2860.6 |
| sick | exponential / CS | 97.85% | 0.0715 | 2795.2 |
| sick | exponential / GB | 98.25% | 0.0721 | 1912.6 |
| sick | exponential / GD | 97.85% | 0.0785 | 3100.8 |
| sick | exponential / Newton | 98.04% | 0.0643 | 2062.7 |
| sick | exponential / SM | 98.04% | 0.0650 | 1262.2 |
| sick | logistic / CS | 98.06% | 0.0554 | 2773.6 |
| sick | logistic / GB | 98.33% | 0.0560 | 1658.6 |
| sick | logistic / GD | 98.04% | 0.0587 | 3088.3 |
| sick | logistic / Newton | 98.25% | 0.0526 | 1716.3 |
| sick | sigmoid / CS | 93.88% | 0.6124 | 14.6 |
| sick | sigmoid / GB | 93.88% | 0.4904 | 39.2 |
| sick | sigmoid / GD | 93.88% | 0.6131 | 13.4 |
| sonar | exponential / CS | 82.69% | 0.3320 | 1786.1 |
| sonar | exponential / GB | 82.26% | 0.3865 | 1299.1 |
| sonar | exponential / GD | 84.12% | 0.3312 | 2103.2 |
| sonar | exponential / Newton | 86.55% | 0.3407 | 990.4 |
| sonar | exponential / SM | 80.33% | 0.3939 | 411.8 |
| sonar | logistic / CS | 84.14% | 0.3294 | 1885.1 |
| sonar | logistic / GB | 83.69% | 0.3702 | 1355.4 |
| sonar | logistic / GD | 83.17% | 0.3427 | 2142.0 |
| sonar | logistic / Newton | 84.62% | 0.3310 | 960.9 |
| sonar | sigmoid / CS | 78.90% | 0.4211 | 1718.3 |
| sonar | sigmoid / GB | 79.38% | 0.4441 | 1065.1 |
| sonar | sigmoid / GD | 78.43% | 0.4213 | 1820.3 |
| spambase | exponential / CS | 95.18% | 0.1663 | 5892.4 |
| spambase | exponential / GB | 94.78% | 0.2097 | 3755.4 |
| spambase | exponential / GD | 94.76% | 0.1726 | 8536.0 |
| spambase | exponential / Newton | 95.02% | 0.1726 | 3154.2 |
| spambase | exponential / SM | 94.87% | 0.1877 | 1659.6 |
| spambase | logistic / CS | 95.31% | 0.1317 | 6721.1 |
| spambase | logistic / GB | 94.89% | 0.1596 | 4438.4 |
| spambase | logistic / GD | 95.24% | 0.1366 | 8709.7 |
| spambase | logistic / Newton | 95.04% | 0.1571 | 2777.7 |
| spambase | sigmoid / CS | 93.72% | 0.1939 | 4449.6 |
| spambase | sigmoid / GB | 93.09% | 0.2240 | 3690.5 |
| spambase | sigmoid / GD | 93.85% | 0.1852 | 5221.5 |
| tic-tac-toe | exponential / CS | 95.29% | 0.3093 | 1285.0 |
| tic-tac-toe | exponential / GB | 98.96% | 0.1144 | 1841.9 |
| tic-tac-toe | exponential / GD | 87.89% | 0.3950 | 915.2 |
| tic-tac-toe | exponential / Newton | 99.37% | 0.1104 | 1575.1 |
| tic-tac-toe | exponential / SM | 99.58% | 0.0764 | 1472.9 |
| tic-tac-toe | logistic / CS | 90.29% | 0.3143 | 1148.2 |
| tic-tac-toe | logistic / GB | 98.96% | 0.1390 | 1713.1 |
| tic-tac-toe | logistic / GD | 87.26% | 0.3577 | 896.3 |
| tic-tac-toe | logistic / Newton | 98.96% | 0.1384 | 1502.4 |
| tic-tac-toe | sigmoid / CS | 77.04% | 0.7211 | 579.4 |
| tic-tac-toe | sigmoid / GB | 78.60% | 0.5033 | 937.3 |
| tic-tac-toe | sigmoid / GD | 76.52% | 0.7272 | 556.8 |
| vote | exponential / CS | 95.64% | 0.1053 | 417.3 |
| vote | exponential / GB | 96.09% | 0.1225 | 982.3 |
| vote | exponential / GD | 95.87% | 0.1061 | 366.9 |
| vote | exponential / Newton | 95.64% | 0.1100 | 473.2 |
| vote | exponential / SM | 95.64% | 0.1145 | 423.3 |
| vote | logistic / CS | 95.87% | 0.0982 | 425.8 |
| vote | logistic / GB | 96.09% | 0.1128 | 939.2 |
| vote | logistic / GD | 95.41% | 0.0982 | 387.1 |
| vote | logistic / Newton | 96.09% | 0.1087 | 682.2 |
| vote | sigmoid / CS | 95.65% | 0.1572 | 42.4 |
| vote | sigmoid / GB | 95.65% | 0.1407 | 271.4 |
| vote | sigmoid / GD | 95.65% | 0.1580 | 40.8 |
| wdbc | exponential / CS | 96.66% | 0.0929 | 1697.7 |
| wdbc | exponential / GB | 96.13% | 0.1215 | 1353.5 |
| wdbc | exponential / GD | 96.30% | 0.0947 | 1809.6 |
| wdbc | exponential / Newton | 96.83% | 0.0907 | 1194.3 |
| wdbc | exponential / SM | 96.48% | 0.0940 | 630.1 |
| wdbc | logistic / CS | 96.66% | 0.0991 | 1762.2 |
| wdbc | logistic / GB | 96.13% | 0.1070 | 1380.3 |
| wdbc | logistic / GD | 96.48% | 0.0984 | 1837.4 |
| wdbc | logistic / Newton | 96.66% | 0.0961 | 1172.5 |
| wdbc | sigmoid / CS | 95.25% | 0.1212 | 1115.4 |
| wdbc | sigmoid / GB | 94.91% | 0.1432 | 1005.4 |
| wdbc | sigmoid / GD | 95.08% | 0.1208 | 1155.1 |
| wilt | exponential / CS | 97.23% | 0.1299 | 1055.7 |
| wilt | exponential / GB | 97.21% | 0.1372 | 1435.6 |
| wilt | exponential / GD | 97.13% | 0.1350 | 1078.8 |
| wilt | exponential / Newton | 97.29% | 0.1272 | 923.9 |
| wilt | exponential / SM | 97.23% | 0.1256 | 675.6 |
| wilt | logistic / CS | 97.35% | 0.0940 | 1197.7 |
| wilt | logistic / GB | 97.27% | 0.0982 | 1108.2 |
| wilt | logistic / GD | 97.27% | 0.0945 | 1119.0 |
| wilt | logistic / Newton | 97.29% | 0.0960 | 1368.7 |
| wilt | sigmoid / CS | 94.61% | 0.5193 | 12.7 |
| wilt | sigmoid / GB | 94.61% | 0.3953 | 45.1 |
| wilt | sigmoid / GD | 94.61% | 0.5193 | 12.5 |
