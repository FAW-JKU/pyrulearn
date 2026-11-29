# Criteria vs. heuristics: one objective, four strategies

## Setup

**Full run.** Quick sanity check instead: `python demos/criteria_vs_heuristics.py`.

Each heuristic under four strategies: covering (removal), weighted covering (CN2-SD's
multiplicative reweighting, gamma 0.5, until every positive is covered five times), boosting with
the heuristic on gradient-weighted coverage, and boosting with the criteria of the logistic loss
that equal the heuristic right after the default rule (WRA: GD; Klösgen: GB, Newton; cost measure: CS). The cost measure is
a p - b n with the loss changes of a constant step of 0.2 at the default rule's margin.

Boosting: `ENDER` with the logistic loss, fit once per fold with 500 rules and scored after
0, 10, 25, 50, 100, 250, 500 rules (stage 0: the default rule alone); otherwise ENDER's defaults
(shrinkage 0.1, subsample 0.25, no L2 penalty). All rule searches: hill climbing, no pruning.

Averages over the datasets: accuracies as arithmetic means of the means over the folds; rules and
conditions as shifted geometric means, exp(mean(log(x + 1))) - 1.

44 two-class datasets: `SPECT`, `Titanic`, `banknote-authentication`, `blood-transfusion-service-center`, `breast-cancer`, `breast-w`, `churn`, `climate-model-simulation-crashes`, `colic`, `compas-two-years`, `credit-approval`, `credit-g`, `cylinder-bands`, `diabetes`, `dresses-sales`, `heart-c`, `heart-h`, `heart-statlog`, `heloc`, `hepatitis`, `ilpd`, `ionosphere`, `kc1`, `kc2`, `kr-vs-kp`, `mofn-3-7-10`, `molecular-biology_promoters`, `monks-problems-1`, `monks-problems-2`, `monks-problems-3`, `mushroom`, `ozone-level-8hr`, `pc1`, `pc3`, `pc4`, `phoneme`, `qsar-biodeg`, `sick`, `sonar`, `spambase`, `tic-tac-toe`, `vote`, `wdbc`, `wilt`. Protocol: 10-fold
stratified cross-validation, one `DataSpec` per training fold
(`TreeDiscretizer(max_intervals=8)`). Each fit is capped at 1800s.

## Summary

Per heuristic and strategy: accuracy (conditions) of covering and weighted covering, and of the boosted models after 10, 100, 500 rules.

| heuristic | strategy | rules | accuracy | conditions |
|---|---|--:|--:|--:|
| WRA | covering | 10.1 | 83.44% | 45.5 |
| WRA | weighted covering | 34.7 | 82.55% | 160.9 |
| WRA | boosting | 10 | 79.78% | 28.5 |
| WRA | boosting | 100 | 84.88% | 272.0 |
| WRA | boosting | 500 | 86.34% | 1165.6 |
| Klösgen | covering | 31.7 | 85.33% | 108.2 |
| Klösgen | weighted covering | 97.6 | 86.19% | 364.8 |
| Klösgen | boosting | 10 | 81.03% | 22.9 |
| Klösgen | boosting | 100 | 85.42% | 180.9 |
| Klösgen | boosting | 500 | 86.36% | 703.7 |
| cost measure | covering | 11.5 | 83.55% | 51.3 |
| cost measure | weighted covering | 42.7 | 83.89% | 192.4 |
| cost measure | boosting | 10 | 80.45% | 24.9 |
| cost measure | boosting | 100 | 84.67% | 224.9 |
| cost measure | boosting | 500 | 86.09% | 1070.2 |
| WRA | boosting, GD | 10 | 80.68% | 27.2 |
| WRA | boosting, GD | 100 | 85.15% | 307.0 |
| WRA | boosting, GD | 500 | 86.39% | 1694.0 |
| Klösgen | boosting, GB | 10 | 81.29% | 25.3 |
| Klösgen | boosting, GB | 100 | 86.10% | 255.2 |
| Klösgen | boosting, GB | 500 | 87.00% | 1342.8 |
| Klösgen | boosting, Newton | 10 | 81.08% | 25.3 |
| Klösgen | boosting, Newton | 100 | 85.97% | 232.6 |
| Klösgen | boosting, Newton | 500 | 87.09% | 1191.8 |
| cost measure | boosting, CS | 10 | 80.74% | 27.0 |
| cost measure | boosting, CS | 100 | 85.32% | 290.4 |
| cost measure | boosting, CS | 500 | 86.63% | 1635.4 |

Rules: for covering, the number found (shifted geometric mean); for boosting, the number of rounds. Conditions: shifted geometric mean.

![accuracy vs. size](criteria_vs_heuristics_plots/criteria_vs_heuristics.png)

## Per stage

| heuristic | strategy | stage | accuracy | rules (geo.) | conditions (geo.) |
|---|---|--:|--:|--:|--:|
| WRA | covering | - | 83.44% | 10.1 | 45.5 |
| WRA | weighted covering | - | 82.55% | 34.7 | 160.9 |
| WRA | boosting | 0 | 68.21% | 0.0 | 0.0 |
| WRA | boosting | 10 | 79.78% | 8.4 | 28.5 |
| WRA | boosting | 25 | 82.39% | 20.0 | 71.8 |
| WRA | boosting | 50 | 83.56% | 38.4 | 143.8 |
| WRA | boosting | 100 | 84.88% | 69.5 | 272.0 |
| WRA | boosting | 250 | 86.00% | 147.0 | 610.2 |
| WRA | boosting | 500 | 86.34% | 267.8 | 1165.6 |
| Klösgen | covering | - | 85.33% | 31.7 | 108.2 |
| Klösgen | weighted covering | - | 86.19% | 97.6 | 364.8 |
| Klösgen | boosting | 0 | 68.21% | 0.0 | 0.0 |
| Klösgen | boosting | 10 | 81.03% | 8.3 | 22.9 |
| Klösgen | boosting | 25 | 82.90% | 18.9 | 53.0 |
| Klösgen | boosting | 50 | 84.26% | 35.1 | 99.6 |
| Klösgen | boosting | 100 | 85.42% | 62.9 | 180.9 |
| Klösgen | boosting | 250 | 86.14% | 130.6 | 391.4 |
| Klösgen | boosting | 500 | 86.36% | 224.4 | 703.7 |
| cost measure | covering | - | 83.55% | 11.5 | 51.3 |
| cost measure | weighted covering | - | 83.89% | 42.7 | 192.4 |
| cost measure | boosting | 0 | 68.21% | 0.0 | 0.0 |
| cost measure | boosting | 10 | 80.45% | 8.1 | 24.9 |
| cost measure | boosting | 25 | 82.72% | 18.8 | 59.6 |
| cost measure | boosting | 50 | 83.79% | 36.1 | 118.0 |
| cost measure | boosting | 100 | 84.67% | 66.7 | 224.9 |
| cost measure | boosting | 250 | 85.59% | 148.7 | 535.9 |
| cost measure | boosting | 500 | 86.09% | 279.1 | 1070.2 |
| WRA | boosting, GD | 0 | 68.21% | 0.0 | 0.0 |
| WRA | boosting, GD | 10 | 80.68% | 8.5 | 27.2 |
| WRA | boosting, GD | 25 | 82.85% | 19.9 | 67.2 |
| WRA | boosting, GD | 50 | 84.33% | 39.7 | 142.3 |
| WRA | boosting, GD | 100 | 85.15% | 79.7 | 307.0 |
| WRA | boosting, GD | 250 | 86.23% | 195.6 | 833.2 |
| WRA | boosting, GD | 500 | 86.39% | 375.3 | 1694.0 |
| Klösgen | boosting, GB | 0 | 68.21% | 0.0 | 0.0 |
| Klösgen | boosting, GB | 10 | 81.29% | 8.8 | 25.3 |
| Klösgen | boosting, GB | 25 | 83.28% | 20.8 | 61.8 |
| Klösgen | boosting, GB | 50 | 84.65% | 40.3 | 124.3 |
| Klösgen | boosting, GB | 100 | 86.10% | 77.4 | 255.2 |
| Klösgen | boosting, GB | 250 | 86.88% | 182.9 | 666.4 |
| Klösgen | boosting, GB | 500 | 87.00% | 344.4 | 1342.8 |
| Klösgen | boosting, Newton | 0 | 68.21% | 0.0 | 0.0 |
| Klösgen | boosting, Newton | 10 | 81.08% | 8.7 | 25.3 |
| Klösgen | boosting, Newton | 25 | 82.99% | 20.3 | 60.4 |
| Klösgen | boosting, Newton | 50 | 84.49% | 38.7 | 116.8 |
| Klösgen | boosting, Newton | 100 | 85.97% | 74.1 | 232.6 |
| Klösgen | boosting, Newton | 250 | 87.01% | 174.9 | 589.8 |
| Klösgen | boosting, Newton | 500 | 87.09% | 332.8 | 1191.8 |
| cost measure | boosting, CS | 0 | 68.21% | 0.0 | 0.0 |
| cost measure | boosting, CS | 10 | 80.74% | 8.5 | 27.0 |
| cost measure | boosting, CS | 25 | 82.89% | 20.1 | 66.0 |
| cost measure | boosting, CS | 50 | 84.25% | 39.6 | 137.0 |
| cost measure | boosting, CS | 100 | 85.32% | 79.1 | 290.4 |
| cost measure | boosting, CS | 250 | 86.38% | 195.1 | 789.1 |
| cost measure | boosting, CS | 500 | 86.63% | 379.7 | 1635.4 |

## Per dataset (mean across folds; boosting after 500 rules)

| dataset | learner | accuracy | conditions |
|---|---|--:|--:|
| SPECT | Klösgen / boosting | 79.42% | 158.6 |
| SPECT | Klösgen / boosting, GB | 83.86% | 1313.8 |
| SPECT | Klösgen / boosting, Newton | 83.86% | 916.1 |
| SPECT | Klösgen / covering | 83.46% | 82.3 |
| SPECT | Klösgen / weighted covering | 84.25% | 450.0 |
| SPECT | WRA / boosting | 84.25% | 1373.1 |
| SPECT | WRA / boosting, GD | 85.37% | 1139.5 |
| SPECT | WRA / covering | 80.14% | 30.5 |
| SPECT | WRA / weighted covering | 79.42% | 158.4 |
| SPECT | cost measure / boosting | 79.42% | 124.0 |
| SPECT | cost measure / boosting, CS | 84.63% | 1123.1 |
| SPECT | cost measure / covering | 78.28% | 34.1 |
| SPECT | cost measure / weighted covering | 82.02% | 136.7 |
| Titanic | Klösgen / boosting | 80.29% | 558.8 |
| Titanic | Klösgen / boosting, GB | 79.45% | 1480.6 |
| Titanic | Klösgen / boosting, Newton | 79.45% | 1376.9 |
| Titanic | Klösgen / covering | 79.37% | 122.1 |
| Titanic | Klösgen / weighted covering | 78.61% | 572.8 |
| Titanic | WRA / boosting | 79.76% | 975.4 |
| Titanic | WRA / boosting, GD | 79.60% | 1532.4 |
| Titanic | WRA / covering | 78.23% | 41.8 |
| Titanic | WRA / weighted covering | 76.93% | 184.8 |
| Titanic | cost measure / boosting | 79.07% | 313.3 |
| Titanic | cost measure / boosting, CS | 80.14% | 1552.2 |
| Titanic | cost measure / covering | 77.92% | 60.9 |
| Titanic | cost measure / weighted covering | 78.46% | 224.2 |
| banknote-authentication | Klösgen / boosting | 99.05% | 274.7 |
| banknote-authentication | Klösgen / boosting, GB | 98.98% | 974.0 |
| banknote-authentication | Klösgen / boosting, Newton | 99.05% | 461.4 |
| banknote-authentication | Klösgen / covering | 98.98% | 45.4 |
| banknote-authentication | Klösgen / weighted covering | 98.18% | 153.1 |
| banknote-authentication | WRA / boosting | 98.76% | 537.2 |
| banknote-authentication | WRA / boosting, GD | 98.69% | 574.1 |
| banknote-authentication | WRA / covering | 96.36% | 22.5 |
| banknote-authentication | WRA / weighted covering | 93.38% | 47.4 |
| banknote-authentication | cost measure / boosting | 98.91% | 305.8 |
| banknote-authentication | cost measure / boosting, CS | 98.76% | 578.0 |
| banknote-authentication | cost measure / covering | 96.14% | 23.0 |
| banknote-authentication | cost measure / weighted covering | 94.24% | 49.9 |
| blood-transfusion-service-center | Klösgen / boosting | 77.14% | 373.5 |
| blood-transfusion-service-center | Klösgen / boosting, GB | 78.20% | 652.8 |
| blood-transfusion-service-center | Klösgen / boosting, Newton | 77.80% | 689.7 |
| blood-transfusion-service-center | Klösgen / covering | 76.47% | 71.3 |
| blood-transfusion-service-center | Klösgen / weighted covering | 76.47% | 362.6 |
| blood-transfusion-service-center | WRA / boosting | 78.06% | 418.4 |
| blood-transfusion-service-center | WRA / boosting, GD | 77.93% | 592.1 |
| blood-transfusion-service-center | WRA / covering | 76.34% | 26.4 |
| blood-transfusion-service-center | WRA / weighted covering | 76.21% | 75.2 |
| blood-transfusion-service-center | cost measure / boosting | 78.07% | 537.0 |
| blood-transfusion-service-center | cost measure / boosting, CS | 77.53% | 688.7 |
| blood-transfusion-service-center | cost measure / covering | 76.47% | 32.0 |
| blood-transfusion-service-center | cost measure / weighted covering | 77.41% | 80.0 |
| breast-cancer | Klösgen / boosting | 72.01% | 607.4 |
| breast-cancer | Klösgen / boosting, GB | 73.39% | 1048.2 |
| breast-cancer | Klösgen / boosting, Newton | 73.40% | 1044.4 |
| breast-cancer | Klösgen / covering | 69.61% | 161.3 |
| breast-cancer | Klösgen / weighted covering | 73.81% | 597.2 |
| breast-cancer | WRA / boosting | 71.65% | 2020.8 |
| breast-cancer | WRA / boosting, GD | 72.38% | 2217.3 |
| breast-cancer | WRA / covering | 72.78% | 57.2 |
| breast-cancer | WRA / weighted covering | 71.70% | 281.7 |
| breast-cancer | cost measure / boosting | 72.35% | 1513.3 |
| breast-cancer | cost measure / boosting, CS | 72.39% | 2030.8 |
| breast-cancer | cost measure / covering | 70.30% | 70.5 |
| breast-cancer | cost measure / weighted covering | 73.44% | 396.8 |
| breast-w | Klösgen / boosting | 97.00% | 417.7 |
| breast-w | Klösgen / boosting, GB | 97.28% | 1334.6 |
| breast-w | Klösgen / boosting, Newton | 96.28% | 1002.2 |
| breast-w | Klösgen / covering | 94.99% | 45.4 |
| breast-w | Klösgen / weighted covering | 95.13% | 208.5 |
| breast-w | WRA / boosting | 96.57% | 1393.7 |
| breast-w | WRA / boosting, GD | 97.00% | 2115.0 |
| breast-w | WRA / covering | 95.85% | 30.8 |
| breast-w | WRA / weighted covering | 91.56% | 150.8 |
| breast-w | cost measure / boosting | 96.85% | 698.5 |
| breast-w | cost measure / boosting, CS | 96.85% | 1957.3 |
| breast-w | cost measure / covering | 95.42% | 32.1 |
| breast-w | cost measure / weighted covering | 91.84% | 155.4 |
| churn | Klösgen / boosting | 93.90% | 1433.8 |
| churn | Klösgen / boosting, GB | 93.88% | 1923.7 |
| churn | Klösgen / boosting, Newton | 93.68% | 2372.9 |
| churn | Klösgen / covering | 93.46% | 660.1 |
| churn | Klösgen / weighted covering | 92.68% | 949.2 |
| churn | WRA / boosting | 91.90% | 1576.7 |
| churn | WRA / boosting, GD | 91.96% | 4313.5 |
| churn | WRA / covering | 89.42% | 158.5 |
| churn | WRA / weighted covering | 88.90% | 602.9 |
| churn | cost measure / boosting | 93.12% | 1849.9 |
| churn | cost measure / boosting, CS | 93.04% | 3644.7 |
| churn | cost measure / covering | 90.36% | 191.8 |
| churn | cost measure / weighted covering | 90.34% | 1182.0 |
| climate-model-simulation-crashes | Klösgen / boosting | 92.78% | 569.6 |
| climate-model-simulation-crashes | Klösgen / boosting, GB | 93.15% | 882.0 |
| climate-model-simulation-crashes | Klösgen / boosting, Newton | 94.63% | 1127.8 |
| climate-model-simulation-crashes | Klösgen / covering | 92.04% | 65.3 |
| climate-model-simulation-crashes | Klösgen / weighted covering | 92.41% | 231.1 |
| climate-model-simulation-crashes | WRA / boosting | 93.33% | 2027.1 |
| climate-model-simulation-crashes | WRA / boosting, GD | 92.59% | 2214.6 |
| climate-model-simulation-crashes | WRA / covering | 93.52% | 39.2 |
| climate-model-simulation-crashes | WRA / weighted covering | 91.85% | 170.8 |
| climate-model-simulation-crashes | cost measure / boosting | 95.37% | 1670.6 |
| climate-model-simulation-crashes | cost measure / boosting, CS | 92.96% | 2033.2 |
| climate-model-simulation-crashes | cost measure / covering | 93.70% | 38.2 |
| climate-model-simulation-crashes | cost measure / weighted covering | 92.41% | 171.1 |
| colic | Klösgen / boosting | 83.99% | 842.7 |
| colic | Klösgen / boosting, GB | 84.52% | 1022.6 |
| colic | Klösgen / boosting, Newton | 84.51% | 1011.6 |
| colic | Klösgen / covering | 85.37% | 76.1 |
| colic | Klösgen / weighted covering | 85.08% | 296.9 |
| colic | WRA / boosting | 85.07% | 1530.1 |
| colic | WRA / boosting, GD | 85.35% | 1395.4 |
| colic | WRA / covering | 85.87% | 33.2 |
| colic | WRA / weighted covering | 83.44% | 163.9 |
| colic | cost measure / boosting | 85.62% | 1434.2 |
| colic | cost measure / boosting, CS | 84.80% | 1432.1 |
| colic | cost measure / covering | 85.07% | 38.5 |
| colic | cost measure / weighted covering | 83.16% | 187.9 |
| compas-two-years | Klösgen / boosting | 68.17% | 1317.4 |
| compas-two-years | Klösgen / boosting, GB | 68.07% | 1769.7 |
| compas-two-years | Klösgen / boosting, Newton | 68.11% | 1635.5 |
| compas-two-years | Klösgen / covering | 67.49% | 316.6 |
| compas-two-years | Klösgen / weighted covering | 67.37% | 798.0 |
| compas-two-years | WRA / boosting | 67.79% | 1650.2 |
| compas-two-years | WRA / boosting, GD | 68.07% | 2426.9 |
| compas-two-years | WRA / covering | 65.86% | 85.6 |
| compas-two-years | WRA / weighted covering | 66.56% | 162.2 |
| compas-two-years | cost measure / boosting | 68.25% | 1780.2 |
| compas-two-years | cost measure / boosting, CS | 67.96% | 1975.6 |
| compas-two-years | cost measure / covering | 65.78% | 141.2 |
| compas-two-years | cost measure / weighted covering | 67.26% | 126.7 |
| credit-approval | Klösgen / boosting | 86.96% | 1177.6 |
| credit-approval | Klösgen / boosting, GB | 85.65% | 1613.6 |
| credit-approval | Klösgen / boosting, Newton | 86.38% | 1572.0 |
| credit-approval | Klösgen / covering | 85.36% | 135.6 |
| credit-approval | Klösgen / weighted covering | 86.23% | 689.9 |
| credit-approval | WRA / boosting | 86.81% | 2586.9 |
| credit-approval | WRA / boosting, GD | 86.96% | 2777.7 |
| credit-approval | WRA / covering | 82.46% | 55.5 |
| credit-approval | WRA / weighted covering | 85.80% | 277.7 |
| credit-approval | cost measure / boosting | 86.38% | 2115.3 |
| credit-approval | cost measure / boosting, CS | 86.81% | 2619.9 |
| credit-approval | cost measure / covering | 81.45% | 57.7 |
| credit-approval | cost measure / weighted covering | 84.64% | 320.3 |
| credit-g | Klösgen / boosting | 76.80% | 1536.4 |
| credit-g | Klösgen / boosting, GB | 75.10% | 2186.0 |
| credit-g | Klösgen / boosting, Newton | 75.90% | 1969.0 |
| credit-g | Klösgen / covering | 73.80% | 381.2 |
| credit-g | Klösgen / weighted covering | 74.20% | 1019.5 |
| credit-g | WRA / boosting | 75.80% | 3518.1 |
| credit-g | WRA / boosting, GD | 76.50% | 3651.6 |
| credit-g | WRA / covering | 71.60% | 105.7 |
| credit-g | WRA / weighted covering | 70.70% | 468.3 |
| credit-g | cost measure / boosting | 75.50% | 2932.3 |
| credit-g | cost measure / boosting, CS | 76.00% | 3348.2 |
| credit-g | cost measure / covering | 72.60% | 138.7 |
| credit-g | cost measure / weighted covering | 71.40% | 854.7 |
| cylinder-bands | Klösgen / boosting | 80.19% | 1142.5 |
| cylinder-bands | Klösgen / boosting, GB | 81.67% | 1983.1 |
| cylinder-bands | Klösgen / boosting, Newton | 80.00% | 1613.4 |
| cylinder-bands | Klösgen / covering | 77.22% | 198.4 |
| cylinder-bands | Klösgen / weighted covering | 79.07% | 414.3 |
| cylinder-bands | WRA / boosting | 77.22% | 2671.6 |
| cylinder-bands | WRA / boosting, GD | 80.56% | 5175.1 |
| cylinder-bands | WRA / covering | 71.85% | 139.5 |
| cylinder-bands | WRA / weighted covering | 74.07% | 637.6 |
| cylinder-bands | cost measure / boosting | 76.30% | 2328.1 |
| cylinder-bands | cost measure / boosting, CS | 80.19% | 4295.7 |
| cylinder-bands | cost measure / covering | 74.44% | 147.2 |
| cylinder-bands | cost measure / weighted covering | 77.04% | 674.7 |
| diabetes | Klösgen / boosting | 75.40% | 996.9 |
| diabetes | Klösgen / boosting, GB | 73.96% | 1669.9 |
| diabetes | Klösgen / boosting, Newton | 74.87% | 1404.6 |
| diabetes | Klösgen / covering | 74.99% | 225.8 |
| diabetes | Klösgen / weighted covering | 76.44% | 714.4 |
| diabetes | WRA / boosting | 75.00% | 1908.6 |
| diabetes | WRA / boosting, GD | 75.13% | 1878.3 |
| diabetes | WRA / covering | 72.52% | 46.9 |
| diabetes | WRA / weighted covering | 68.88% | 191.7 |
| diabetes | cost measure / boosting | 75.39% | 1533.4 |
| diabetes | cost measure / boosting, CS | 74.74% | 1826.5 |
| diabetes | cost measure / covering | 73.06% | 53.3 |
| diabetes | cost measure / weighted covering | 72.14% | 335.2 |
| dresses-sales | Klösgen / boosting | 61.80% | 864.6 |
| dresses-sales | Klösgen / boosting, GB | 63.40% | 1297.3 |
| dresses-sales | Klösgen / boosting, Newton | 63.20% | 1252.4 |
| dresses-sales | Klösgen / covering | 57.20% | 357.5 |
| dresses-sales | Klösgen / weighted covering | 58.80% | 425.2 |
| dresses-sales | WRA / boosting | 62.40% | 3307.0 |
| dresses-sales | WRA / boosting, GD | 60.80% | 3760.0 |
| dresses-sales | WRA / covering | 58.60% | 125.7 |
| dresses-sales | WRA / weighted covering | 60.80% | 589.7 |
| dresses-sales | cost measure / boosting | 62.20% | 2703.6 |
| dresses-sales | cost measure / boosting, CS | 62.60% | 3306.3 |
| dresses-sales | cost measure / covering | 59.00% | 160.3 |
| dresses-sales | cost measure / weighted covering | 60.80% | 892.6 |
| heart-c | Klösgen / boosting | 82.56% | 850.1 |
| heart-c | Klösgen / boosting, GB | 82.54% | 1476.3 |
| heart-c | Klösgen / boosting, Newton | 81.89% | 1172.7 |
| heart-c | Klösgen / covering | 80.57% | 91.5 |
| heart-c | Klösgen / weighted covering | 81.20% | 495.1 |
| heart-c | WRA / boosting | 83.54% | 1724.3 |
| heart-c | WRA / boosting, GD | 83.19% | 1747.0 |
| heart-c | WRA / covering | 77.26% | 38.1 |
| heart-c | WRA / weighted covering | 80.56% | 141.9 |
| heart-c | cost measure / boosting | 82.58% | 1397.5 |
| heart-c | cost measure / boosting, CS | 82.87% | 1714.3 |
| heart-c | cost measure / covering | 78.24% | 39.5 |
| heart-c | cost measure / weighted covering | 79.60% | 165.4 |
| heart-h | Klösgen / boosting | 80.59% | 559.3 |
| heart-h | Klösgen / boosting, GB | 80.95% | 1046.4 |
| heart-h | Klösgen / boosting, Newton | 81.62% | 971.0 |
| heart-h | Klösgen / covering | 81.29% | 84.2 |
| heart-h | Klösgen / weighted covering | 79.25% | 458.8 |
| heart-h | WRA / boosting | 80.60% | 1456.6 |
| heart-h | WRA / boosting, GD | 79.59% | 1626.1 |
| heart-h | WRA / covering | 78.55% | 39.4 |
| heart-h | WRA / weighted covering | 76.18% | 174.5 |
| heart-h | cost measure / boosting | 80.59% | 1031.1 |
| heart-h | cost measure / boosting, CS | 81.28% | 1541.0 |
| heart-h | cost measure / covering | 79.92% | 42.1 |
| heart-h | cost measure / weighted covering | 76.15% | 194.3 |
| heart-statlog | Klösgen / boosting | 80.74% | 777.2 |
| heart-statlog | Klösgen / boosting, GB | 82.22% | 1431.4 |
| heart-statlog | Klösgen / boosting, Newton | 81.48% | 1149.2 |
| heart-statlog | Klösgen / covering | 79.63% | 82.5 |
| heart-statlog | Klösgen / weighted covering | 79.26% | 437.5 |
| heart-statlog | WRA / boosting | 82.96% | 1650.9 |
| heart-statlog | WRA / boosting, GD | 81.48% | 1700.5 |
| heart-statlog | WRA / covering | 77.04% | 37.1 |
| heart-statlog | WRA / weighted covering | 78.15% | 142.9 |
| heart-statlog | cost measure / boosting | 82.59% | 1343.3 |
| heart-statlog | cost measure / boosting, CS | 81.48% | 1652.2 |
| heart-statlog | cost measure / covering | 77.78% | 39.1 |
| heart-statlog | cost measure / weighted covering | 78.89% | 170.2 |
| heloc | Klösgen / boosting | 72.11% | 3371.4 |
| heloc | Klösgen / boosting, GB | 72.19% | 4221.7 |
| heloc | Klösgen / boosting, Newton | 72.03% | 4081.7 |
| heloc | Klösgen / covering | 69.94% | 1481.1 |
| heloc | Klösgen / weighted covering | 69.20% | 1671.8 |
| heloc | WRA / boosting | 70.24% | 1551.0 |
| heloc | WRA / boosting, GD | 72.20% | 4803.5 |
| heloc | WRA / covering | 70.31% | 226.8 |
| heloc | WRA / weighted covering | 70.36% | 488.5 |
| heloc | cost measure / boosting | 72.17% | 4059.4 |
| heloc | cost measure / boosting, CS | 72.35% | 4288.6 |
| heloc | cost measure / covering | 70.72% | 342.3 |
| heloc | cost measure / weighted covering | 69.95% | 532.7 |
| hepatitis | Klösgen / boosting | 82.75% | 287.1 |
| hepatitis | Klösgen / boosting, GB | 81.50% | 637.5 |
| hepatitis | Klösgen / boosting, Newton | 82.79% | 588.6 |
| hepatitis | Klösgen / covering | 81.29% | 42.5 |
| hepatitis | Klösgen / weighted covering | 83.17% | 167.0 |
| hepatitis | WRA / boosting | 80.21% | 1018.3 |
| hepatitis | WRA / boosting, GD | 79.54% | 1020.7 |
| hepatitis | WRA / covering | 82.04% | 28.9 |
| hepatitis | WRA / weighted covering | 80.67% | 103.0 |
| hepatitis | cost measure / boosting | 80.25% | 962.4 |
| hepatitis | cost measure / boosting, CS | 79.54% | 989.6 |
| hepatitis | cost measure / covering | 79.38% | 30.6 |
| hepatitis | cost measure / weighted covering | 81.29% | 114.6 |
| ilpd | Klösgen / boosting | 73.24% | 903.6 |
| ilpd | Klösgen / boosting, GB | 72.55% | 1486.4 |
| ilpd | Klösgen / boosting, Newton | 71.87% | 1389.9 |
| ilpd | Klösgen / covering | 69.11% | 208.0 |
| ilpd | Klösgen / weighted covering | 69.64% | 702.6 |
| ilpd | WRA / boosting | 70.66% | 2181.7 |
| ilpd | WRA / boosting, GD | 69.99% | 2286.2 |
| ilpd | WRA / covering | 70.33% | 59.7 |
| ilpd | WRA / weighted covering | 71.53% | 245.2 |
| ilpd | cost measure / boosting | 69.99% | 1703.9 |
| ilpd | cost measure / boosting, CS | 69.98% | 2129.3 |
| ilpd | cost measure / covering | 69.46% | 72.6 |
| ilpd | cost measure / weighted covering | 71.53% | 386.0 |
| ionosphere | Klösgen / boosting | 92.87% | 338.4 |
| ionosphere | Klösgen / boosting, GB | 92.87% | 1310.7 |
| ionosphere | Klösgen / boosting, Newton | 93.72% | 1070.8 |
| ionosphere | Klösgen / covering | 90.32% | 41.9 |
| ionosphere | Klösgen / weighted covering | 89.18% | 197.6 |
| ionosphere | WRA / boosting | 94.02% | 1474.1 |
| ionosphere | WRA / boosting, GD | 94.30% | 1573.1 |
| ionosphere | WRA / covering | 91.44% | 30.4 |
| ionosphere | WRA / weighted covering | 91.72% | 93.7 |
| ionosphere | cost measure / boosting | 94.29% | 848.3 |
| ionosphere | cost measure / boosting, CS | 94.29% | 1518.9 |
| ionosphere | cost measure / covering | 91.16% | 30.2 |
| ionosphere | cost measure / weighted covering | 91.72% | 94.7 |
| kc1 | Klösgen / boosting | 85.59% | 824.2 |
| kc1 | Klösgen / boosting, GB | 85.87% | 1645.5 |
| kc1 | Klösgen / boosting, Newton | 85.73% | 1553.7 |
| kc1 | Klösgen / covering | 85.49% | 220.9 |
| kc1 | Klösgen / weighted covering | 85.35% | 740.2 |
| kc1 | WRA / boosting | 85.06% | 372.6 |
| kc1 | WRA / boosting, GD | 85.73% | 2164.9 |
| kc1 | WRA / covering | 85.40% | 70.4 |
| kc1 | WRA / weighted covering | 84.97% | 239.2 |
| kc1 | cost measure / boosting | 85.68% | 1883.7 |
| kc1 | cost measure / boosting, CS | 85.92% | 2098.9 |
| kc1 | cost measure / covering | 85.11% | 81.3 |
| kc1 | cost measure / weighted covering | 85.25% | 260.3 |
| kc2 | Klösgen / boosting | 83.11% | 474.2 |
| kc2 | Klösgen / boosting, GB | 84.26% | 1097.3 |
| kc2 | Klösgen / boosting, Newton | 83.68% | 941.1 |
| kc2 | Klösgen / covering | 82.36% | 110.2 |
| kc2 | Klösgen / weighted covering | 83.50% | 449.8 |
| kc2 | WRA / boosting | 83.88% | 1490.0 |
| kc2 | WRA / boosting, GD | 84.26% | 1560.8 |
| kc2 | WRA / covering | 81.79% | 42.3 |
| kc2 | WRA / weighted covering | 82.75% | 141.2 |
| kc2 | cost measure / boosting | 82.92% | 1165.4 |
| kc2 | cost measure / boosting, CS | 84.26% | 1495.5 |
| kc2 | cost measure / covering | 80.64% | 49.3 |
| kc2 | cost measure / weighted covering | 84.09% | 224.4 |
| kr-vs-kp | Klösgen / boosting | 96.59% | 272.8 |
| kr-vs-kp | Klösgen / boosting, GB | 99.47% | 1568.4 |
| kr-vs-kp | Klösgen / boosting, Newton | 99.44% | 1112.8 |
| kr-vs-kp | Klösgen / covering | 99.34% | 68.4 |
| kr-vs-kp | Klösgen / weighted covering | 99.31% | 351.6 |
| kr-vs-kp | WRA / boosting | 97.12% | 489.1 |
| kr-vs-kp | WRA / boosting, GD | 98.72% | 2140.4 |
| kr-vs-kp | WRA / covering | 95.56% | 41.1 |
| kr-vs-kp | WRA / weighted covering | 92.18% | 77.7 |
| kr-vs-kp | cost measure / boosting | 96.65% | 309.9 |
| kr-vs-kp | cost measure / boosting, CS | 99.06% | 1885.2 |
| kr-vs-kp | cost measure / covering | 96.06% | 42.1 |
| kr-vs-kp | cost measure / weighted covering | 92.46% | 104.0 |
| mofn-3-7-10 | Klösgen / boosting | 84.21% | 123.5 |
| mofn-3-7-10 | Klösgen / boosting, GB | 100.00% | 668.6 |
| mofn-3-7-10 | Klösgen / boosting, Newton | 100.00% | 336.1 |
| mofn-3-7-10 | Klösgen / covering | 91.39% | 44.5 |
| mofn-3-7-10 | Klösgen / weighted covering | 96.98% | 303.1 |
| mofn-3-7-10 | WRA / boosting | 100.00% | 105.9 |
| mofn-3-7-10 | WRA / boosting, GD | 100.00% | 73.0 |
| mofn-3-7-10 | WRA / covering | 84.29% | 14.0 |
| mofn-3-7-10 | WRA / weighted covering | 78.62% | 30.0 |
| mofn-3-7-10 | cost measure / boosting | 83.91% | 42.7 |
| mofn-3-7-10 | cost measure / boosting, CS | 100.00% | 122.3 |
| mofn-3-7-10 | cost measure / covering | 84.97% | 14.0 |
| mofn-3-7-10 | cost measure / weighted covering | 78.62% | 29.8 |
| molecular-biology_promoters | Klösgen / boosting | 91.64% | 539.0 |
| molecular-biology_promoters | Klösgen / boosting, GB | 93.55% | 901.6 |
| molecular-biology_promoters | Klösgen / boosting, Newton | 94.36% | 631.2 |
| molecular-biology_promoters | Klösgen / covering | 80.27% | 21.2 |
| molecular-biology_promoters | Klösgen / weighted covering | 87.73% | 64.0 |
| molecular-biology_promoters | WRA / boosting | 94.36% | 900.6 |
| molecular-biology_promoters | WRA / boosting, GD | 91.55% | 1156.2 |
| molecular-biology_promoters | WRA / covering | 79.36% | 17.5 |
| molecular-biology_promoters | WRA / weighted covering | 85.00% | 77.1 |
| molecular-biology_promoters | cost measure / boosting | 95.36% | 723.3 |
| molecular-biology_promoters | cost measure / boosting, CS | 92.55% | 1054.6 |
| molecular-biology_promoters | cost measure / covering | 77.45% | 17.9 |
| molecular-biology_promoters | cost measure / weighted covering | 86.09% | 83.3 |
| monks-problems-1 | Klösgen / boosting | 100.00% | 624.5 |
| monks-problems-1 | Klösgen / boosting, GB | 100.00% | 929.4 |
| monks-problems-1 | Klösgen / boosting, Newton | 100.00% | 780.7 |
| monks-problems-1 | Klösgen / covering | 81.13% | 8.5 |
| monks-problems-1 | Klösgen / weighted covering | 88.48% | 8.8 |
| monks-problems-1 | WRA / boosting | 100.00% | 579.4 |
| monks-problems-1 | WRA / boosting, GD | 100.00% | 431.6 |
| monks-problems-1 | WRA / covering | 80.95% | 6.8 |
| monks-problems-1 | WRA / weighted covering | 81.85% | 7.3 |
| monks-problems-1 | cost measure / boosting | 100.00% | 478.4 |
| monks-problems-1 | cost measure / boosting, CS | 100.00% | 594.1 |
| monks-problems-1 | cost measure / covering | 80.23% | 7.8 |
| monks-problems-1 | cost measure / weighted covering | 92.44% | 9.1 |
| monks-problems-2 | Klösgen / boosting | 68.23% | 1386.5 |
| monks-problems-2 | Klösgen / boosting, GB | 68.23% | 1502.2 |
| monks-problems-2 | Klösgen / boosting, Newton | 68.72% | 1486.7 |
| monks-problems-2 | Klösgen / covering | 90.01% | 95.7 |
| monks-problems-2 | Klösgen / weighted covering | 95.69% | 284.5 |
| monks-problems-2 | WRA / boosting | 67.89% | 893.0 |
| monks-problems-2 | WRA / boosting, GD | 64.74% | 641.7 |
| monks-problems-2 | WRA / covering | 75.05% | 31.0 |
| monks-problems-2 | WRA / weighted covering | 66.06% | 136.9 |
| monks-problems-2 | cost measure / boosting | 65.73% | 871.9 |
| monks-problems-2 | cost measure / boosting, CS | 65.40% | 843.6 |
| monks-problems-2 | cost measure / covering | 75.22% | 44.0 |
| monks-problems-2 | cost measure / weighted covering | 69.22% | 229.2 |
| monks-problems-3 | Klösgen / boosting | 98.74% | 359.7 |
| monks-problems-3 | Klösgen / boosting, GB | 97.84% | 695.1 |
| monks-problems-3 | Klösgen / boosting, Newton | 97.84% | 798.6 |
| monks-problems-3 | Klösgen / covering | 98.92% | 22.5 |
| monks-problems-3 | Klösgen / weighted covering | 98.92% | 118.0 |
| monks-problems-3 | WRA / boosting | 98.56% | 655.5 |
| monks-problems-3 | WRA / boosting, GD | 98.92% | 530.7 |
| monks-problems-3 | WRA / covering | 98.92% | 15.1 |
| monks-problems-3 | WRA / weighted covering | 98.92% | 31.0 |
| monks-problems-3 | cost measure / boosting | 98.92% | 359.4 |
| monks-problems-3 | cost measure / boosting, CS | 98.92% | 653.3 |
| monks-problems-3 | cost measure / covering | 98.92% | 16.3 |
| monks-problems-3 | cost measure / weighted covering | 98.92% | 25.7 |
| mushroom | Klösgen / boosting | 99.96% | 237.3 |
| mushroom | Klösgen / boosting, GB | 100.00% | 466.1 |
| mushroom | Klösgen / boosting, Newton | 100.00% | 440.5 |
| mushroom | Klösgen / covering | 99.95% | 26.6 |
| mushroom | Klösgen / weighted covering | 99.95% | 52.6 |
| mushroom | WRA / boosting | 99.69% | 425.0 |
| mushroom | WRA / boosting, GD | 100.00% | 1658.7 |
| mushroom | WRA / covering | 99.94% | 21.7 |
| mushroom | WRA / weighted covering | 99.83% | 79.9 |
| mushroom | cost measure / boosting | 100.00% | 671.8 |
| mushroom | cost measure / boosting, CS | 100.00% | 816.3 |
| mushroom | cost measure / covering | 99.95% | 20.2 |
| mushroom | cost measure / weighted covering | 99.90% | 69.2 |
| ozone-level-8hr | Klösgen / boosting | 94.44% | 1043.5 |
| ozone-level-8hr | Klösgen / boosting, GB | 94.12% | 1716.1 |
| ozone-level-8hr | Klösgen / boosting, Newton | 94.04% | 2304.3 |
| ozone-level-8hr | Klösgen / covering | 93.49% | 247.5 |
| ozone-level-8hr | Klösgen / weighted covering | 93.92% | 684.2 |
| ozone-level-8hr | WRA / boosting | 93.57% | 4526.0 |
| ozone-level-8hr | WRA / boosting, GD | 93.49% | 5891.4 |
| ozone-level-8hr | WRA / covering | 93.61% | 125.8 |
| ozone-level-8hr | WRA / weighted covering | 93.76% | 535.0 |
| ozone-level-8hr | cost measure / boosting | 93.92% | 4823.4 |
| ozone-level-8hr | cost measure / boosting, CS | 93.80% | 5100.4 |
| ozone-level-8hr | cost measure / covering | 92.94% | 137.1 |
| ozone-level-8hr | cost measure / weighted covering | 93.73% | 646.1 |
| pc1 | Klösgen / boosting | 93.42% | 564.3 |
| pc1 | Klösgen / boosting, GB | 93.24% | 858.4 |
| pc1 | Klösgen / boosting, Newton | 93.51% | 1171.8 |
| pc1 | Klösgen / covering | 92.97% | 154.7 |
| pc1 | Klösgen / weighted covering | 93.15% | 580.4 |
| pc1 | WRA / boosting | 93.06% | 1250.5 |
| pc1 | WRA / boosting, GD | 92.97% | 1729.2 |
| pc1 | WRA / covering | 92.70% | 47.2 |
| pc1 | WRA / weighted covering | 93.15% | 179.8 |
| pc1 | cost measure / boosting | 93.42% | 1483.9 |
| pc1 | cost measure / boosting, CS | 93.06% | 1678.2 |
| pc1 | cost measure / covering | 92.52% | 51.7 |
| pc1 | cost measure / weighted covering | 93.33% | 241.6 |
| pc3 | Klösgen / boosting | 89.31% | 839.5 |
| pc3 | Klösgen / boosting, GB | 89.12% | 1605.2 |
| pc3 | Klösgen / boosting, Newton | 89.25% | 1710.7 |
| pc3 | Klösgen / covering | 88.93% | 262.6 |
| pc3 | Klösgen / weighted covering | 88.99% | 798.9 |
| pc3 | WRA / boosting | 89.00% | 920.9 |
| pc3 | WRA / boosting, GD | 88.87% | 3175.5 |
| pc3 | WRA / covering | 89.63% | 83.8 |
| pc3 | WRA / weighted covering | 89.63% | 386.4 |
| pc3 | cost measure / boosting | 88.55% | 2722.6 |
| pc3 | cost measure / boosting, CS | 89.25% | 2958.5 |
| pc3 | cost measure / covering | 89.19% | 97.0 |
| pc3 | cost measure / weighted covering | 90.08% | 554.4 |
| pc4 | Klösgen / boosting | 89.57% | 1086.8 |
| pc4 | Klösgen / boosting, GB | 89.85% | 2123.2 |
| pc4 | Klösgen / boosting, Newton | 90.33% | 1777.2 |
| pc4 | Klösgen / covering | 89.10% | 166.2 |
| pc4 | Klösgen / weighted covering | 89.23% | 859.9 |
| pc4 | WRA / boosting | 89.37% | 1247.7 |
| pc4 | WRA / boosting, GD | 89.64% | 3198.0 |
| pc4 | WRA / covering | 88.75% | 57.1 |
| pc4 | WRA / weighted covering | 88.20% | 277.3 |
| pc4 | cost measure / boosting | 90.60% | 2524.4 |
| pc4 | cost measure / boosting, CS | 89.85% | 2859.9 |
| pc4 | cost measure / covering | 88.75% | 63.1 |
| pc4 | cost measure / weighted covering | 88.41% | 344.4 |
| phoneme | Klösgen / boosting | 84.71% | 1762.4 |
| phoneme | Klösgen / boosting, GB | 85.07% | 2041.1 |
| phoneme | Klösgen / boosting, Newton | 85.08% | 1937.2 |
| phoneme | Klösgen / covering | 82.99% | 376.7 |
| phoneme | Klösgen / weighted covering | 81.75% | 897.9 |
| phoneme | WRA / boosting | 80.63% | 364.4 |
| phoneme | WRA / boosting, GD | 83.49% | 1614.3 |
| phoneme | WRA / covering | 75.24% | 58.6 |
| phoneme | WRA / weighted covering | 71.35% | 217.6 |
| phoneme | cost measure / boosting | 83.75% | 1531.0 |
| phoneme | cost measure / boosting, CS | 84.31% | 1683.7 |
| phoneme | cost measure / covering | 76.00% | 67.4 |
| phoneme | cost measure / weighted covering | 75.81% | 282.6 |
| qsar-biodeg | Klösgen / boosting | 86.07% | 1334.9 |
| qsar-biodeg | Klösgen / boosting, GB | 86.92% | 2363.5 |
| qsar-biodeg | Klösgen / boosting, Newton | 86.17% | 1750.9 |
| qsar-biodeg | Klösgen / covering | 84.94% | 231.1 |
| qsar-biodeg | Klösgen / weighted covering | 85.03% | 737.3 |
| qsar-biodeg | WRA / boosting | 86.45% | 3285.9 |
| qsar-biodeg | WRA / boosting, GD | 86.55% | 3991.4 |
| qsar-biodeg | WRA / covering | 82.00% | 91.0 |
| qsar-biodeg | WRA / weighted covering | 74.87% | 442.5 |
| qsar-biodeg | cost measure / boosting | 87.12% | 2879.5 |
| qsar-biodeg | cost measure / boosting, CS | 86.55% | 3491.5 |
| qsar-biodeg | cost measure / covering | 81.43% | 97.4 |
| qsar-biodeg | cost measure / weighted covering | 76.21% | 526.9 |
| sick | Klösgen / boosting | 98.17% | 960.1 |
| sick | Klösgen / boosting, GB | 98.33% | 1658.6 |
| sick | Klösgen / boosting, Newton | 98.25% | 1716.3 |
| sick | Klösgen / covering | 98.06% | 112.6 |
| sick | Klösgen / weighted covering | 97.83% | 470.2 |
| sick | WRA / boosting | 97.72% | 558.1 |
| sick | WRA / boosting, GD | 98.04% | 3088.3 |
| sick | WRA / covering | 97.43% | 55.4 |
| sick | WRA / weighted covering | 96.18% | 234.8 |
| sick | cost measure / boosting | 97.69% | 329.5 |
| sick | cost measure / boosting, CS | 98.06% | 2773.6 |
| sick | cost measure / covering | 97.43% | 56.4 |
| sick | cost measure / weighted covering | 96.29% | 241.1 |
| sonar | Klösgen / boosting | 84.17% | 777.2 |
| sonar | Klösgen / boosting, GB | 83.21% | 1355.7 |
| sonar | Klösgen / boosting, Newton | 85.10% | 961.1 |
| sonar | Klösgen / covering | 74.50% | 45.9 |
| sonar | Klösgen / weighted covering | 76.02% | 168.1 |
| sonar | WRA / boosting | 86.60% | 1790.8 |
| sonar | WRA / boosting, GD | 83.17% | 2142.0 |
| sonar | WRA / covering | 74.05% | 46.0 |
| sonar | WRA / weighted covering | 70.71% | 231.0 |
| sonar | cost measure / boosting | 84.67% | 1332.1 |
| sonar | cost measure / boosting, CS | 84.14% | 1885.1 |
| sonar | cost measure / covering | 74.05% | 43.4 |
| sonar | cost measure / weighted covering | 75.57% | 229.4 |
| spambase | Klösgen / boosting | 94.72% | 2567.0 |
| spambase | Klösgen / boosting, GB | 94.98% | 4430.8 |
| spambase | Klösgen / boosting, Newton | 95.13% | 2761.5 |
| spambase | Klösgen / covering | 94.11% | 524.6 |
| spambase | Klösgen / weighted covering | 94.50% | 1100.7 |
| spambase | WRA / boosting | 91.39% | 1918.1 |
| spambase | WRA / boosting, GD | 95.24% | 8709.7 |
| spambase | WRA / covering | 92.02% | 224.2 |
| spambase | WRA / weighted covering | 92.72% | 707.4 |
| spambase | cost measure / boosting | 94.83% | 4197.0 |
| spambase | cost measure / boosting, CS | 95.31% | 6721.1 |
| spambase | cost measure / covering | 92.18% | 246.6 |
| spambase | cost measure / weighted covering | 92.83% | 849.9 |
| tic-tac-toe | Klösgen / boosting | 98.54% | 1165.3 |
| tic-tac-toe | Klösgen / boosting, GB | 98.96% | 1713.1 |
| tic-tac-toe | Klösgen / boosting, Newton | 98.96% | 1502.4 |
| tic-tac-toe | Klösgen / covering | 99.17% | 76.6 |
| tic-tac-toe | Klösgen / weighted covering | 99.16% | 248.4 |
| tic-tac-toe | WRA / boosting | 88.83% | 1100.0 |
| tic-tac-toe | WRA / boosting, GD | 87.26% | 896.3 |
| tic-tac-toe | WRA / covering | 83.41% | 28.5 |
| tic-tac-toe | WRA / weighted covering | 79.74% | 117.5 |
| tic-tac-toe | cost measure / boosting | 89.87% | 1138.3 |
| tic-tac-toe | cost measure / boosting, CS | 90.29% | 1148.2 |
| tic-tac-toe | cost measure / covering | 93.12% | 40.9 |
| tic-tac-toe | cost measure / weighted covering | 93.12% | 128.2 |
| vote | Klösgen / boosting | 95.86% | 496.1 |
| vote | Klösgen / boosting, GB | 96.09% | 939.2 |
| vote | Klösgen / boosting, Newton | 96.09% | 682.2 |
| vote | Klösgen / covering | 94.04% | 36.2 |
| vote | Klösgen / weighted covering | 94.73% | 172.4 |
| vote | WRA / boosting | 95.63% | 492.9 |
| vote | WRA / boosting, GD | 95.41% | 387.1 |
| vote | WRA / covering | 94.51% | 18.5 |
| vote | WRA / weighted covering | 95.19% | 42.8 |
| vote | cost measure / boosting | 95.63% | 496.1 |
| vote | cost measure / boosting, CS | 95.87% | 425.8 |
| vote | cost measure / covering | 94.51% | 18.5 |
| vote | cost measure / weighted covering | 95.18% | 68.6 |
| wdbc | Klösgen / boosting | 95.96% | 681.7 |
| wdbc | Klösgen / boosting, GB | 96.13% | 1380.3 |
| wdbc | Klösgen / boosting, Newton | 96.66% | 1172.5 |
| wdbc | Klösgen / covering | 94.38% | 41.7 |
| wdbc | Klösgen / weighted covering | 95.78% | 177.2 |
| wdbc | WRA / boosting | 96.31% | 1516.5 |
| wdbc | WRA / boosting, GD | 96.48% | 1837.4 |
| wdbc | WRA / covering | 92.26% | 27.4 |
| wdbc | WRA / weighted covering | 92.09% | 106.2 |
| wdbc | cost measure / boosting | 96.13% | 1134.3 |
| wdbc | cost measure / boosting, CS | 96.66% | 1762.2 |
| wdbc | cost measure / covering | 92.43% | 27.9 |
| wdbc | cost measure / weighted covering | 92.44% | 112.2 |
| wilt | Klösgen / boosting | 97.23% | 928.1 |
| wilt | Klösgen / boosting, GB | 97.27% | 1107.7 |
| wilt | Klösgen / boosting, Newton | 97.29% | 1367.9 |
| wilt | Klösgen / covering | 96.92% | 98.1 |
| wilt | Klösgen / weighted covering | 96.78% | 354.4 |
| wilt | WRA / boosting | 97.33% | 825.5 |
| wilt | WRA / boosting, GD | 97.27% | 1119.0 |
| wilt | WRA / covering | 96.32% | 35.4 |
| wilt | WRA / weighted covering | 95.14% | 70.9 |
| wilt | cost measure / boosting | 97.40% | 1012.9 |
| wilt | cost measure / boosting, CS | 97.35% | 1197.7 |
| wilt | cost measure / covering | 96.28% | 36.1 |
| wilt | cost measure / weighted covering | 95.52% | 94.6 |
