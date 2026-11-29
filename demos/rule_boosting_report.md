# Rule boosting

## Setup

**Full run.** Quick sanity check instead: `python demos/rule_boosting.py`.

Rule boosting in three parts, computed in one run: a configuration that appears in several parts
is fit once per fold, so that its numbers are the same in each (ENDER with the logistic loss and CS,
its defaults, appears in all three).

Boosting: every learner is fit once per fold at its largest size and scored after each number of
rounds of its stages (boosting never changes earlier rounds). `ENDER`: 500 rules, otherwise its
defaults (shrinkage 0.1, subsample 0.25, no L2 penalty). Sizes: the rules with at least one condition
(the default rule not counted) and their conditions.

Averages over the datasets: accuracies and losses as arithmetic means of the means over the folds;
rules and conditions as shifted geometric means, exp(mean(log(x + 1))) - 1, so that the large
datasets don't dominate (except where a table says otherwise).

Protocol: 10-fold stratified cross-validation, one `DataSpec` per training fold
(`TreeDiscretizer(max_intervals=8)`). Each fit is capped at 1800s
(3600s for `letter`).

Two-class datasets: `SPECT`, `Titanic`, `banknote-authentication`, `blood-transfusion-service-center`, `breast-cancer`, `breast-w`, `churn`, `climate-model-simulation-crashes`, `colic`, `compas-two-years`, `credit-approval`, `credit-g`, `cylinder-bands`, `diabetes`, `dresses-sales`, `heart-c`, `heart-h`, `heart-statlog`, `heloc`, `hepatitis`, `ilpd`, `ionosphere`, `kc1`, `kc2`, `kr-vs-kp`, `mofn-3-7-10`, `molecular-biology_promoters`, `monks-problems-1`, `monks-problems-2`, `monks-problems-3`, `mushroom`, `ozone-level-8hr`, `pc1`, `pc3`, `pc4`, `phoneme`, `qsar-biodeg`, `sick`, `sonar`, `spambase`, `tic-tac-toe`, `vote`, `wdbc`, `wilt`.

# Part 1: Weighting models against weighting rules

On the 25 multi-class datasets (`balance-scale` (3), `cmc` (3), `dna` (3), `hayes-roth` (3), `iris` (3), `splice` (3), `wine` (3), `car` (4), `lymph` (4), `vehicle` (4), `anneal` (5), `glass` (6), `solar-flare` (6), `segment` (7), `zoo` (7), `ecoli` (8), `led24` (10), `yeast` (10), `optdigits` (10), `texture` (11), `vowel` (11), `soybean` (19), `primary-tumor` (21), `audiology` (24), `letter` (26)) and the 44 two-class datasets. Each learner is scored after each number of rounds: AdaBoost:Pypper: 1, 5, 10, 25; AdaBoost:PFossil: 1, 5, 10, 25; AdaBoost:PFoil: 1, 5, 10, 25; Slipper: 5, 10, 25, 50, 100; ENDER: 10, 25, 50, 100, 250, 500; Boomer: 10, 25, 50, 100, 250, 500. **AdaBoost:...**: the members vote without their defaults (a member whose rules don't cover an example abstains); **AdaBoost:... (defaults vote)**: such a member votes for its default class, with its full weight. ENDER: its defaults (logistic loss, CS), the fit `ENDER logistic / CS` of part 2.

## Weighting: accuracy against the number of rules

| strategy | learner | rounds | members | rules | accuracy |
|---|---|--:|--:|--:|--:|
| model weighting | AdaBoost:Pypper | 1 | 1.0 | 19.4 | 83.16% |
| model weighting | AdaBoost:Pypper | 5 | 5.0 | 79.5 | 83.69% |
| model weighting | AdaBoost:Pypper | 10 | 10.0 | 148.1 | 83.41% |
| model weighting | AdaBoost:Pypper | 25 | 25.0 | 348.0 | 83.05% |
| model weighting | AdaBoost:Pypper (defaults vote) | 1 | 1.0 | 19.4 | 83.16% |
| model weighting | AdaBoost:Pypper (defaults vote) | 5 | 5.0 | 79.5 | 82.69% |
| model weighting | AdaBoost:Pypper (defaults vote) | 10 | 10.0 | 148.1 | 82.76% |
| model weighting | AdaBoost:Pypper (defaults vote) | 25 | 25.0 | 348.0 | 82.66% |
| model weighting | AdaBoost:PFossil | 1 | 1.0 | 19.2 | 82.55% |
| model weighting | AdaBoost:PFossil | 5 | 5.0 | 92.8 | 83.32% |
| model weighting | AdaBoost:PFossil | 10 | 10.0 | 185.9 | 83.69% |
| model weighting | AdaBoost:PFossil | 25 | 25.0 | 479.5 | 84.15% |
| model weighting | AdaBoost:PFossil (defaults vote) | 1 | 1.0 | 19.2 | 82.55% |
| model weighting | AdaBoost:PFossil (defaults vote) | 5 | 5.0 | 92.8 | 82.95% |
| model weighting | AdaBoost:PFossil (defaults vote) | 10 | 10.0 | 185.9 | 82.94% |
| model weighting | AdaBoost:PFossil (defaults vote) | 25 | 25.0 | 479.5 | 83.19% |
| model weighting | AdaBoost:PFoil | 1 | 1.0 | 99.0 | 84.38% |
| model weighting | AdaBoost:PFoil | 5 | 5.0 | 469.5 | 84.47% |
| model weighting | AdaBoost:PFoil | 10 | 10.0 | 847.7 | 84.80% |
| model weighting | AdaBoost:PFoil | 25 | 25.0 | 1786.4 | 85.36% |
| model weighting | AdaBoost:PFoil (defaults vote) | 1 | 1.0 | 99.0 | 84.38% |
| model weighting | AdaBoost:PFoil (defaults vote) | 5 | 5.0 | 469.5 | 84.48% |
| model weighting | AdaBoost:PFoil (defaults vote) | 10 | 10.0 | 847.7 | 84.78% |
| model weighting | AdaBoost:PFoil (defaults vote) | 25 | 25.0 | 1786.4 | 85.33% |
| rule weighting | Slipper | 5 |  | 9.3 | 81.54% |
| rule weighting | Slipper | 10 |  | 19.4 | 83.74% |
| rule weighting | Slipper | 25 |  | 46.8 | 84.99% |
| rule weighting | Slipper | 50 |  | 86.8 | 85.27% |
| rule weighting | Slipper | 100 |  | 153.7 | 85.52% |
| rule weighting | ENDER | 10 |  | 8.6 | 72.54% |
| rule weighting | ENDER | 25 |  | 20.6 | 78.56% |
| rule weighting | ENDER | 50 |  | 40.5 | 81.47% |
| rule weighting | ENDER | 100 |  | 80.2 | 83.39% |
| rule weighting | ENDER | 250 |  | 199.8 | 84.94% |
| rule weighting | ENDER | 500 |  | 393.9 | 85.57% |
| rule weighting | Boomer | 10 |  | 8.4 | 79.28% |
| rule weighting | Boomer | 25 |  | 19.5 | 83.25% |
| rule weighting | Boomer | 50 |  | 35.8 | 84.88% |
| rule weighting | Boomer | 100 |  | 63.7 | 85.73% |
| rule weighting | Boomer | 250 |  | 132.2 | 86.33% |
| rule weighting | Boomer | 500 |  | 222.6 | 86.40% |

Members: the AdaBoost members, on average -- fewer than the rounds only where even twice as many rounds didn't give members better than random guessing. Rules: arithmetic means here; the paper's figure takes shifted geometric means of the per-dataset table.

![accuracy against the number of rules](rule_boosting_plots/rule_boosting_weighting.png)

## Weighting: at the largest size

Every learner after its last round, sorted by mean rank (accuracy rank across datasets).

| learner | strategy | rules | accuracy | mean rank |
|---|---|--:|--:|--:|
| Boomer | rule weighting | 222.6 | 86.40% | 3.48 |
| ENDER | rule weighting | 393.9 | 85.57% | 3.69 |
| Slipper | rule weighting | 153.7 | 85.52% | 4.78 |
| AdaBoost:Pypper (defaults vote) | model weighting | 348.0 | 82.66% | 4.88 |
| AdaBoost:PFoil | model weighting | 1786.4 | 85.36% | 4.91 |
| AdaBoost:PFoil (defaults vote) | model weighting | 1786.4 | 85.33% | 5.09 |
| AdaBoost:PFossil | model weighting | 479.5 | 84.15% | 5.49 |
| AdaBoost:PFossil (defaults vote) | model weighting | 479.5 | 83.19% | 5.66 |
| AdaBoost:Pypper | model weighting | 348.0 | 83.05% | 7.01 |

## Weighting: per dataset (mean across folds)

| dataset | learner | accuracy | n_rules |
|---|---|---|---|
| SPECT | AdaBoost:PFoil (defaults vote)@1 | 82.05% | 25.8 |
| SPECT | AdaBoost:PFoil (defaults vote)@10 | 82.38% | 230.0 |
| SPECT | AdaBoost:PFoil (defaults vote)@25 | 82.02% | 434.2 |
| SPECT | AdaBoost:PFoil (defaults vote)@5 | 81.64% | 135.5 |
| SPECT | AdaBoost:PFoil@1 | 82.05% | 25.8 |
| SPECT | AdaBoost:PFoil@10 | 82.38% | 230.0 |
| SPECT | AdaBoost:PFoil@25 | 82.02% | 434.2 |
| SPECT | AdaBoost:PFoil@5 | 81.64% | 135.5 |
| SPECT | AdaBoost:PFossil (defaults vote)@1 | 78.68% | 9.7 |
| SPECT | AdaBoost:PFossil (defaults vote)@10 | 81.67% | 49.4 |
| SPECT | AdaBoost:PFossil (defaults vote)@25 | 83.50% | 140.9 |
| SPECT | AdaBoost:PFossil (defaults vote)@5 | 83.13% | 23.4 |
| SPECT | AdaBoost:PFossil@1 | 78.68% | 9.7 |
| SPECT | AdaBoost:PFossil@10 | 77.92% | 49.4 |
| SPECT | AdaBoost:PFossil@25 | 77.92% | 140.9 |
| SPECT | AdaBoost:PFossil@5 | 79.03% | 23.4 |
| SPECT | AdaBoost:Pypper (defaults vote)@1 | 80.85% | 4.4 |
| SPECT | AdaBoost:Pypper (defaults vote)@10 | 80.53% | 42.2 |
| SPECT | AdaBoost:Pypper (defaults vote)@25 | 83.12% | 102.2 |
| SPECT | AdaBoost:Pypper (defaults vote)@5 | 83.13% | 22.3 |
| SPECT | AdaBoost:Pypper@1 | 80.85% | 4.4 |
| SPECT | AdaBoost:Pypper@10 | 77.15% | 42.2 |
| SPECT | AdaBoost:Pypper@25 | 80.11% | 102.2 |
| SPECT | AdaBoost:Pypper@5 | 79.03% | 22.3 |
| SPECT | Boomer@10 | 82.81% | 8.2 |
| SPECT | Boomer@100 | 83.49% | 45.6 |
| SPECT | Boomer@25 | 83.90% | 16.1 |
| SPECT | Boomer@250 | 81.99% | 77.5 |
| SPECT | Boomer@50 | 83.50% | 28.0 |
| SPECT | Boomer@500 | 83.11% | 105.0 |
| SPECT | ENDER@10 | 79.42% | 8.6 |
| SPECT | ENDER@100 | 84.26% | 61.3 |
| SPECT | ENDER@25 | 79.42% | 18.1 |
| SPECT | ENDER@250 | 83.89% | 158.5 |
| SPECT | ENDER@50 | 84.27% | 32.1 |
| SPECT | ENDER@500 | 84.63% | 319.3 |
| SPECT | Slipper@10 | 84.25% | 4.9 |
| SPECT | Slipper@100 | 81.20% | 43.4 |
| SPECT | Slipper@25 | 81.99% | 13.4 |
| SPECT | Slipper@5 | 84.25% | 2.4 |
| SPECT | Slipper@50 | 81.97% | 25.8 |
| Titanic | AdaBoost:PFoil (defaults vote)@1 | 78.76% | 107.7 |
| Titanic | AdaBoost:PFoil (defaults vote)@10 | 77.84% | 881.9 |
| Titanic | AdaBoost:PFoil (defaults vote)@25 | 78.46% | 1729.2 |
| Titanic | AdaBoost:PFoil (defaults vote)@5 | 78.00% | 506.4 |
| Titanic | AdaBoost:PFoil@1 | 78.76% | 107.7 |
| Titanic | AdaBoost:PFoil@10 | 77.84% | 881.9 |
| Titanic | AdaBoost:PFoil@25 | 78.38% | 1729.2 |
| Titanic | AdaBoost:PFoil@5 | 77.92% | 506.4 |
| Titanic | AdaBoost:PFossil (defaults vote)@1 | 77.77% | 5.1 |
| Titanic | AdaBoost:PFossil (defaults vote)@10 | 78.23% | 45.8 |
| Titanic | AdaBoost:PFossil (defaults vote)@25 | 77.84% | 116.6 |
| Titanic | AdaBoost:PFossil (defaults vote)@5 | 77.84% | 21.8 |
| Titanic | AdaBoost:PFossil@1 | 77.77% | 5.1 |
| Titanic | AdaBoost:PFossil@10 | 78.61% | 45.8 |
| Titanic | AdaBoost:PFossil@25 | 78.38% | 116.6 |
| Titanic | AdaBoost:PFossil@5 | 78.00% | 21.8 |
| Titanic | AdaBoost:Pypper (defaults vote)@1 | 79.68% | 7.1 |
| Titanic | AdaBoost:Pypper (defaults vote)@10 | 78.69% | 59.1 |
| Titanic | AdaBoost:Pypper (defaults vote)@25 | 79.22% | 141.2 |
| Titanic | AdaBoost:Pypper (defaults vote)@5 | 78.23% | 30.2 |
| Titanic | AdaBoost:Pypper@1 | 79.68% | 7.1 |
| Titanic | AdaBoost:Pypper@10 | 77.39% | 59.1 |
| Titanic | AdaBoost:Pypper@25 | 78.15% | 141.2 |
| Titanic | AdaBoost:Pypper@5 | 78.07% | 30.2 |
| Titanic | Boomer@10 | 79.76% | 7.0 |
| Titanic | Boomer@100 | 78.76% | 64.8 |
| Titanic | Boomer@25 | 80.44% | 17.9 |
| Titanic | Boomer@250 | 77.31% | 136.1 |
| Titanic | Boomer@50 | 79.98% | 36.1 |
| Titanic | Boomer@500 | 77.84% | 222.9 |
| Titanic | ENDER@10 | 78.38% | 9.5 |
| Titanic | ENDER@100 | 78.84% | 86.6 |
| Titanic | ENDER@25 | 78.99% | 21.5 |
| Titanic | ENDER@250 | 79.91% | 219.8 |
| Titanic | ENDER@50 | 79.14% | 41.9 |
| Titanic | ENDER@500 | 80.14% | 432.6 |
| Titanic | Slipper@10 | 79.68% | 6.3 |
| Titanic | Slipper@100 | 78.23% | 44.4 |
| Titanic | Slipper@25 | 79.68% | 14.8 |
| Titanic | Slipper@5 | 78.99% | 3.0 |
| Titanic | Slipper@50 | 79.52% | 26.1 |
| anneal | AdaBoost:PFoil (defaults vote)@1 | 97.21% | 25.9 |
| anneal | AdaBoost:PFoil (defaults vote)@10 | 99.33% | 264.2 |
| anneal | AdaBoost:PFoil (defaults vote)@25 | 99.33% | 629.1 |
| anneal | AdaBoost:PFoil (defaults vote)@5 | 98.88% | 137.2 |
| anneal | AdaBoost:PFoil@1 | 97.21% | 25.9 |
| anneal | AdaBoost:PFoil@10 | 99.66% | 264.2 |
| anneal | AdaBoost:PFoil@25 | 99.33% | 629.1 |
| anneal | AdaBoost:PFoil@5 | 99.11% | 137.2 |
| anneal | AdaBoost:PFossil (defaults vote)@1 | 99.22% | 17.8 |
| anneal | AdaBoost:PFossil (defaults vote)@10 | 99.55% | 196.3 |
| anneal | AdaBoost:PFossil (defaults vote)@25 | 99.22% | 478.2 |
| anneal | AdaBoost:PFossil (defaults vote)@5 | 99.66% | 99.4 |
| anneal | AdaBoost:PFossil@1 | 99.22% | 17.8 |
| anneal | AdaBoost:PFossil@10 | 99.66% | 196.3 |
| anneal | AdaBoost:PFossil@25 | 99.55% | 478.2 |
| anneal | AdaBoost:PFossil@5 | 99.66% | 99.4 |
| anneal | AdaBoost:Pypper (defaults vote)@1 | 95.44% | 14.3 |
| anneal | AdaBoost:Pypper (defaults vote)@10 | 99.22% | 104.9 |
| anneal | AdaBoost:Pypper (defaults vote)@25 | 99.55% | 243.3 |
| anneal | AdaBoost:Pypper (defaults vote)@5 | 98.89% | 55.8 |
| anneal | AdaBoost:Pypper@1 | 95.44% | 14.3 |
| anneal | AdaBoost:Pypper@10 | 98.66% | 104.9 |
| anneal | AdaBoost:Pypper@25 | 95.65% | 243.3 |
| anneal | AdaBoost:Pypper@5 | 98.66% | 55.8 |
| anneal | Boomer@10 | 96.55% | 8.7 |
| anneal | Boomer@100 | 98.44% | 34.2 |
| anneal | Boomer@25 | 97.88% | 14.6 |
| anneal | Boomer@250 | 99.00% | 54.4 |
| anneal | Boomer@50 | 98.44% | 22.4 |
| anneal | Boomer@500 | 99.55% | 68.7 |
| anneal | ENDER@10 | 76.17% | 8.6 |
| anneal | ENDER@100 | 96.99% | 51.8 |
| anneal | ENDER@25 | 86.52% | 17.1 |
| anneal | ENDER@250 | 98.66% | 135.4 |
| anneal | ENDER@50 | 96.66% | 29.2 |
| anneal | ENDER@500 | 99.44% | 259.2 |
| anneal | Slipper@10 | 98.44% | 22.6 |
| anneal | Slipper@100 | 99.44% | 90.4 |
| anneal | Slipper@25 | 99.66% | 41.4 |
| anneal | Slipper@5 | 98.22% | 13.7 |
| anneal | Slipper@50 | 99.55% | 60.7 |
| audiology | AdaBoost:PFoil (defaults vote)@1 | 77.04% | 42.3 |
| audiology | AdaBoost:PFoil (defaults vote)@10 | 76.66% | 318.2 |
| audiology | AdaBoost:PFoil (defaults vote)@25 | 81.48% | 788.5 |
| audiology | AdaBoost:PFoil (defaults vote)@5 | 75.30% | 162.3 |
| audiology | AdaBoost:PFoil@1 | 77.04% | 42.3 |
| audiology | AdaBoost:PFoil@10 | 78.40% | 318.2 |
| audiology | AdaBoost:PFoil@25 | 82.83% | 788.5 |
| audiology | AdaBoost:PFoil@5 | 77.92% | 162.3 |
| audiology | AdaBoost:PFossil (defaults vote)@1 | 77.89% | 43.3 |
| audiology | AdaBoost:PFossil (defaults vote)@10 | 77.91% | 466.3 |
| audiology | AdaBoost:PFossil (defaults vote)@25 | 80.14% | 1085.6 |
| audiology | AdaBoost:PFossil (defaults vote)@5 | 78.77% | 243.7 |
| audiology | AdaBoost:PFossil@1 | 77.89% | 43.3 |
| audiology | AdaBoost:PFossil@10 | 78.77% | 466.3 |
| audiology | AdaBoost:PFossil@25 | 81.40% | 1085.6 |
| audiology | AdaBoost:PFossil@5 | 79.66% | 243.7 |
| audiology | AdaBoost:Pypper (defaults vote)@1 | 66.84% | 13.8 |
| audiology | AdaBoost:Pypper (defaults vote)@10 | 49.64% | 101.7 |
| audiology | AdaBoost:Pypper (defaults vote)@25 | 47.79% | 247.2 |
| audiology | AdaBoost:Pypper (defaults vote)@5 | 51.46% | 56.6 |
| audiology | AdaBoost:Pypper@1 | 66.84% | 13.8 |
| audiology | AdaBoost:Pypper@10 | 77.89% | 101.7 |
| audiology | AdaBoost:Pypper@25 | 79.27% | 247.2 |
| audiology | AdaBoost:Pypper@5 | 73.46% | 56.6 |
| audiology | Boomer@10 | 69.92% | 8.9 |
| audiology | Boomer@100 | 79.21% | 33.3 |
| audiology | Boomer@25 | 77.43% | 14.4 |
| audiology | Boomer@250 | 83.24% | 54.9 |
| audiology | Boomer@50 | 78.34% | 23.4 |
| audiology | Boomer@500 | 84.11% | 69.0 |
| audiology | ENDER@10 | 55.85% | 9.9 |
| audiology | ENDER@100 | 75.28% | 88.9 |
| audiology | ENDER@25 | 61.11% | 24.4 |
| audiology | ENDER@250 | 77.45% | 205.9 |
| audiology | ENDER@50 | 71.76% | 46.7 |
| audiology | ENDER@500 | 80.55% | 373.3 |
| audiology | Slipper@10 | 80.08% | 82.0 |
| audiology | Slipper@100 | 81.44% | 391.3 |
| audiology | Slipper@25 | 78.36% | 168.6 |
| audiology | Slipper@5 | 75.26% | 41.7 |
| audiology | Slipper@50 | 80.55% | 266.4 |
| balance-scale | AdaBoost:PFoil (defaults vote)@1 | 82.87% | 72.7 |
| balance-scale | AdaBoost:PFoil (defaults vote)@10 | 81.92% | 814.5 |
| balance-scale | AdaBoost:PFoil (defaults vote)@25 | 80.15% | 2169.7 |
| balance-scale | AdaBoost:PFoil (defaults vote)@5 | 82.23% | 381.1 |
| balance-scale | AdaBoost:PFoil@1 | 82.87% | 72.7 |
| balance-scale | AdaBoost:PFoil@10 | 82.24% | 814.5 |
| balance-scale | AdaBoost:PFoil@25 | 80.30% | 2169.7 |
| balance-scale | AdaBoost:PFoil@5 | 82.55% | 381.1 |
| balance-scale | AdaBoost:PFossil (defaults vote)@1 | 81.60% | 26.0 |
| balance-scale | AdaBoost:PFossil (defaults vote)@10 | 83.36% | 260.0 |
| balance-scale | AdaBoost:PFossil (defaults vote)@25 | 84.47% | 719.1 |
| balance-scale | AdaBoost:PFossil (defaults vote)@5 | 83.35% | 112.6 |
| balance-scale | AdaBoost:PFossil@1 | 81.60% | 26.0 |
| balance-scale | AdaBoost:PFossil@10 | 84.81% | 260.0 |
| balance-scale | AdaBoost:PFossil@25 | 84.80% | 719.1 |
| balance-scale | AdaBoost:PFossil@5 | 84.48% | 112.6 |
| balance-scale | AdaBoost:Pypper (defaults vote)@1 | 81.75% | 15.8 |
| balance-scale | AdaBoost:Pypper (defaults vote)@10 | 83.03% | 111.5 |
| balance-scale | AdaBoost:Pypper (defaults vote)@25 | 84.15% | 284.9 |
| balance-scale | AdaBoost:Pypper (defaults vote)@5 | 82.07% | 59.4 |
| balance-scale | AdaBoost:Pypper@1 | 81.75% | 15.8 |
| balance-scale | AdaBoost:Pypper@10 | 82.23% | 111.5 |
| balance-scale | AdaBoost:Pypper@25 | 78.54% | 284.9 |
| balance-scale | AdaBoost:Pypper@5 | 82.40% | 59.4 |
| balance-scale | Boomer@10 | 81.90% | 10.0 |
| balance-scale | Boomer@100 | 88.62% | 75.1 |
| balance-scale | Boomer@25 | 87.35% | 24.5 |
| balance-scale | Boomer@250 | 90.07% | 136.8 |
| balance-scale | Boomer@50 | 87.98% | 44.4 |
| balance-scale | Boomer@500 | 90.23% | 211.8 |
| balance-scale | ENDER@10 | 79.68% | 9.3 |
| balance-scale | ENDER@100 | 91.05% | 79.5 |
| balance-scale | ENDER@25 | 85.11% | 22.3 |
| balance-scale | ENDER@250 | 91.84% | 192.4 |
| balance-scale | ENDER@50 | 88.96% | 41.2 |
| balance-scale | ENDER@500 | 92.00% | 378.1 |
| balance-scale | Slipper@10 | 80.14% | 20.9 |
| balance-scale | Slipper@100 | 88.16% | 157.2 |
| balance-scale | Slipper@25 | 86.72% | 48.9 |
| balance-scale | Slipper@5 | 74.55% | 10.8 |
| balance-scale | Slipper@50 | 88.16% | 92.7 |
| banknote-authentication | AdaBoost:PFoil (defaults vote)@1 | 98.40% | 25.7 |
| banknote-authentication | AdaBoost:PFoil (defaults vote)@10 | 98.98% | 226.6 |
| banknote-authentication | AdaBoost:PFoil (defaults vote)@25 | 98.98% | 476.5 |
| banknote-authentication | AdaBoost:PFoil (defaults vote)@5 | 98.98% | 123.1 |
| banknote-authentication | AdaBoost:PFoil@1 | 98.40% | 25.7 |
| banknote-authentication | AdaBoost:PFoil@10 | 98.98% | 226.6 |
| banknote-authentication | AdaBoost:PFoil@25 | 98.98% | 476.5 |
| banknote-authentication | AdaBoost:PFoil@5 | 98.98% | 123.1 |
| banknote-authentication | AdaBoost:PFossil (defaults vote)@1 | 99.20% | 14.0 |
| banknote-authentication | AdaBoost:PFossil (defaults vote)@10 | 99.05% | 101.5 |
| banknote-authentication | AdaBoost:PFossil (defaults vote)@25 | 99.05% | 252.2 |
| banknote-authentication | AdaBoost:PFossil (defaults vote)@5 | 99.20% | 53.2 |
| banknote-authentication | AdaBoost:PFossil@1 | 99.20% | 14.0 |
| banknote-authentication | AdaBoost:PFossil@10 | 99.05% | 101.5 |
| banknote-authentication | AdaBoost:PFossil@25 | 99.13% | 252.2 |
| banknote-authentication | AdaBoost:PFossil@5 | 99.13% | 53.2 |
| banknote-authentication | AdaBoost:Pypper (defaults vote)@1 | 98.61% | 10.4 |
| banknote-authentication | AdaBoost:Pypper (defaults vote)@10 | 99.05% | 81.5 |
| banknote-authentication | AdaBoost:Pypper (defaults vote)@25 | 99.05% | 187.2 |
| banknote-authentication | AdaBoost:Pypper (defaults vote)@5 | 99.20% | 45.7 |
| banknote-authentication | AdaBoost:Pypper@1 | 98.61% | 10.4 |
| banknote-authentication | AdaBoost:Pypper@10 | 98.69% | 81.5 |
| banknote-authentication | AdaBoost:Pypper@25 | 98.98% | 187.2 |
| banknote-authentication | AdaBoost:Pypper@5 | 98.83% | 45.7 |
| banknote-authentication | Boomer@10 | 92.57% | 6.2 |
| banknote-authentication | Boomer@100 | 98.69% | 34.7 |
| banknote-authentication | Boomer@25 | 97.38% | 12.1 |
| banknote-authentication | Boomer@250 | 99.13% | 54.6 |
| banknote-authentication | Boomer@50 | 98.40% | 21.0 |
| banknote-authentication | Boomer@500 | 99.13% | 63.1 |
| banknote-authentication | ENDER@10 | 90.46% | 6.4 |
| banknote-authentication | ENDER@100 | 97.52% | 39.8 |
| banknote-authentication | ENDER@25 | 91.99% | 11.6 |
| banknote-authentication | ENDER@250 | 98.69% | 103.8 |
| banknote-authentication | ENDER@50 | 94.53% | 21.9 |
| banknote-authentication | ENDER@500 | 98.76% | 205.2 |
| banknote-authentication | Slipper@10 | 96.65% | 6.5 |
| banknote-authentication | Slipper@100 | 99.20% | 40.4 |
| banknote-authentication | Slipper@25 | 98.54% | 15.7 |
| banknote-authentication | Slipper@5 | 93.00% | 3.6 |
| banknote-authentication | Slipper@50 | 99.20% | 27.9 |
| blood-transfusion-service-center | AdaBoost:PFoil (defaults vote)@1 | 76.07% | 57.4 |
| blood-transfusion-service-center | AdaBoost:PFoil (defaults vote)@10 | 78.21% | 496.8 |
| blood-transfusion-service-center | AdaBoost:PFoil (defaults vote)@25 | 78.20% | 1050.1 |
| blood-transfusion-service-center | AdaBoost:PFoil (defaults vote)@5 | 77.67% | 273.8 |
| blood-transfusion-service-center | AdaBoost:PFoil@1 | 76.07% | 57.4 |
| blood-transfusion-service-center | AdaBoost:PFoil@10 | 78.21% | 496.8 |
| blood-transfusion-service-center | AdaBoost:PFoil@25 | 78.20% | 1050.1 |
| blood-transfusion-service-center | AdaBoost:PFoil@5 | 77.67% | 273.8 |
| blood-transfusion-service-center | AdaBoost:PFossil (defaults vote)@1 | 76.86% | 1.9 |
| blood-transfusion-service-center | AdaBoost:PFossil (defaults vote)@10 | 77.94% | 10.8 |
| blood-transfusion-service-center | AdaBoost:PFossil (defaults vote)@25 | 79.00% | 27.6 |
| blood-transfusion-service-center | AdaBoost:PFossil (defaults vote)@5 | 78.20% | 5.7 |
| blood-transfusion-service-center | AdaBoost:PFossil@1 | 76.86% | 1.9 |
| blood-transfusion-service-center | AdaBoost:PFossil@10 | 69.80% | 10.8 |
| blood-transfusion-service-center | AdaBoost:PFossil@25 | 69.40% | 27.6 |
| blood-transfusion-service-center | AdaBoost:PFossil@5 | 72.73% | 5.7 |
| blood-transfusion-service-center | AdaBoost:Pypper (defaults vote)@1 | 78.47% | 4.6 |
| blood-transfusion-service-center | AdaBoost:Pypper (defaults vote)@10 | 78.74% | 35.0 |
| blood-transfusion-service-center | AdaBoost:Pypper (defaults vote)@25 | 78.20% | 84.5 |
| blood-transfusion-service-center | AdaBoost:Pypper (defaults vote)@5 | 78.20% | 18.1 |
| blood-transfusion-service-center | AdaBoost:Pypper@1 | 78.47% | 4.6 |
| blood-transfusion-service-center | AdaBoost:Pypper@10 | 77.40% | 35.0 |
| blood-transfusion-service-center | AdaBoost:Pypper@25 | 78.20% | 84.5 |
| blood-transfusion-service-center | AdaBoost:Pypper@5 | 76.73% | 18.1 |
| blood-transfusion-service-center | Boomer@10 | 75.94% | 7.6 |
| blood-transfusion-service-center | Boomer@100 | 78.20% | 38.2 |
| blood-transfusion-service-center | Boomer@25 | 76.86% | 16.3 |
| blood-transfusion-service-center | Boomer@250 | 78.07% | 59.6 |
| blood-transfusion-service-center | Boomer@50 | 77.80% | 26.7 |
| blood-transfusion-service-center | Boomer@500 | 77.67% | 76.8 |
| blood-transfusion-service-center | ENDER@10 | 76.21% | 6.9 |
| blood-transfusion-service-center | ENDER@100 | 76.74% | 62.3 |
| blood-transfusion-service-center | ENDER@25 | 76.21% | 17.0 |
| blood-transfusion-service-center | ENDER@250 | 78.20% | 143.4 |
| blood-transfusion-service-center | ENDER@50 | 75.81% | 32.0 |
| blood-transfusion-service-center | ENDER@500 | 77.53% | 261.2 |
| blood-transfusion-service-center | Slipper@10 | 78.33% | 5.6 |
| blood-transfusion-service-center | Slipper@100 | 77.93% | 35.9 |
| blood-transfusion-service-center | Slipper@25 | 78.20% | 13.6 |
| blood-transfusion-service-center | Slipper@5 | 76.73% | 2.8 |
| blood-transfusion-service-center | Slipper@50 | 77.66% | 21.7 |
| breast-cancer | AdaBoost:PFoil (defaults vote)@1 | 72.02% | 43.2 |
| breast-cancer | AdaBoost:PFoil (defaults vote)@10 | 70.62% | 359.3 |
| breast-cancer | AdaBoost:PFoil (defaults vote)@25 | 69.58% | 613.6 |
| breast-cancer | AdaBoost:PFoil (defaults vote)@5 | 70.27% | 215.7 |
| breast-cancer | AdaBoost:PFoil@1 | 72.02% | 43.2 |
| breast-cancer | AdaBoost:PFoil@10 | 70.27% | 359.3 |
| breast-cancer | AdaBoost:PFoil@25 | 69.94% | 613.6 |
| breast-cancer | AdaBoost:PFoil@5 | 70.62% | 215.7 |
| breast-cancer | AdaBoost:PFossil (defaults vote)@1 | 69.26% | 7.4 |
| breast-cancer | AdaBoost:PFossil (defaults vote)@10 | 71.66% | 75.7 |
| breast-cancer | AdaBoost:PFossil (defaults vote)@25 | 72.40% | 215.3 |
| breast-cancer | AdaBoost:PFossil (defaults vote)@5 | 69.22% | 35.0 |
| breast-cancer | AdaBoost:PFossil@1 | 69.26% | 7.4 |
| breast-cancer | AdaBoost:PFossil@10 | 71.31% | 75.7 |
| breast-cancer | AdaBoost:PFossil@25 | 68.53% | 215.3 |
| breast-cancer | AdaBoost:PFossil@5 | 68.17% | 35.0 |
| breast-cancer | AdaBoost:Pypper (defaults vote)@1 | 74.84% | 2.4 |
| breast-cancer | AdaBoost:Pypper (defaults vote)@10 | 74.11% | 43.9 |
| breast-cancer | AdaBoost:Pypper (defaults vote)@25 | 71.33% | 117.2 |
| breast-cancer | AdaBoost:Pypper (defaults vote)@5 | 73.44% | 18.9 |
| breast-cancer | AdaBoost:Pypper@1 | 74.84% | 2.4 |
| breast-cancer | AdaBoost:Pypper@10 | 67.09% | 43.9 |
| breast-cancer | AdaBoost:Pypper@25 | 68.49% | 117.2 |
| breast-cancer | AdaBoost:Pypper@5 | 69.52% | 18.9 |
| breast-cancer | Boomer@10 | 72.38% | 8.8 |
| breast-cancer | Boomer@100 | 68.17% | 57.1 |
| breast-cancer | Boomer@25 | 72.39% | 19.5 |
| breast-cancer | Boomer@250 | 70.30% | 107.9 |
| breast-cancer | Boomer@50 | 69.56% | 33.9 |
| breast-cancer | Boomer@500 | 68.93% | 183.0 |
| breast-cancer | ENDER@10 | 70.30% | 10.0 |
| breast-cancer | ENDER@100 | 72.76% | 96.5 |
| breast-cancer | ENDER@25 | 71.70% | 24.4 |
| breast-cancer | ENDER@250 | 72.03% | 237.0 |
| breast-cancer | ENDER@50 | 73.08% | 48.8 |
| breast-cancer | ENDER@500 | 72.39% | 458.4 |
| breast-cancer | Slipper@10 | 72.72% | 6.3 |
| breast-cancer | Slipper@100 | 70.27% | 46.6 |
| breast-cancer | Slipper@25 | 72.72% | 15.6 |
| breast-cancer | Slipper@5 | 73.78% | 2.6 |
| breast-cancer | Slipper@50 | 69.57% | 28.4 |
| breast-w | AdaBoost:PFoil (defaults vote)@1 | 95.85% | 17.1 |
| breast-w | AdaBoost:PFoil (defaults vote)@10 | 96.42% | 193.9 |
| breast-w | AdaBoost:PFoil (defaults vote)@25 | 95.71% | 477.0 |
| breast-w | AdaBoost:PFoil (defaults vote)@5 | 96.57% | 103.0 |
| breast-w | AdaBoost:PFoil@1 | 95.85% | 17.1 |
| breast-w | AdaBoost:PFoil@10 | 96.42% | 193.9 |
| breast-w | AdaBoost:PFoil@25 | 96.42% | 477.0 |
| breast-w | AdaBoost:PFoil@5 | 96.57% | 103.0 |
| breast-w | AdaBoost:PFossil (defaults vote)@1 | 94.13% | 15.6 |
| breast-w | AdaBoost:PFossil (defaults vote)@10 | 95.85% | 196.5 |
| breast-w | AdaBoost:PFossil (defaults vote)@25 | 95.71% | 454.1 |
| breast-w | AdaBoost:PFossil (defaults vote)@5 | 95.56% | 104.3 |
| breast-w | AdaBoost:PFossil@1 | 94.13% | 15.6 |
| breast-w | AdaBoost:PFossil@10 | 96.13% | 196.5 |
| breast-w | AdaBoost:PFossil@25 | 96.13% | 454.1 |
| breast-w | AdaBoost:PFossil@5 | 95.84% | 104.3 |
| breast-w | AdaBoost:Pypper (defaults vote)@1 | 94.57% | 6.4 |
| breast-w | AdaBoost:Pypper (defaults vote)@10 | 94.85% | 66.6 |
| breast-w | AdaBoost:Pypper (defaults vote)@25 | 95.57% | 167.9 |
| breast-w | AdaBoost:Pypper (defaults vote)@5 | 95.13% | 33.9 |
| breast-w | AdaBoost:Pypper@1 | 94.57% | 6.4 |
| breast-w | AdaBoost:Pypper@10 | 95.56% | 66.6 |
| breast-w | AdaBoost:Pypper@25 | 96.13% | 167.9 |
| breast-w | AdaBoost:Pypper@5 | 95.56% | 33.9 |
| breast-w | Boomer@10 | 94.85% | 9.3 |
| breast-w | Boomer@100 | 96.57% | 57.1 |
| breast-w | Boomer@25 | 95.71% | 21.5 |
| breast-w | Boomer@250 | 96.57% | 97.0 |
| breast-w | Boomer@50 | 96.42% | 36.5 |
| breast-w | Boomer@500 | 96.42% | 144.0 |
| breast-w | ENDER@10 | 90.99% | 9.9 |
| breast-w | ENDER@100 | 96.57% | 96.8 |
| breast-w | ENDER@25 | 95.42% | 24.6 |
| breast-w | ENDER@250 | 96.71% | 234.1 |
| breast-w | ENDER@50 | 96.57% | 48.9 |
| breast-w | ENDER@500 | 96.85% | 430.7 |
| breast-w | Slipper@10 | 95.00% | 6.2 |
| breast-w | Slipper@100 | 96.14% | 46.8 |
| breast-w | Slipper@25 | 96.42% | 16.3 |
| breast-w | Slipper@5 | 95.57% | 3.0 |
| breast-w | Slipper@50 | 95.99% | 29.1 |
| car | AdaBoost:PFoil (defaults vote)@1 | 96.70% | 75.4 |
| car | AdaBoost:PFoil (defaults vote)@10 | 98.03% | 744.1 |
| car | AdaBoost:PFoil (defaults vote)@25 | 98.50% | 1912.5 |
| car | AdaBoost:PFoil (defaults vote)@5 | 97.40% | 365.0 |
| car | AdaBoost:PFoil@1 | 96.70% | 75.4 |
| car | AdaBoost:PFoil@10 | 98.15% | 744.1 |
| car | AdaBoost:PFoil@25 | 98.50% | 1912.5 |
| car | AdaBoost:PFoil@5 | 97.51% | 365.0 |
| car | AdaBoost:PFossil (defaults vote)@1 | 93.87% | 16.2 |
| car | AdaBoost:PFossil (defaults vote)@10 | 97.74% | 288.6 |
| car | AdaBoost:PFossil (defaults vote)@25 | 97.80% | 814.0 |
| car | AdaBoost:PFossil (defaults vote)@5 | 97.40% | 135.2 |
| car | AdaBoost:PFossil@1 | 93.87% | 16.2 |
| car | AdaBoost:PFossil@10 | 98.21% | 288.6 |
| car | AdaBoost:PFossil@25 | 98.15% | 814.0 |
| car | AdaBoost:PFossil@5 | 98.15% | 135.2 |
| car | AdaBoost:Pypper (defaults vote)@1 | 92.36% | 29.7 |
| car | AdaBoost:Pypper (defaults vote)@10 | 97.34% | 216.1 |
| car | AdaBoost:Pypper (defaults vote)@25 | 97.86% | 478.0 |
| car | AdaBoost:Pypper (defaults vote)@5 | 96.41% | 121.3 |
| car | AdaBoost:Pypper@1 | 92.36% | 29.7 |
| car | AdaBoost:Pypper@10 | 97.97% | 216.1 |
| car | AdaBoost:Pypper@25 | 95.02% | 478.0 |
| car | AdaBoost:Pypper@5 | 97.74% | 121.3 |
| car | Boomer@10 | 75.40% | 5.0 |
| car | Boomer@100 | 95.31% | 57.3 |
| car | Boomer@25 | 87.79% | 14.4 |
| car | Boomer@250 | 98.32% | 135.3 |
| car | Boomer@50 | 92.13% | 27.8 |
| car | Boomer@500 | 99.19% | 227.8 |
| car | ENDER@10 | 70.02% | 3.9 |
| car | ENDER@100 | 88.54% | 42.3 |
| car | ENDER@25 | 70.02% | 7.9 |
| car | ENDER@250 | 93.00% | 118.2 |
| car | ENDER@50 | 82.46% | 20.4 |
| car | ENDER@500 | 94.79% | 249.0 |
| car | Slipper@10 | 92.59% | 22.9 |
| car | Slipper@100 | 98.49% | 223.3 |
| car | Slipper@25 | 96.30% | 60.7 |
| car | Slipper@5 | 82.58% | 11.5 |
| car | Slipper@50 | 98.32% | 120.3 |
| churn | AdaBoost:PFoil (defaults vote)@1 | 92.36% | 178.2 |
| churn | AdaBoost:PFoil (defaults vote)@10 | 93.04% | 1969.1 |
| churn | AdaBoost:PFoil (defaults vote)@25 | 93.12% | 3909.8 |
| churn | AdaBoost:PFoil (defaults vote)@5 | 92.74% | 1068.5 |
| churn | AdaBoost:PFoil@1 | 92.36% | 178.2 |
| churn | AdaBoost:PFoil@10 | 93.06% | 1969.1 |
| churn | AdaBoost:PFoil@25 | 93.08% | 3909.8 |
| churn | AdaBoost:PFoil@5 | 92.72% | 1068.5 |
| churn | AdaBoost:PFossil (defaults vote)@1 | 90.00% | 9.2 |
| churn | AdaBoost:PFossil (defaults vote)@10 | 90.32% | 93.2 |
| churn | AdaBoost:PFossil (defaults vote)@25 | 90.30% | 232.2 |
| churn | AdaBoost:PFossil (defaults vote)@5 | 90.24% | 49.0 |
| churn | AdaBoost:PFossil@1 | 90.00% | 9.2 |
| churn | AdaBoost:PFossil@10 | 92.32% | 93.2 |
| churn | AdaBoost:PFossil@25 | 92.66% | 232.2 |
| churn | AdaBoost:PFossil@5 | 92.12% | 49.0 |
| churn | AdaBoost:Pypper (defaults vote)@1 | 93.66% | 18.2 |
| churn | AdaBoost:Pypper (defaults vote)@10 | 93.48% | 143.5 |
| churn | AdaBoost:Pypper (defaults vote)@25 | 93.24% | 298.8 |
| churn | AdaBoost:Pypper (defaults vote)@5 | 93.56% | 77.8 |
| churn | AdaBoost:Pypper@1 | 93.66% | 18.2 |
| churn | AdaBoost:Pypper@10 | 91.92% | 143.5 |
| churn | AdaBoost:Pypper@25 | 88.70% | 298.8 |
| churn | AdaBoost:Pypper@5 | 93.32% | 77.8 |
| churn | Boomer@10 | 90.44% | 9.6 |
| churn | Boomer@100 | 94.06% | 77.7 |
| churn | Boomer@25 | 93.04% | 23.0 |
| churn | Boomer@250 | 93.96% | 170.7 |
| churn | Boomer@50 | 93.38% | 42.1 |
| churn | Boomer@500 | 93.88% | 329.6 |
| churn | ENDER@10 | 85.86% | 9.9 |
| churn | ENDER@100 | 90.26% | 95.2 |
| churn | ENDER@25 | 87.42% | 24.9 |
| churn | ENDER@250 | 92.62% | 239.1 |
| churn | ENDER@50 | 88.86% | 49.0 |
| churn | ENDER@500 | 93.04% | 483.8 |
| churn | Slipper@10 | 92.58% | 7.1 |
| churn | Slipper@100 | 93.24% | 63.2 |
| churn | Slipper@25 | 93.46% | 18.9 |
| churn | Slipper@5 | 91.12% | 3.2 |
| churn | Slipper@50 | 93.30% | 35.2 |
| climate-model-simulation-crashes | AdaBoost:PFoil (defaults vote)@1 | 93.33% | 19.2 |
| climate-model-simulation-crashes | AdaBoost:PFoil (defaults vote)@10 | 92.78% | 197.1 |
| climate-model-simulation-crashes | AdaBoost:PFoil (defaults vote)@25 | 93.33% | 492.3 |
| climate-model-simulation-crashes | AdaBoost:PFoil (defaults vote)@5 | 93.33% | 100.5 |
| climate-model-simulation-crashes | AdaBoost:PFoil@1 | 93.33% | 19.2 |
| climate-model-simulation-crashes | AdaBoost:PFoil@10 | 92.59% | 197.1 |
| climate-model-simulation-crashes | AdaBoost:PFoil@25 | 93.33% | 492.3 |
| climate-model-simulation-crashes | AdaBoost:PFoil@5 | 93.33% | 100.5 |
| climate-model-simulation-crashes | AdaBoost:PFossil (defaults vote)@1 | 92.78% | 8.9 |
| climate-model-simulation-crashes | AdaBoost:PFossil (defaults vote)@10 | 92.59% | 175.2 |
| climate-model-simulation-crashes | AdaBoost:PFossil (defaults vote)@25 | 92.22% | 437.4 |
| climate-model-simulation-crashes | AdaBoost:PFossil (defaults vote)@5 | 92.96% | 76.4 |
| climate-model-simulation-crashes | AdaBoost:PFossil@1 | 92.78% | 8.9 |
| climate-model-simulation-crashes | AdaBoost:PFossil@10 | 93.15% | 175.2 |
| climate-model-simulation-crashes | AdaBoost:PFossil@25 | 92.41% | 437.4 |
| climate-model-simulation-crashes | AdaBoost:PFossil@5 | 93.52% | 76.4 |
| climate-model-simulation-crashes | AdaBoost:Pypper (defaults vote)@1 | 95.19% | 6.6 |
| climate-model-simulation-crashes | AdaBoost:Pypper (defaults vote)@10 | 93.70% | 74.8 |
| climate-model-simulation-crashes | AdaBoost:Pypper (defaults vote)@25 | 93.89% | 185.9 |
| climate-model-simulation-crashes | AdaBoost:Pypper (defaults vote)@5 | 94.26% | 37.6 |
| climate-model-simulation-crashes | AdaBoost:Pypper@1 | 95.19% | 6.6 |
| climate-model-simulation-crashes | AdaBoost:Pypper@10 | 92.41% | 74.8 |
| climate-model-simulation-crashes | AdaBoost:Pypper@25 | 93.15% | 185.9 |
| climate-model-simulation-crashes | AdaBoost:Pypper@5 | 94.07% | 37.6 |
| climate-model-simulation-crashes | Boomer@10 | 93.52% | 8.0 |
| climate-model-simulation-crashes | Boomer@100 | 94.07% | 58.7 |
| climate-model-simulation-crashes | Boomer@25 | 93.52% | 20.1 |
| climate-model-simulation-crashes | Boomer@250 | 94.44% | 96.6 |
| climate-model-simulation-crashes | Boomer@50 | 93.33% | 37.0 |
| climate-model-simulation-crashes | Boomer@500 | 93.89% | 121.8 |
| climate-model-simulation-crashes | ENDER@10 | 91.48% | 9.5 |
| climate-model-simulation-crashes | ENDER@100 | 92.41% | 89.9 |
| climate-model-simulation-crashes | ENDER@25 | 91.48% | 23.1 |
| climate-model-simulation-crashes | ENDER@250 | 93.15% | 225.0 |
| climate-model-simulation-crashes | ENDER@50 | 92.41% | 45.6 |
| climate-model-simulation-crashes | ENDER@500 | 92.96% | 448.9 |
| climate-model-simulation-crashes | Slipper@10 | 92.22% | 6.6 |
| climate-model-simulation-crashes | Slipper@100 | 93.33% | 55.2 |
| climate-model-simulation-crashes | Slipper@25 | 93.15% | 16.0 |
| climate-model-simulation-crashes | Slipper@5 | 92.41% | 2.7 |
| climate-model-simulation-crashes | Slipper@50 | 93.33% | 30.4 |
| cmc | AdaBoost:PFoil (defaults vote)@1 | 51.40% | 211.0 |
| cmc | AdaBoost:PFoil (defaults vote)@10 | 49.50% | 1980.0 |
| cmc | AdaBoost:PFoil (defaults vote)@25 | 50.45% | 3840.6 |
| cmc | AdaBoost:PFoil (defaults vote)@5 | 49.91% | 1115.7 |
| cmc | AdaBoost:PFoil@1 | 51.40% | 211.0 |
| cmc | AdaBoost:PFoil@10 | 49.50% | 1980.0 |
| cmc | AdaBoost:PFoil@25 | 50.45% | 3840.6 |
| cmc | AdaBoost:PFoil@5 | 49.91% | 1115.7 |
| cmc | AdaBoost:PFossil (defaults vote)@1 | 52.61% | 2.1 |
| cmc | AdaBoost:PFossil (defaults vote)@10 | 52.21% | 22.6 |
| cmc | AdaBoost:PFossil (defaults vote)@25 | 53.16% | 57.4 |
| cmc | AdaBoost:PFossil (defaults vote)@5 | 52.41% | 12.2 |
| cmc | AdaBoost:PFossil@1 | 52.61% | 2.1 |
| cmc | AdaBoost:PFossil@10 | 51.80% | 22.6 |
| cmc | AdaBoost:PFossil@25 | 52.00% | 57.4 |
| cmc | AdaBoost:PFossil@5 | 52.14% | 12.2 |
| cmc | AdaBoost:Pypper (defaults vote)@1 | 52.21% | 6.5 |
| cmc | AdaBoost:Pypper (defaults vote)@10 | 53.09% | 74.7 |
| cmc | AdaBoost:Pypper (defaults vote)@25 | 51.26% | 196.1 |
| cmc | AdaBoost:Pypper (defaults vote)@5 | 51.60% | 34.9 |
| cmc | AdaBoost:Pypper@1 | 52.21% | 6.5 |
| cmc | AdaBoost:Pypper@10 | 54.59% | 74.7 |
| cmc | AdaBoost:Pypper@25 | 54.38% | 196.1 |
| cmc | AdaBoost:Pypper@5 | 54.31% | 34.9 |
| cmc | Boomer@10 | 51.46% | 9.1 |
| cmc | Boomer@100 | 54.32% | 87.1 |
| cmc | Boomer@25 | 55.74% | 21.9 |
| cmc | Boomer@250 | 53.64% | 209.9 |
| cmc | Boomer@50 | 55.14% | 44.0 |
| cmc | Boomer@500 | 52.29% | 390.5 |
| cmc | ENDER@10 | 42.70% | 9.2 |
| cmc | ENDER@100 | 54.04% | 92.3 |
| cmc | ENDER@25 | 49.83% | 22.9 |
| cmc | ENDER@250 | 55.47% | 235.3 |
| cmc | ENDER@50 | 52.14% | 45.6 |
| cmc | ENDER@500 | 55.40% | 470.9 |
| cmc | Slipper@10 | 55.13% | 18.5 |
| cmc | Slipper@100 | 53.64% | 136.1 |
| cmc | Slipper@25 | 54.72% | 44.8 |
| cmc | Slipper@5 | 53.77% | 8.5 |
| cmc | Slipper@50 | 53.84% | 80.9 |
| colic | AdaBoost:PFoil (defaults vote)@1 | 84.52% | 38.5 |
| colic | AdaBoost:PFoil (defaults vote)@10 | 81.01% | 351.8 |
| colic | AdaBoost:PFoil (defaults vote)@25 | 82.09% | 856.5 |
| colic | AdaBoost:PFoil (defaults vote)@5 | 81.82% | 182.5 |
| colic | AdaBoost:PFoil@1 | 84.52% | 38.5 |
| colic | AdaBoost:PFoil@10 | 80.74% | 351.8 |
| colic | AdaBoost:PFoil@25 | 82.36% | 856.5 |
| colic | AdaBoost:PFoil@5 | 81.55% | 182.5 |
| colic | AdaBoost:PFossil (defaults vote)@1 | 82.89% | 19.8 |
| colic | AdaBoost:PFossil (defaults vote)@10 | 82.09% | 134.9 |
| colic | AdaBoost:PFossil (defaults vote)@25 | 84.53% | 366.9 |
| colic | AdaBoost:PFossil (defaults vote)@5 | 83.17% | 70.7 |
| colic | AdaBoost:PFossil@1 | 82.89% | 19.8 |
| colic | AdaBoost:PFossil@10 | 83.73% | 134.9 |
| colic | AdaBoost:PFossil@25 | 86.44% | 366.9 |
| colic | AdaBoost:PFossil@5 | 83.46% | 70.7 |
| colic | AdaBoost:Pypper (defaults vote)@1 | 85.08% | 5.6 |
| colic | AdaBoost:Pypper (defaults vote)@10 | 83.43% | 67.3 |
| colic | AdaBoost:Pypper (defaults vote)@25 | 83.17% | 171.1 |
| colic | AdaBoost:Pypper (defaults vote)@5 | 83.98% | 33.4 |
| colic | AdaBoost:Pypper@1 | 85.08% | 5.6 |
| colic | AdaBoost:Pypper@10 | 81.01% | 67.3 |
| colic | AdaBoost:Pypper@25 | 81.25% | 171.1 |
| colic | AdaBoost:Pypper@5 | 82.90% | 33.4 |
| colic | Boomer@10 | 85.61% | 7.3 |
| colic | Boomer@100 | 84.53% | 71.9 |
| colic | Boomer@25 | 85.07% | 20.1 |
| colic | Boomer@250 | 84.53% | 147.8 |
| colic | Boomer@50 | 85.08% | 38.6 |
| colic | Boomer@500 | 83.73% | 224.5 |
| colic | ENDER@10 | 81.00% | 7.6 |
| colic | ENDER@100 | 84.79% | 86.8 |
| colic | ENDER@25 | 84.25% | 19.1 |
| colic | ENDER@250 | 84.79% | 224.7 |
| colic | ENDER@50 | 84.52% | 41.5 |
| colic | ENDER@500 | 84.80% | 443.7 |
| colic | Slipper@10 | 83.18% | 6.7 |
| colic | Slipper@100 | 80.17% | 46.2 |
| colic | Slipper@25 | 83.99% | 15.9 |
| colic | Slipper@5 | 83.72% | 3.0 |
| colic | Slipper@50 | 82.08% | 27.4 |
| compas-two-years | AdaBoost:PFoil (defaults vote)@1 | 66.65% | 330.8 |
| compas-two-years | AdaBoost:PFoil (defaults vote)@10 | 65.35% | 2779.9 |
| compas-two-years | AdaBoost:PFoil (defaults vote)@25 | 65.25% | 5508.3 |
| compas-two-years | AdaBoost:PFoil (defaults vote)@5 | 65.50% | 1579.0 |
| compas-two-years | AdaBoost:PFoil@1 | 66.65% | 330.8 |
| compas-two-years | AdaBoost:PFoil@10 | 65.35% | 2779.9 |
| compas-two-years | AdaBoost:PFoil@25 | 65.25% | 5508.3 |
| compas-two-years | AdaBoost:PFoil@5 | 65.50% | 1579.0 |
| compas-two-years | AdaBoost:PFossil (defaults vote)@1 | 52.96% | 1.0 |
| compas-two-years | AdaBoost:PFossil (defaults vote)@10 | 62.47% | 11.8 |
| compas-two-years | AdaBoost:PFossil (defaults vote)@25 | 63.22% | 31.2 |
| compas-two-years | AdaBoost:PFossil (defaults vote)@5 | 61.39% | 5.8 |
| compas-two-years | AdaBoost:PFossil@1 | 52.96% | 1.0 |
| compas-two-years | AdaBoost:PFossil@10 | 64.95% | 11.8 |
| compas-two-years | AdaBoost:PFossil@25 | 64.68% | 31.2 |
| compas-two-years | AdaBoost:PFossil@5 | 62.14% | 5.8 |
| compas-two-years | AdaBoost:Pypper (defaults vote)@1 | 67.03% | 8.3 |
| compas-two-years | AdaBoost:Pypper (defaults vote)@10 | 67.58% | 53.6 |
| compas-two-years | AdaBoost:Pypper (defaults vote)@25 | 67.85% | 133.9 |
| compas-two-years | AdaBoost:Pypper (defaults vote)@5 | 67.13% | 27.7 |
| compas-two-years | AdaBoost:Pypper@1 | 67.03% | 8.3 |
| compas-two-years | AdaBoost:Pypper@10 | 67.72% | 53.6 |
| compas-two-years | AdaBoost:Pypper@25 | 67.94% | 133.9 |
| compas-two-years | AdaBoost:Pypper@5 | 67.45% | 27.7 |
| compas-two-years | Boomer@10 | 66.81% | 10.0 |
| compas-two-years | Boomer@100 | 68.25% | 71.3 |
| compas-two-years | Boomer@25 | 67.98% | 24.0 |
| compas-two-years | Boomer@250 | 67.96% | 131.1 |
| compas-two-years | Boomer@50 | 68.11% | 41.9 |
| compas-two-years | Boomer@500 | 67.70% | 227.4 |
| compas-two-years | ENDER@10 | 64.97% | 9.9 |
| compas-two-years | ENDER@100 | 68.09% | 96.5 |
| compas-two-years | ENDER@25 | 66.05% | 24.5 |
| compas-two-years | ENDER@250 | 68.09% | 231.0 |
| compas-two-years | ENDER@50 | 67.45% | 48.7 |
| compas-two-years | ENDER@500 | 67.96% | 444.4 |
| compas-two-years | Slipper@10 | 67.28% | 7.2 |
| compas-two-years | Slipper@100 | 67.75% | 39.8 |
| compas-two-years | Slipper@25 | 67.89% | 16.1 |
| compas-two-years | Slipper@5 | 65.40% | 3.4 |
| compas-two-years | Slipper@50 | 67.64% | 28.0 |
| credit-approval | AdaBoost:PFoil (defaults vote)@1 | 84.49% | 57.5 |
| credit-approval | AdaBoost:PFoil (defaults vote)@10 | 84.06% | 454.3 |
| credit-approval | AdaBoost:PFoil (defaults vote)@25 | 84.49% | 709.6 |
| credit-approval | AdaBoost:PFoil (defaults vote)@5 | 84.78% | 284.8 |
| credit-approval | AdaBoost:PFoil@1 | 84.49% | 57.5 |
| credit-approval | AdaBoost:PFoil@10 | 83.91% | 454.3 |
| credit-approval | AdaBoost:PFoil@25 | 83.91% | 709.6 |
| credit-approval | AdaBoost:PFoil@5 | 84.35% | 284.8 |
| credit-approval | AdaBoost:PFossil (defaults vote)@1 | 82.17% | 8.8 |
| credit-approval | AdaBoost:PFossil (defaults vote)@10 | 85.22% | 113.6 |
| credit-approval | AdaBoost:PFossil (defaults vote)@25 | 86.23% | 296.8 |
| credit-approval | AdaBoost:PFossil (defaults vote)@5 | 84.35% | 54.2 |
| credit-approval | AdaBoost:PFossil@1 | 82.17% | 8.8 |
| credit-approval | AdaBoost:PFossil@10 | 85.22% | 113.6 |
| credit-approval | AdaBoost:PFossil@25 | 85.94% | 296.8 |
| credit-approval | AdaBoost:PFossil@5 | 84.93% | 54.2 |
| credit-approval | AdaBoost:Pypper (defaults vote)@1 | 86.09% | 4.8 |
| credit-approval | AdaBoost:Pypper (defaults vote)@10 | 84.93% | 78.3 |
| credit-approval | AdaBoost:Pypper (defaults vote)@25 | 86.67% | 190.4 |
| credit-approval | AdaBoost:Pypper (defaults vote)@5 | 83.77% | 43.3 |
| credit-approval | AdaBoost:Pypper@1 | 86.09% | 4.8 |
| credit-approval | AdaBoost:Pypper@10 | 81.88% | 78.3 |
| credit-approval | AdaBoost:Pypper@25 | 84.06% | 190.4 |
| credit-approval | AdaBoost:Pypper@5 | 85.36% | 43.3 |
| credit-approval | Boomer@10 | 86.09% | 8.9 |
| credit-approval | Boomer@100 | 86.38% | 74.6 |
| credit-approval | Boomer@25 | 86.23% | 21.5 |
| credit-approval | Boomer@250 | 85.36% | 146.2 |
| credit-approval | Boomer@50 | 86.67% | 42.3 |
| credit-approval | Boomer@500 | 85.94% | 251.4 |
| credit-approval | ENDER@10 | 84.49% | 9.4 |
| credit-approval | ENDER@100 | 86.38% | 94.1 |
| credit-approval | ENDER@25 | 85.94% | 23.6 |
| credit-approval | ENDER@250 | 86.38% | 239.2 |
| credit-approval | ENDER@50 | 86.52% | 46.1 |
| credit-approval | ENDER@500 | 86.81% | 473.3 |
| credit-approval | Slipper@10 | 84.64% | 6.4 |
| credit-approval | Slipper@100 | 86.09% | 47.1 |
| credit-approval | Slipper@25 | 85.65% | 16.0 |
| credit-approval | Slipper@5 | 83.19% | 3.0 |
| credit-approval | Slipper@50 | 86.09% | 28.7 |
| credit-g | AdaBoost:PFoil (defaults vote)@1 | 73.10% | 94.4 |
| credit-g | AdaBoost:PFoil (defaults vote)@10 | 74.50% | 904.3 |
| credit-g | AdaBoost:PFoil (defaults vote)@25 | 75.20% | 2209.5 |
| credit-g | AdaBoost:PFoil (defaults vote)@5 | 74.40% | 458.7 |
| credit-g | AdaBoost:PFoil@1 | 73.10% | 94.4 |
| credit-g | AdaBoost:PFoil@10 | 74.30% | 904.3 |
| credit-g | AdaBoost:PFoil@25 | 75.00% | 2209.5 |
| credit-g | AdaBoost:PFoil@5 | 73.80% | 458.7 |
| credit-g | AdaBoost:PFossil (defaults vote)@1 | 73.20% | 3.4 |
| credit-g | AdaBoost:PFossil (defaults vote)@10 | 75.30% | 60.9 |
| credit-g | AdaBoost:PFossil (defaults vote)@25 | 76.00% | 166.6 |
| credit-g | AdaBoost:PFossil (defaults vote)@5 | 74.20% | 28.5 |
| credit-g | AdaBoost:PFossil@1 | 73.20% | 3.4 |
| credit-g | AdaBoost:PFossil@10 | 70.80% | 60.9 |
| credit-g | AdaBoost:PFossil@25 | 73.50% | 166.6 |
| credit-g | AdaBoost:PFossil@5 | 69.90% | 28.5 |
| credit-g | AdaBoost:Pypper (defaults vote)@1 | 71.50% | 6.9 |
| credit-g | AdaBoost:Pypper (defaults vote)@10 | 71.60% | 74.1 |
| credit-g | AdaBoost:Pypper (defaults vote)@25 | 73.40% | 196.9 |
| credit-g | AdaBoost:Pypper (defaults vote)@5 | 73.50% | 36.2 |
| credit-g | AdaBoost:Pypper@1 | 71.50% | 6.9 |
| credit-g | AdaBoost:Pypper@10 | 67.90% | 74.1 |
| credit-g | AdaBoost:Pypper@25 | 66.80% | 196.9 |
| credit-g | AdaBoost:Pypper@5 | 68.30% | 36.2 |
| credit-g | Boomer@10 | 73.20% | 10.0 |
| credit-g | Boomer@100 | 75.20% | 90.2 |
| credit-g | Boomer@25 | 73.70% | 24.8 |
| credit-g | Boomer@250 | 76.00% | 200.2 |
| credit-g | Boomer@50 | 74.60% | 48.4 |
| credit-g | Boomer@500 | 75.70% | 358.5 |
| credit-g | ENDER@10 | 70.00% | 10.0 |
| credit-g | ENDER@100 | 74.50% | 99.8 |
| credit-g | ENDER@25 | 70.60% | 25.0 |
| credit-g | ENDER@250 | 75.40% | 249.0 |
| credit-g | ENDER@50 | 73.30% | 50.0 |
| credit-g | ENDER@500 | 76.00% | 495.2 |
| credit-g | Slipper@10 | 73.00% | 6.6 |
| credit-g | Slipper@100 | 73.50% | 58.1 |
| credit-g | Slipper@25 | 74.90% | 17.5 |
| credit-g | Slipper@5 | 71.60% | 3.0 |
| credit-g | Slipper@50 | 74.70% | 33.2 |
| cylinder-bands | AdaBoost:PFoil (defaults vote)@1 | 75.00% | 48.8 |
| cylinder-bands | AdaBoost:PFoil (defaults vote)@10 | 75.93% | 432.2 |
| cylinder-bands | AdaBoost:PFoil (defaults vote)@25 | 82.22% | 1052.9 |
| cylinder-bands | AdaBoost:PFoil (defaults vote)@5 | 76.30% | 217.8 |
| cylinder-bands | AdaBoost:PFoil@1 | 75.00% | 48.8 |
| cylinder-bands | AdaBoost:PFoil@10 | 77.96% | 432.2 |
| cylinder-bands | AdaBoost:PFoil@25 | 82.41% | 1052.9 |
| cylinder-bands | AdaBoost:PFoil@5 | 77.41% | 217.8 |
| cylinder-bands | AdaBoost:PFossil (defaults vote)@1 | 70.19% | 9.4 |
| cylinder-bands | AdaBoost:PFossil (defaults vote)@10 | 78.89% | 125.5 |
| cylinder-bands | AdaBoost:PFossil (defaults vote)@25 | 76.67% | 406.5 |
| cylinder-bands | AdaBoost:PFossil (defaults vote)@5 | 75.37% | 51.8 |
| cylinder-bands | AdaBoost:PFossil@1 | 70.19% | 9.4 |
| cylinder-bands | AdaBoost:PFossil@10 | 78.70% | 125.5 |
| cylinder-bands | AdaBoost:PFossil@25 | 77.41% | 406.5 |
| cylinder-bands | AdaBoost:PFossil@5 | 78.33% | 51.8 |
| cylinder-bands | AdaBoost:Pypper (defaults vote)@1 | 67.59% | 8.0 |
| cylinder-bands | AdaBoost:Pypper (defaults vote)@10 | 78.52% | 82.6 |
| cylinder-bands | AdaBoost:Pypper (defaults vote)@25 | 79.07% | 205.8 |
| cylinder-bands | AdaBoost:Pypper (defaults vote)@5 | 76.30% | 41.4 |
| cylinder-bands | AdaBoost:Pypper@1 | 67.59% | 8.0 |
| cylinder-bands | AdaBoost:Pypper@10 | 78.33% | 82.6 |
| cylinder-bands | AdaBoost:Pypper@25 | 76.85% | 205.8 |
| cylinder-bands | AdaBoost:Pypper@5 | 78.15% | 41.4 |
| cylinder-bands | Boomer@10 | 69.44% | 9.2 |
| cylinder-bands | Boomer@100 | 81.67% | 80.7 |
| cylinder-bands | Boomer@25 | 77.22% | 22.6 |
| cylinder-bands | Boomer@250 | 84.44% | 201.7 |
| cylinder-bands | Boomer@50 | 80.19% | 42.2 |
| cylinder-bands | Boomer@500 | 86.11% | 395.3 |
| cylinder-bands | ENDER@10 | 58.89% | 10.0 |
| cylinder-bands | ENDER@100 | 76.48% | 100.0 |
| cylinder-bands | ENDER@25 | 70.19% | 25.0 |
| cylinder-bands | ENDER@250 | 78.70% | 249.9 |
| cylinder-bands | ENDER@50 | 74.81% | 50.0 |
| cylinder-bands | ENDER@500 | 80.19% | 498.3 |
| cylinder-bands | Slipper@10 | 69.44% | 8.5 |
| cylinder-bands | Slipper@100 | 75.74% | 59.5 |
| cylinder-bands | Slipper@25 | 72.04% | 20.2 |
| cylinder-bands | Slipper@5 | 65.19% | 4.0 |
| cylinder-bands | Slipper@50 | 74.07% | 36.8 |
| diabetes | AdaBoost:PFoil (defaults vote)@1 | 75.77% | 81.1 |
| diabetes | AdaBoost:PFoil (defaults vote)@10 | 74.34% | 799.1 |
| diabetes | AdaBoost:PFoil (defaults vote)@25 | 74.99% | 1323.8 |
| diabetes | AdaBoost:PFoil (defaults vote)@5 | 76.42% | 454.8 |
| diabetes | AdaBoost:PFoil@1 | 75.77% | 81.1 |
| diabetes | AdaBoost:PFoil@10 | 74.21% | 799.1 |
| diabetes | AdaBoost:PFoil@25 | 75.00% | 1323.8 |
| diabetes | AdaBoost:PFoil@5 | 76.42% | 454.8 |
| diabetes | AdaBoost:PFossil (defaults vote)@1 | 74.61% | 9.1 |
| diabetes | AdaBoost:PFossil (defaults vote)@10 | 74.87% | 75.9 |
| diabetes | AdaBoost:PFossil (defaults vote)@25 | 75.52% | 189.1 |
| diabetes | AdaBoost:PFossil (defaults vote)@5 | 74.61% | 39.4 |
| diabetes | AdaBoost:PFossil@1 | 74.61% | 9.1 |
| diabetes | AdaBoost:PFossil@10 | 75.26% | 75.9 |
| diabetes | AdaBoost:PFossil@25 | 75.92% | 189.1 |
| diabetes | AdaBoost:PFossil@5 | 74.49% | 39.4 |
| diabetes | AdaBoost:Pypper (defaults vote)@1 | 74.61% | 7.7 |
| diabetes | AdaBoost:Pypper (defaults vote)@10 | 75.13% | 66.5 |
| diabetes | AdaBoost:Pypper (defaults vote)@25 | 76.44% | 171.2 |
| diabetes | AdaBoost:Pypper (defaults vote)@5 | 74.09% | 31.6 |
| diabetes | AdaBoost:Pypper@1 | 74.61% | 7.7 |
| diabetes | AdaBoost:Pypper@10 | 73.83% | 66.5 |
| diabetes | AdaBoost:Pypper@25 | 73.70% | 171.2 |
| diabetes | AdaBoost:Pypper@5 | 72.65% | 31.6 |
| diabetes | Boomer@10 | 73.44% | 9.3 |
| diabetes | Boomer@100 | 75.38% | 77.0 |
| diabetes | Boomer@25 | 74.74% | 22.0 |
| diabetes | Boomer@250 | 74.48% | 169.2 |
| diabetes | Boomer@50 | 74.74% | 42.9 |
| diabetes | Boomer@500 | 74.22% | 295.5 |
| diabetes | ENDER@10 | 67.83% | 9.6 |
| diabetes | ENDER@100 | 74.99% | 96.8 |
| diabetes | ENDER@25 | 74.61% | 24.3 |
| diabetes | ENDER@250 | 74.99% | 236.8 |
| diabetes | ENDER@50 | 76.17% | 48.5 |
| diabetes | ENDER@500 | 74.74% | 462.8 |
| diabetes | Slipper@10 | 77.74% | 5.8 |
| diabetes | Slipper@100 | 76.44% | 40.7 |
| diabetes | Slipper@25 | 77.48% | 15.4 |
| diabetes | Slipper@5 | 74.35% | 2.4 |
| diabetes | Slipper@50 | 77.09% | 26.9 |
| dna | AdaBoost:PFoil (defaults vote)@1 | 92.50% | 89.0 |
| dna | AdaBoost:PFoil (defaults vote)@10 | 94.76% | 676.5 |
| dna | AdaBoost:PFoil (defaults vote)@25 | 95.29% | 1191.8 |
| dna | AdaBoost:PFoil (defaults vote)@5 | 94.38% | 412.8 |
| dna | AdaBoost:PFoil@1 | 92.50% | 89.0 |
| dna | AdaBoost:PFoil@10 | 94.73% | 676.5 |
| dna | AdaBoost:PFoil@25 | 95.17% | 1191.8 |
| dna | AdaBoost:PFoil@5 | 94.51% | 412.8 |
| dna | AdaBoost:PFossil (defaults vote)@1 | 93.69% | 27.8 |
| dna | AdaBoost:PFossil (defaults vote)@10 | 95.35% | 410.4 |
| dna | AdaBoost:PFossil (defaults vote)@25 | 95.42% | 1142.1 |
| dna | AdaBoost:PFossil (defaults vote)@5 | 94.13% | 227.3 |
| dna | AdaBoost:PFossil@1 | 93.69% | 27.8 |
| dna | AdaBoost:PFossil@10 | 95.26% | 410.4 |
| dna | AdaBoost:PFossil@25 | 94.85% | 1142.1 |
| dna | AdaBoost:PFossil@5 | 94.35% | 227.3 |
| dna | AdaBoost:Pypper (defaults vote)@1 | 93.13% | 29.0 |
| dna | AdaBoost:Pypper (defaults vote)@10 | 92.75% | 240.6 |
| dna | AdaBoost:Pypper (defaults vote)@25 | 94.19% | 523.2 |
| dna | AdaBoost:Pypper (defaults vote)@5 | 91.93% | 125.1 |
| dna | AdaBoost:Pypper@1 | 93.13% | 29.0 |
| dna | AdaBoost:Pypper@10 | 93.31% | 240.6 |
| dna | AdaBoost:Pypper@25 | 91.56% | 523.2 |
| dna | AdaBoost:Pypper@5 | 93.19% | 125.1 |
| dna | Boomer@10 | 90.99% | 8.6 |
| dna | Boomer@100 | 96.20% | 89.8 |
| dna | Boomer@25 | 94.51% | 18.3 |
| dna | Boomer@250 | 96.33% | 236.4 |
| dna | Boomer@50 | 96.04% | 40.2 |
| dna | Boomer@500 | 96.33% | 467.7 |
| dna | ENDER@10 | 62.65% | 4.4 |
| dna | ENDER@100 | 95.13% | 49.6 |
| dna | ENDER@25 | 92.37% | 11.5 |
| dna | ENDER@250 | 95.92% | 184.5 |
| dna | ENDER@50 | 94.22% | 22.9 |
| dna | ENDER@500 | 96.30% | 430.1 |
| dna | Slipper@10 | 94.04% | 17.7 |
| dna | Slipper@100 | 95.26% | 185.4 |
| dna | Slipper@25 | 94.29% | 47.3 |
| dna | Slipper@5 | 93.13% | 8.6 |
| dna | Slipper@50 | 94.76% | 96.5 |
| dresses-sales | AdaBoost:PFoil (defaults vote)@1 | 58.20% | 67.1 |
| dresses-sales | AdaBoost:PFoil (defaults vote)@10 | 56.20% | 617.9 |
| dresses-sales | AdaBoost:PFoil (defaults vote)@25 | 57.60% | 1110.6 |
| dresses-sales | AdaBoost:PFoil (defaults vote)@5 | 56.60% | 334.7 |
| dresses-sales | AdaBoost:PFoil@1 | 58.20% | 67.1 |
| dresses-sales | AdaBoost:PFoil@10 | 55.20% | 617.9 |
| dresses-sales | AdaBoost:PFoil@25 | 57.20% | 1110.6 |
| dresses-sales | AdaBoost:PFoil@5 | 55.60% | 334.7 |
| dresses-sales | AdaBoost:PFossil (defaults vote)@1 | 59.40% | 2.2 |
| dresses-sales | AdaBoost:PFossil (defaults vote)@10 | 60.80% | 41.4 |
| dresses-sales | AdaBoost:PFossil (defaults vote)@25 | 61.00% | 120.0 |
| dresses-sales | AdaBoost:PFossil (defaults vote)@5 | 59.20% | 19.9 |
| dresses-sales | AdaBoost:PFossil@1 | 59.40% | 2.2 |
| dresses-sales | AdaBoost:PFossil@10 | 62.80% | 41.4 |
| dresses-sales | AdaBoost:PFossil@25 | 63.40% | 120.0 |
| dresses-sales | AdaBoost:PFossil@5 | 61.40% | 19.9 |
| dresses-sales | AdaBoost:Pypper (defaults vote)@1 | 61.00% | 1.8 |
| dresses-sales | AdaBoost:Pypper (defaults vote)@10 | 60.40% | 44.3 |
| dresses-sales | AdaBoost:Pypper (defaults vote)@25 | 61.80% | 106.5 |
| dresses-sales | AdaBoost:Pypper (defaults vote)@5 | 63.20% | 17.7 |
| dresses-sales | AdaBoost:Pypper@1 | 61.00% | 1.8 |
| dresses-sales | AdaBoost:Pypper@10 | 55.60% | 44.3 |
| dresses-sales | AdaBoost:Pypper@25 | 59.60% | 106.5 |
| dresses-sales | AdaBoost:Pypper@5 | 57.60% | 17.7 |
| dresses-sales | Boomer@10 | 62.00% | 9.6 |
| dresses-sales | Boomer@100 | 59.40% | 68.4 |
| dresses-sales | Boomer@25 | 62.80% | 22.7 |
| dresses-sales | Boomer@250 | 58.20% | 133.6 |
| dresses-sales | Boomer@50 | 60.80% | 40.8 |
| dresses-sales | Boomer@500 | 56.80% | 211.8 |
| dresses-sales | ENDER@10 | 58.00% | 9.9 |
| dresses-sales | ENDER@100 | 62.40% | 99.0 |
| dresses-sales | ENDER@25 | 60.40% | 24.8 |
| dresses-sales | ENDER@250 | 62.40% | 246.6 |
| dresses-sales | ENDER@50 | 61.20% | 49.5 |
| dresses-sales | ENDER@500 | 62.20% | 490.0 |
| dresses-sales | Slipper@10 | 59.20% | 7.6 |
| dresses-sales | Slipper@100 | 58.40% | 51.8 |
| dresses-sales | Slipper@25 | 57.60% | 18.8 |
| dresses-sales | Slipper@5 | 59.80% | 3.3 |
| dresses-sales | Slipper@50 | 59.40% | 34.0 |
| ecoli | AdaBoost:PFoil (defaults vote)@1 | 82.51% | 42.6 |
| ecoli | AdaBoost:PFoil (defaults vote)@10 | 78.61% | 369.2 |
| ecoli | AdaBoost:PFoil (defaults vote)@25 | 80.41% | 856.4 |
| ecoli | AdaBoost:PFoil (defaults vote)@5 | 82.79% | 201.5 |
| ecoli | AdaBoost:PFoil@1 | 82.51% | 42.6 |
| ecoli | AdaBoost:PFoil@10 | 78.61% | 369.2 |
| ecoli | AdaBoost:PFoil@25 | 80.12% | 856.4 |
| ecoli | AdaBoost:PFoil@5 | 82.79% | 201.5 |
| ecoli | AdaBoost:PFossil (defaults vote)@1 | 81.92% | 30.0 |
| ecoli | AdaBoost:PFossil (defaults vote)@10 | 76.21% | 260.1 |
| ecoli | AdaBoost:PFossil (defaults vote)@25 | 79.50% | 564.6 |
| ecoli | AdaBoost:PFossil (defaults vote)@5 | 80.41% | 144.9 |
| ecoli | AdaBoost:PFossil@1 | 81.92% | 30.0 |
| ecoli | AdaBoost:PFossil@10 | 78.61% | 260.1 |
| ecoli | AdaBoost:PFossil@25 | 81.61% | 564.6 |
| ecoli | AdaBoost:PFossil@5 | 83.10% | 144.9 |
| ecoli | AdaBoost:Pypper (defaults vote)@1 | 82.22% | 10.7 |
| ecoli | AdaBoost:Pypper (defaults vote)@10 | 78.31% | 90.0 |
| ecoli | AdaBoost:Pypper (defaults vote)@25 | 81.58% | 200.3 |
| ecoli | AdaBoost:Pypper (defaults vote)@5 | 80.41% | 51.0 |
| ecoli | AdaBoost:Pypper@1 | 82.22% | 10.7 |
| ecoli | AdaBoost:Pypper@10 | 74.45% | 90.0 |
| ecoli | AdaBoost:Pypper@25 | 69.60% | 200.3 |
| ecoli | AdaBoost:Pypper@5 | 82.50% | 51.0 |
| ecoli | Boomer@10 | 81.92% | 9.5 |
| ecoli | Boomer@100 | 84.30% | 63.8 |
| ecoli | Boomer@25 | 81.64% | 20.8 |
| ecoli | Boomer@250 | 83.41% | 126.2 |
| ecoli | Boomer@50 | 83.73% | 36.7 |
| ecoli | Boomer@500 | 84.30% | 184.0 |
| ecoli | ENDER@10 | 59.53% | 8.9 |
| ecoli | ENDER@100 | 81.30% | 84.8 |
| ecoli | ENDER@25 | 72.95% | 21.5 |
| ecoli | ENDER@250 | 83.98% | 207.1 |
| ecoli | ENDER@50 | 78.61% | 42.5 |
| ecoli | ENDER@500 | 85.76% | 393.2 |
| ecoli | Slipper@10 | 84.87% | 40.5 |
| ecoli | Slipper@100 | 82.19% | 242.5 |
| ecoli | Slipper@25 | 83.98% | 89.7 |
| ecoli | Slipper@5 | 82.53% | 19.6 |
| ecoli | Slipper@50 | 82.80% | 149.2 |
| glass | AdaBoost:PFoil (defaults vote)@1 | 72.94% | 34.6 |
| glass | AdaBoost:PFoil (defaults vote)@10 | 71.95% | 269.8 |
| glass | AdaBoost:PFoil (defaults vote)@25 | 73.40% | 568.8 |
| glass | AdaBoost:PFoil (defaults vote)@5 | 71.52% | 151.8 |
| glass | AdaBoost:PFoil@1 | 72.94% | 34.6 |
| glass | AdaBoost:PFoil@10 | 71.95% | 269.8 |
| glass | AdaBoost:PFoil@25 | 73.85% | 568.8 |
| glass | AdaBoost:PFoil@5 | 71.06% | 151.8 |
| glass | AdaBoost:PFossil (defaults vote)@1 | 71.97% | 31.2 |
| glass | AdaBoost:PFossil (defaults vote)@10 | 68.25% | 271.8 |
| glass | AdaBoost:PFossil (defaults vote)@25 | 67.32% | 633.4 |
| glass | AdaBoost:PFossil (defaults vote)@5 | 72.45% | 151.2 |
| glass | AdaBoost:PFossil@1 | 71.97% | 31.2 |
| glass | AdaBoost:PFossil@10 | 69.68% | 271.8 |
| glass | AdaBoost:PFossil@25 | 70.58% | 633.4 |
| glass | AdaBoost:PFossil@5 | 72.92% | 151.2 |
| glass | AdaBoost:Pypper (defaults vote)@1 | 67.77% | 9.6 |
| glass | AdaBoost:Pypper (defaults vote)@10 | 67.25% | 82.2 |
| glass | AdaBoost:Pypper (defaults vote)@25 | 71.41% | 189.1 |
| glass | AdaBoost:Pypper (defaults vote)@5 | 68.59% | 44.2 |
| glass | AdaBoost:Pypper@1 | 67.77% | 9.6 |
| glass | AdaBoost:Pypper@10 | 61.15% | 82.2 |
| glass | AdaBoost:Pypper@25 | 62.12% | 189.1 |
| glass | AdaBoost:Pypper@5 | 65.32% | 44.2 |
| glass | Boomer@10 | 63.14% | 8.1 |
| glass | Boomer@100 | 73.44% | 69.9 |
| glass | Boomer@25 | 68.27% | 20.1 |
| glass | Boomer@250 | 75.30% | 136.9 |
| glass | Boomer@50 | 71.08% | 37.7 |
| glass | Boomer@500 | 75.76% | 205.6 |
| glass | ENDER@10 | 52.81% | 9.8 |
| glass | ENDER@100 | 65.89% | 95.3 |
| glass | ENDER@25 | 61.23% | 24.4 |
| glass | ENDER@250 | 72.45% | 230.9 |
| glass | ENDER@50 | 62.68% | 48.5 |
| glass | ENDER@500 | 72.90% | 448.1 |
| glass | Slipper@10 | 72.38% | 33.1 |
| glass | Slipper@100 | 70.58% | 235.4 |
| glass | Slipper@25 | 70.09% | 77.7 |
| glass | Slipper@5 | 69.20% | 16.1 |
| glass | Slipper@50 | 72.92% | 139.0 |
| hayes-roth | AdaBoost:PFoil (defaults vote)@1 | 77.50% | 25.8 |
| hayes-roth | AdaBoost:PFoil (defaults vote)@10 | 82.50% | 187.2 |
| hayes-roth | AdaBoost:PFoil (defaults vote)@25 | 80.62% | 431.9 |
| hayes-roth | AdaBoost:PFoil (defaults vote)@5 | 78.75% | 105.4 |
| hayes-roth | AdaBoost:PFoil@1 | 77.50% | 25.8 |
| hayes-roth | AdaBoost:PFoil@10 | 83.12% | 187.2 |
| hayes-roth | AdaBoost:PFoil@25 | 80.00% | 431.9 |
| hayes-roth | AdaBoost:PFoil@5 | 78.75% | 105.4 |
| hayes-roth | AdaBoost:PFossil (defaults vote)@1 | 82.50% | 13.5 |
| hayes-roth | AdaBoost:PFossil (defaults vote)@10 | 86.25% | 91.7 |
| hayes-roth | AdaBoost:PFossil (defaults vote)@25 | 84.38% | 198.1 |
| hayes-roth | AdaBoost:PFossil (defaults vote)@5 | 83.75% | 50.7 |
| hayes-roth | AdaBoost:PFossil@1 | 82.50% | 13.5 |
| hayes-roth | AdaBoost:PFossil@10 | 83.75% | 91.7 |
| hayes-roth | AdaBoost:PFossil@25 | 84.38% | 198.1 |
| hayes-roth | AdaBoost:PFossil@5 | 85.62% | 50.7 |
| hayes-roth | AdaBoost:Pypper (defaults vote)@1 | 80.62% | 10.3 |
| hayes-roth | AdaBoost:Pypper (defaults vote)@10 | 83.12% | 60.0 |
| hayes-roth | AdaBoost:Pypper (defaults vote)@25 | 83.75% | 131.3 |
| hayes-roth | AdaBoost:Pypper (defaults vote)@5 | 80.62% | 33.3 |
| hayes-roth | AdaBoost:Pypper@1 | 80.62% | 10.3 |
| hayes-roth | AdaBoost:Pypper@10 | 85.00% | 60.0 |
| hayes-roth | AdaBoost:Pypper@25 | 85.62% | 131.3 |
| hayes-roth | AdaBoost:Pypper@5 | 82.50% | 33.3 |
| hayes-roth | Boomer@10 | 83.12% | 9.7 |
| hayes-roth | Boomer@100 | 83.75% | 27.8 |
| hayes-roth | Boomer@25 | 86.25% | 17.3 |
| hayes-roth | Boomer@250 | 83.75% | 41.0 |
| hayes-roth | Boomer@50 | 85.00% | 21.8 |
| hayes-roth | Boomer@500 | 83.75% | 46.6 |
| hayes-roth | ENDER@10 | 61.88% | 9.4 |
| hayes-roth | ENDER@100 | 79.38% | 64.4 |
| hayes-roth | ENDER@25 | 70.00% | 22.0 |
| hayes-roth | ENDER@250 | 81.25% | 138.9 |
| hayes-roth | ENDER@50 | 75.00% | 37.7 |
| hayes-roth | ENDER@500 | 81.25% | 253.2 |
| hayes-roth | Slipper@10 | 81.25% | 16.7 |
| hayes-roth | Slipper@100 | 85.00% | 62.3 |
| hayes-roth | Slipper@25 | 86.25% | 31.4 |
| hayes-roth | Slipper@5 | 77.50% | 9.6 |
| hayes-roth | Slipper@50 | 83.75% | 44.0 |
| heart-c | AdaBoost:PFoil (defaults vote)@1 | 78.92% | 29.6 |
| heart-c | AdaBoost:PFoil (defaults vote)@10 | 78.60% | 296.4 |
| heart-c | AdaBoost:PFoil (defaults vote)@25 | 78.61% | 733.5 |
| heart-c | AdaBoost:PFoil (defaults vote)@5 | 76.62% | 150.0 |
| heart-c | AdaBoost:PFoil@1 | 78.92% | 29.6 |
| heart-c | AdaBoost:PFoil@10 | 77.60% | 296.4 |
| heart-c | AdaBoost:PFoil@25 | 77.97% | 733.5 |
| heart-c | AdaBoost:PFoil@5 | 75.63% | 150.0 |
| heart-c | AdaBoost:PFossil (defaults vote)@1 | 79.54% | 18.2 |
| heart-c | AdaBoost:PFossil (defaults vote)@10 | 78.60% | 198.1 |
| heart-c | AdaBoost:PFossil (defaults vote)@25 | 79.92% | 503.6 |
| heart-c | AdaBoost:PFossil (defaults vote)@5 | 79.86% | 97.3 |
| heart-c | AdaBoost:PFossil@1 | 79.54% | 18.2 |
| heart-c | AdaBoost:PFossil@10 | 78.94% | 198.1 |
| heart-c | AdaBoost:PFossil@25 | 77.95% | 503.6 |
| heart-c | AdaBoost:PFossil@5 | 78.24% | 97.3 |
| heart-c | AdaBoost:Pypper (defaults vote)@1 | 80.22% | 6.1 |
| heart-c | AdaBoost:Pypper (defaults vote)@10 | 82.51% | 59.9 |
| heart-c | AdaBoost:Pypper (defaults vote)@25 | 81.84% | 145.7 |
| heart-c | AdaBoost:Pypper (defaults vote)@5 | 82.51% | 32.3 |
| heart-c | AdaBoost:Pypper@1 | 80.22% | 6.1 |
| heart-c | AdaBoost:Pypper@10 | 78.24% | 59.9 |
| heart-c | AdaBoost:Pypper@25 | 77.28% | 145.7 |
| heart-c | AdaBoost:Pypper@5 | 78.25% | 32.3 |
| heart-c | Boomer@10 | 81.87% | 9.9 |
| heart-c | Boomer@100 | 80.60% | 70.9 |
| heart-c | Boomer@25 | 80.27% | 23.5 |
| heart-c | Boomer@250 | 80.27% | 130.0 |
| heart-c | Boomer@50 | 81.59% | 42.0 |
| heart-c | Boomer@500 | 78.62% | 193.0 |
| heart-c | ENDER@10 | 78.24% | 9.9 |
| heart-c | ENDER@100 | 82.55% | 97.6 |
| heart-c | ENDER@25 | 79.90% | 24.3 |
| heart-c | ENDER@250 | 83.86% | 239.2 |
| heart-c | ENDER@50 | 81.23% | 48.6 |
| heart-c | ENDER@500 | 82.87% | 467.8 |
| heart-c | Slipper@10 | 78.94% | 6.7 |
| heart-c | Slipper@100 | 77.27% | 44.5 |
| heart-c | Slipper@25 | 77.58% | 15.7 |
| heart-c | Slipper@5 | 79.59% | 3.4 |
| heart-c | Slipper@50 | 78.56% | 27.2 |
| heart-h | AdaBoost:PFoil (defaults vote)@1 | 78.93% | 30.4 |
| heart-h | AdaBoost:PFoil (defaults vote)@10 | 79.61% | 284.4 |
| heart-h | AdaBoost:PFoil (defaults vote)@25 | 79.26% | 580.7 |
| heart-h | AdaBoost:PFoil (defaults vote)@5 | 79.60% | 163.7 |
| heart-h | AdaBoost:PFoil@1 | 78.93% | 30.4 |
| heart-h | AdaBoost:PFoil@10 | 79.61% | 284.4 |
| heart-h | AdaBoost:PFoil@25 | 79.94% | 580.7 |
| heart-h | AdaBoost:PFoil@5 | 79.60% | 163.7 |
| heart-h | AdaBoost:PFossil (defaults vote)@1 | 81.28% | 17.2 |
| heart-h | AdaBoost:PFossil (defaults vote)@10 | 79.25% | 118.6 |
| heart-h | AdaBoost:PFossil (defaults vote)@25 | 80.62% | 337.1 |
| heart-h | AdaBoost:PFossil (defaults vote)@5 | 80.26% | 53.4 |
| heart-h | AdaBoost:PFossil@1 | 81.28% | 17.2 |
| heart-h | AdaBoost:PFossil@10 | 77.53% | 118.6 |
| heart-h | AdaBoost:PFossil@25 | 80.25% | 337.1 |
| heart-h | AdaBoost:PFossil@5 | 80.57% | 53.4 |
| heart-h | AdaBoost:Pypper (defaults vote)@1 | 77.17% | 4.9 |
| heart-h | AdaBoost:Pypper (defaults vote)@10 | 79.26% | 57.4 |
| heart-h | AdaBoost:Pypper (defaults vote)@25 | 78.59% | 147.3 |
| heart-h | AdaBoost:Pypper (defaults vote)@5 | 80.62% | 29.9 |
| heart-h | AdaBoost:Pypper@1 | 77.17% | 4.9 |
| heart-h | AdaBoost:Pypper@10 | 80.63% | 57.4 |
| heart-h | AdaBoost:Pypper@25 | 76.84% | 147.3 |
| heart-h | AdaBoost:Pypper@5 | 77.91% | 29.9 |
| heart-h | Boomer@10 | 79.90% | 8.4 |
| heart-h | Boomer@100 | 80.94% | 52.6 |
| heart-h | Boomer@25 | 80.94% | 20.3 |
| heart-h | Boomer@250 | 81.66% | 92.7 |
| heart-h | Boomer@50 | 80.61% | 32.0 |
| heart-h | Boomer@500 | 80.64% | 136.0 |
| heart-h | ENDER@10 | 77.86% | 9.8 |
| heart-h | ENDER@100 | 81.97% | 94.6 |
| heart-h | ENDER@25 | 82.33% | 23.9 |
| heart-h | ENDER@250 | 80.94% | 228.4 |
| heart-h | ENDER@50 | 82.67% | 47.5 |
| heart-h | ENDER@500 | 81.28% | 441.8 |
| heart-h | Slipper@10 | 77.17% | 6.6 |
| heart-h | Slipper@100 | 76.49% | 40.6 |
| heart-h | Slipper@25 | 77.20% | 15.6 |
| heart-h | Slipper@5 | 77.55% | 3.0 |
| heart-h | Slipper@50 | 77.18% | 25.3 |
| heart-statlog | AdaBoost:PFoil (defaults vote)@1 | 77.04% | 26.5 |
| heart-statlog | AdaBoost:PFoil (defaults vote)@10 | 78.52% | 268.5 |
| heart-statlog | AdaBoost:PFoil (defaults vote)@25 | 78.52% | 661.9 |
| heart-statlog | AdaBoost:PFoil (defaults vote)@5 | 78.15% | 135.4 |
| heart-statlog | AdaBoost:PFoil@1 | 77.04% | 26.5 |
| heart-statlog | AdaBoost:PFoil@10 | 78.89% | 268.5 |
| heart-statlog | AdaBoost:PFoil@25 | 78.15% | 661.9 |
| heart-statlog | AdaBoost:PFoil@5 | 78.52% | 135.4 |
| heart-statlog | AdaBoost:PFossil (defaults vote)@1 | 80.74% | 17.6 |
| heart-statlog | AdaBoost:PFossil (defaults vote)@10 | 75.93% | 187.2 |
| heart-statlog | AdaBoost:PFossil (defaults vote)@25 | 75.56% | 477.4 |
| heart-statlog | AdaBoost:PFossil (defaults vote)@5 | 78.15% | 88.7 |
| heart-statlog | AdaBoost:PFossil@1 | 80.74% | 17.6 |
| heart-statlog | AdaBoost:PFossil@10 | 77.41% | 187.2 |
| heart-statlog | AdaBoost:PFossil@25 | 74.81% | 477.4 |
| heart-statlog | AdaBoost:PFossil@5 | 75.93% | 88.7 |
| heart-statlog | AdaBoost:Pypper (defaults vote)@1 | 81.85% | 5.5 |
| heart-statlog | AdaBoost:Pypper (defaults vote)@10 | 81.48% | 60.4 |
| heart-statlog | AdaBoost:Pypper (defaults vote)@25 | 78.15% | 146.0 |
| heart-statlog | AdaBoost:Pypper (defaults vote)@5 | 81.11% | 30.1 |
| heart-statlog | AdaBoost:Pypper@1 | 81.85% | 5.5 |
| heart-statlog | AdaBoost:Pypper@10 | 78.52% | 60.4 |
| heart-statlog | AdaBoost:Pypper@25 | 79.26% | 146.0 |
| heart-statlog | AdaBoost:Pypper@5 | 79.63% | 30.1 |
| heart-statlog | Boomer@10 | 80.74% | 9.4 |
| heart-statlog | Boomer@100 | 79.26% | 67.3 |
| heart-statlog | Boomer@25 | 81.48% | 23.1 |
| heart-statlog | Boomer@250 | 78.89% | 123.5 |
| heart-statlog | Boomer@50 | 81.11% | 40.7 |
| heart-statlog | Boomer@500 | 78.15% | 175.6 |
| heart-statlog | ENDER@10 | 80.37% | 9.9 |
| heart-statlog | ENDER@100 | 84.07% | 97.4 |
| heart-statlog | ENDER@25 | 84.44% | 24.7 |
| heart-statlog | ENDER@250 | 83.70% | 239.5 |
| heart-statlog | ENDER@50 | 84.81% | 49.3 |
| heart-statlog | ENDER@500 | 81.48% | 466.5 |
| heart-statlog | Slipper@10 | 78.89% | 6.5 |
| heart-statlog | Slipper@100 | 78.52% | 44.5 |
| heart-statlog | Slipper@25 | 82.96% | 15.1 |
| heart-statlog | Slipper@5 | 78.89% | 3.3 |
| heart-statlog | Slipper@50 | 79.63% | 26.5 |
| heloc | AdaBoost:PFoil (defaults vote)@1 | 67.84% | 739.2 |
| heloc | AdaBoost:PFoil (defaults vote)@10 | 68.04% | 5027.2 |
| heloc | AdaBoost:PFoil (defaults vote)@25 | 68.55% | 7719.4 |
| heloc | AdaBoost:PFoil (defaults vote)@5 | 68.05% | 3278.7 |
| heloc | AdaBoost:PFoil@1 | 67.84% | 739.2 |
| heloc | AdaBoost:PFoil@10 | 68.09% | 5027.2 |
| heloc | AdaBoost:PFoil@25 | 68.64% | 7719.4 |
| heloc | AdaBoost:PFoil@5 | 68.16% | 3278.7 |
| heloc | AdaBoost:PFossil (defaults vote)@1 | 68.83% | 2.0 |
| heloc | AdaBoost:PFossil (defaults vote)@10 | 68.78% | 20.3 |
| heloc | AdaBoost:PFossil (defaults vote)@25 | 68.86% | 50.8 |
| heloc | AdaBoost:PFossil (defaults vote)@5 | 68.79% | 10.1 |
| heloc | AdaBoost:PFossil@1 | 68.83% | 2.0 |
| heloc | AdaBoost:PFossil@10 | 69.22% | 20.3 |
| heloc | AdaBoost:PFossil@25 | 69.42% | 50.8 |
| heloc | AdaBoost:PFossil@5 | 69.23% | 10.1 |
| heloc | AdaBoost:Pypper (defaults vote)@1 | 69.81% | 15.7 |
| heloc | AdaBoost:Pypper (defaults vote)@10 | 70.96% | 109.0 |
| heloc | AdaBoost:Pypper (defaults vote)@25 | 71.35% | 248.2 |
| heloc | AdaBoost:Pypper (defaults vote)@5 | 70.83% | 57.3 |
| heloc | AdaBoost:Pypper@1 | 69.81% | 15.7 |
| heloc | AdaBoost:Pypper@10 | 70.48% | 109.0 |
| heloc | AdaBoost:Pypper@25 | 70.47% | 248.2 |
| heloc | AdaBoost:Pypper@5 | 70.77% | 57.3 |
| heloc | Boomer@10 | 69.54% | 10.0 |
| heloc | Boomer@100 | 71.42% | 97.0 |
| heloc | Boomer@25 | 71.11% | 25.0 |
| heloc | Boomer@250 | 71.19% | 226.9 |
| heloc | Boomer@50 | 71.41% | 49.9 |
| heloc | Boomer@500 | 70.85% | 437.7 |
| heloc | ENDER@10 | 70.13% | 10.0 |
| heloc | ENDER@100 | 71.95% | 100.0 |
| heloc | ENDER@25 | 70.24% | 25.0 |
| heloc | ENDER@250 | 72.23% | 249.8 |
| heloc | ENDER@50 | 71.39% | 50.0 |
| heloc | ENDER@500 | 72.35% | 496.9 |
| heloc | Slipper@10 | 69.87% | 6.6 |
| heloc | Slipper@100 | 71.33% | 58.9 |
| heloc | Slipper@25 | 70.54% | 16.7 |
| heloc | Slipper@5 | 68.83% | 3.0 |
| heloc | Slipper@50 | 71.06% | 33.9 |
| hepatitis | AdaBoost:PFoil (defaults vote)@1 | 77.58% | 17.1 |
| hepatitis | AdaBoost:PFoil (defaults vote)@10 | 82.17% | 154.2 |
| hepatitis | AdaBoost:PFoil (defaults vote)@25 | 82.21% | 365.2 |
| hepatitis | AdaBoost:PFoil (defaults vote)@5 | 80.83% | 80.7 |
| hepatitis | AdaBoost:PFoil@1 | 77.58% | 17.1 |
| hepatitis | AdaBoost:PFoil@10 | 80.21% | 154.2 |
| hepatitis | AdaBoost:PFoil@25 | 82.12% | 365.2 |
| hepatitis | AdaBoost:PFoil@5 | 80.21% | 80.7 |
| hepatitis | AdaBoost:PFossil (defaults vote)@1 | 78.75% | 15.0 |
| hepatitis | AdaBoost:PFossil (defaults vote)@10 | 82.04% | 156.8 |
| hepatitis | AdaBoost:PFossil (defaults vote)@25 | 81.46% | 364.3 |
| hepatitis | AdaBoost:PFossil (defaults vote)@5 | 82.08% | 78.6 |
| hepatitis | AdaBoost:PFossil@1 | 78.75% | 15.0 |
| hepatitis | AdaBoost:PFossil@10 | 84.04% | 156.8 |
| hepatitis | AdaBoost:PFossil@25 | 78.92% | 364.3 |
| hepatitis | AdaBoost:PFossil@5 | 82.12% | 78.6 |
| hepatitis | AdaBoost:Pypper (defaults vote)@1 | 80.71% | 4.2 |
| hepatitis | AdaBoost:Pypper (defaults vote)@10 | 80.88% | 52.1 |
| hepatitis | AdaBoost:Pypper (defaults vote)@25 | 82.75% | 125.4 |
| hepatitis | AdaBoost:Pypper (defaults vote)@5 | 78.21% | 24.0 |
| hepatitis | AdaBoost:Pypper@1 | 80.71% | 4.2 |
| hepatitis | AdaBoost:Pypper@10 | 76.33% | 52.1 |
| hepatitis | AdaBoost:Pypper@25 | 79.50% | 125.4 |
| hepatitis | AdaBoost:Pypper@5 | 75.67% | 24.0 |
| hepatitis | Boomer@10 | 81.42% | 7.5 |
| hepatitis | Boomer@100 | 81.46% | 44.1 |
| hepatitis | Boomer@25 | 84.62% | 17.1 |
| hepatitis | Boomer@250 | 80.25% | 71.1 |
| hepatitis | Boomer@50 | 83.33% | 29.3 |
| hepatitis | Boomer@500 | 80.25% | 93.5 |
| hepatitis | ENDER@10 | 79.38% | 9.5 |
| hepatitis | ENDER@100 | 82.75% | 84.3 |
| hepatitis | ENDER@25 | 79.38% | 22.6 |
| hepatitis | ENDER@250 | 81.46% | 195.1 |
| hepatitis | ENDER@50 | 80.08% | 44.6 |
| hepatitis | ENDER@500 | 79.54% | 350.7 |
| hepatitis | Slipper@10 | 81.96% | 6.6 |
| hepatitis | Slipper@100 | 82.71% | 36.8 |
| hepatitis | Slipper@25 | 81.33% | 13.9 |
| hepatitis | Slipper@5 | 84.50% | 3.1 |
| hepatitis | Slipper@50 | 82.08% | 23.5 |
| ilpd | AdaBoost:PFoil (defaults vote)@1 | 68.94% | 64.2 |
| ilpd | AdaBoost:PFoil (defaults vote)@10 | 70.13% | 598.1 |
| ilpd | AdaBoost:PFoil (defaults vote)@25 | 69.27% | 965.6 |
| ilpd | AdaBoost:PFoil (defaults vote)@5 | 70.99% | 340.3 |
| ilpd | AdaBoost:PFoil@1 | 68.94% | 64.2 |
| ilpd | AdaBoost:PFoil@10 | 69.78% | 598.1 |
| ilpd | AdaBoost:PFoil@25 | 68.92% | 965.6 |
| ilpd | AdaBoost:PFoil@5 | 70.82% | 340.3 |
| ilpd | AdaBoost:PFossil (defaults vote)@1 | 63.28% | 2.8 |
| ilpd | AdaBoost:PFossil (defaults vote)@10 | 68.60% | 41.3 |
| ilpd | AdaBoost:PFossil (defaults vote)@25 | 72.90% | 106.5 |
| ilpd | AdaBoost:PFossil (defaults vote)@5 | 69.63% | 18.6 |
| ilpd | AdaBoost:PFossil@1 | 63.28% | 2.8 |
| ilpd | AdaBoost:PFossil@10 | 63.95% | 41.3 |
| ilpd | AdaBoost:PFossil@25 | 64.97% | 106.5 |
| ilpd | AdaBoost:PFossil@5 | 63.46% | 18.6 |
| ilpd | AdaBoost:Pypper (defaults vote)@1 | 69.14% | 2.9 |
| ilpd | AdaBoost:Pypper (defaults vote)@10 | 68.26% | 48.2 |
| ilpd | AdaBoost:Pypper (defaults vote)@25 | 71.53% | 131.9 |
| ilpd | AdaBoost:Pypper (defaults vote)@5 | 67.23% | 23.0 |
| ilpd | AdaBoost:Pypper@1 | 69.14% | 2.9 |
| ilpd | AdaBoost:Pypper@10 | 64.68% | 48.2 |
| ilpd | AdaBoost:Pypper@25 | 64.48% | 131.9 |
| ilpd | AdaBoost:Pypper@5 | 64.67% | 23.0 |
| ilpd | Boomer@10 | 71.53% | 9.4 |
| ilpd | Boomer@100 | 71.87% | 58.0 |
| ilpd | Boomer@25 | 72.22% | 20.4 |
| ilpd | Boomer@250 | 69.97% | 126.9 |
| ilpd | Boomer@50 | 72.40% | 32.1 |
| ilpd | Boomer@500 | 70.65% | 214.9 |
| ilpd | ENDER@10 | 71.36% | 9.9 |
| ilpd | ENDER@100 | 70.68% | 97.4 |
| ilpd | ENDER@25 | 71.36% | 24.6 |
| ilpd | ENDER@250 | 70.50% | 240.7 |
| ilpd | ENDER@50 | 71.54% | 49.2 |
| ilpd | ENDER@500 | 69.98% | 479.1 |
| ilpd | Slipper@10 | 71.53% | 6.6 |
| ilpd | Slipper@100 | 69.11% | 45.3 |
| ilpd | Slipper@25 | 69.64% | 14.7 |
| ilpd | Slipper@5 | 71.53% | 3.1 |
| ilpd | Slipper@50 | 68.60% | 26.4 |
| ionosphere | AdaBoost:PFoil (defaults vote)@1 | 90.87% | 18.1 |
| ionosphere | AdaBoost:PFoil (defaults vote)@10 | 92.02% | 153.5 |
| ionosphere | AdaBoost:PFoil (defaults vote)@25 | 92.02% | 374.3 |
| ionosphere | AdaBoost:PFoil (defaults vote)@5 | 91.44% | 78.9 |
| ionosphere | AdaBoost:PFoil@1 | 90.87% | 18.1 |
| ionosphere | AdaBoost:PFoil@10 | 91.73% | 153.5 |
| ionosphere | AdaBoost:PFoil@25 | 92.60% | 374.3 |
| ionosphere | AdaBoost:PFoil@5 | 90.59% | 78.9 |
| ionosphere | AdaBoost:PFossil (defaults vote)@1 | 89.75% | 13.6 |
| ionosphere | AdaBoost:PFossil (defaults vote)@10 | 93.16% | 148.8 |
| ionosphere | AdaBoost:PFossil (defaults vote)@25 | 93.44% | 347.8 |
| ionosphere | AdaBoost:PFossil (defaults vote)@5 | 93.44% | 73.0 |
| ionosphere | AdaBoost:PFossil@1 | 89.75% | 13.6 |
| ionosphere | AdaBoost:PFossil@10 | 92.02% | 148.8 |
| ionosphere | AdaBoost:PFossil@25 | 92.87% | 347.8 |
| ionosphere | AdaBoost:PFossil@5 | 92.87% | 73.0 |
| ionosphere | AdaBoost:Pypper (defaults vote)@1 | 90.60% | 6.6 |
| ionosphere | AdaBoost:Pypper (defaults vote)@10 | 92.87% | 72.5 |
| ionosphere | AdaBoost:Pypper (defaults vote)@25 | 92.87% | 170.0 |
| ionosphere | AdaBoost:Pypper (defaults vote)@5 | 92.02% | 39.6 |
| ionosphere | AdaBoost:Pypper@1 | 90.60% | 6.6 |
| ionosphere | AdaBoost:Pypper@10 | 92.60% | 72.5 |
| ionosphere | AdaBoost:Pypper@25 | 91.17% | 170.0 |
| ionosphere | AdaBoost:Pypper@5 | 91.16% | 39.6 |
| ionosphere | Boomer@10 | 90.59% | 7.4 |
| ionosphere | Boomer@100 | 93.16% | 55.9 |
| ionosphere | Boomer@25 | 91.72% | 16.9 |
| ionosphere | Boomer@250 | 94.00% | 104.9 |
| ionosphere | Boomer@50 | 93.44% | 30.6 |
| ionosphere | Boomer@500 | 94.01% | 144.9 |
| ionosphere | ENDER@10 | 79.21% | 8.6 |
| ionosphere | ENDER@100 | 92.87% | 86.6 |
| ionosphere | ENDER@25 | 88.87% | 20.6 |
| ionosphere | ENDER@250 | 93.44% | 226.2 |
| ionosphere | ENDER@50 | 92.01% | 41.2 |
| ionosphere | ENDER@500 | 94.29% | 460.8 |
| ionosphere | Slipper@10 | 92.01% | 7.4 |
| ionosphere | Slipper@100 | 93.73% | 40.0 |
| ionosphere | Slipper@25 | 93.44% | 16.2 |
| ionosphere | Slipper@5 | 89.16% | 3.7 |
| ionosphere | Slipper@50 | 93.73% | 25.5 |
| iris | AdaBoost:PFoil (defaults vote)@1 | 92.67% | 8.9 |
| iris | AdaBoost:PFoil (defaults vote)@10 | 91.33% | 72.2 |
| iris | AdaBoost:PFoil (defaults vote)@25 | 92.67% | 174.2 |
| iris | AdaBoost:PFoil (defaults vote)@5 | 92.00% | 38.9 |
| iris | AdaBoost:PFoil@1 | 92.67% | 8.9 |
| iris | AdaBoost:PFoil@10 | 91.33% | 72.2 |
| iris | AdaBoost:PFoil@25 | 92.67% | 174.2 |
| iris | AdaBoost:PFoil@5 | 92.00% | 38.9 |
| iris | AdaBoost:PFossil (defaults vote)@1 | 92.00% | 5.8 |
| iris | AdaBoost:PFossil (defaults vote)@10 | 93.33% | 73.5 |
| iris | AdaBoost:PFossil (defaults vote)@25 | 93.33% | 172.2 |
| iris | AdaBoost:PFossil (defaults vote)@5 | 94.00% | 38.2 |
| iris | AdaBoost:PFossil@1 | 92.00% | 5.8 |
| iris | AdaBoost:PFossil@10 | 93.33% | 73.5 |
| iris | AdaBoost:PFossil@25 | 93.33% | 172.2 |
| iris | AdaBoost:PFossil@5 | 94.00% | 38.2 |
| iris | AdaBoost:Pypper (defaults vote)@1 | 92.00% | 3.6 |
| iris | AdaBoost:Pypper (defaults vote)@10 | 94.00% | 35.3 |
| iris | AdaBoost:Pypper (defaults vote)@25 | 94.00% | 78.2 |
| iris | AdaBoost:Pypper (defaults vote)@5 | 92.67% | 18.2 |
| iris | AdaBoost:Pypper@1 | 92.00% | 3.6 |
| iris | AdaBoost:Pypper@10 | 94.00% | 35.3 |
| iris | AdaBoost:Pypper@25 | 90.67% | 78.2 |
| iris | AdaBoost:Pypper@5 | 93.33% | 18.2 |
| iris | Boomer@10 | 92.67% | 5.5 |
| iris | Boomer@100 | 94.67% | 27.1 |
| iris | Boomer@25 | 94.67% | 9.6 |
| iris | Boomer@250 | 94.67% | 32.1 |
| iris | Boomer@50 | 94.67% | 17.4 |
| iris | Boomer@500 | 94.67% | 34.0 |
| iris | ENDER@10 | 94.67% | 6.8 |
| iris | ENDER@100 | 96.00% | 35.3 |
| iris | ENDER@25 | 96.00% | 11.7 |
| iris | ENDER@250 | 94.67% | 76.6 |
| iris | ENDER@50 | 95.33% | 21.1 |
| iris | ENDER@500 | 94.67% | 118.9 |
| iris | Slipper@10 | 94.67% | 12.1 |
| iris | Slipper@100 | 93.33% | 60.3 |
| iris | Slipper@25 | 93.33% | 24.6 |
| iris | Slipper@5 | 94.67% | 6.6 |
| iris | Slipper@50 | 93.33% | 39.0 |
| kc1 | AdaBoost:PFoil (defaults vote)@1 | 85.87% | 130.9 |
| kc1 | AdaBoost:PFoil (defaults vote)@10 | 84.50% | 1170.3 |
| kc1 | AdaBoost:PFoil (defaults vote)@25 | 84.50% | 2087.2 |
| kc1 | AdaBoost:PFoil (defaults vote)@5 | 83.88% | 706.2 |
| kc1 | AdaBoost:PFoil@1 | 85.87% | 130.9 |
| kc1 | AdaBoost:PFoil@10 | 84.45% | 1170.3 |
| kc1 | AdaBoost:PFoil@25 | 84.50% | 2087.2 |
| kc1 | AdaBoost:PFoil@5 | 83.88% | 706.2 |
| kc1 | AdaBoost:PFossil (defaults vote)@1 | 83.31% | 3.5 |
| kc1 | AdaBoost:PFossil (defaults vote)@10 | 85.25% | 24.5 |
| kc1 | AdaBoost:PFossil (defaults vote)@25 | 85.54% | 64.2 |
| kc1 | AdaBoost:PFossil (defaults vote)@5 | 85.40% | 12.8 |
| kc1 | AdaBoost:PFossil@1 | 83.31% | 3.5 |
| kc1 | AdaBoost:PFossil@10 | 81.65% | 24.5 |
| kc1 | AdaBoost:PFossil@25 | 82.46% | 64.2 |
| kc1 | AdaBoost:PFossil@5 | 79.99% | 12.8 |
| kc1 | AdaBoost:Pypper (defaults vote)@1 | 84.49% | 4.1 |
| kc1 | AdaBoost:Pypper (defaults vote)@10 | 85.49% | 66.9 |
| kc1 | AdaBoost:Pypper (defaults vote)@25 | 85.78% | 164.2 |
| kc1 | AdaBoost:Pypper (defaults vote)@5 | 84.83% | 30.8 |
| kc1 | AdaBoost:Pypper@1 | 84.49% | 4.1 |
| kc1 | AdaBoost:Pypper@10 | 77.77% | 66.9 |
| kc1 | AdaBoost:Pypper@25 | 79.57% | 164.2 |
| kc1 | AdaBoost:Pypper@5 | 74.87% | 30.8 |
| kc1 | Boomer@10 | 85.16% | 8.1 |
| kc1 | Boomer@100 | 85.25% | 77.8 |
| kc1 | Boomer@25 | 85.35% | 21.0 |
| kc1 | Boomer@250 | 85.11% | 170.5 |
| kc1 | Boomer@50 | 85.68% | 40.7 |
| kc1 | Boomer@500 | 85.78% | 291.7 |
| kc1 | ENDER@10 | 84.54% | 10.0 |
| kc1 | ENDER@100 | 85.21% | 98.2 |
| kc1 | ENDER@25 | 84.54% | 24.9 |
| kc1 | ENDER@250 | 85.78% | 243.9 |
| kc1 | ENDER@50 | 84.54% | 49.5 |
| kc1 | ENDER@500 | 85.92% | 483.2 |
| kc1 | Slipper@10 | 85.16% | 5.8 |
| kc1 | Slipper@100 | 84.02% | 54.2 |
| kc1 | Slipper@25 | 84.26% | 15.0 |
| kc1 | Slipper@5 | 84.54% | 2.0 |
| kc1 | Slipper@50 | 84.16% | 28.4 |
| kc2 | AdaBoost:PFoil (defaults vote)@1 | 82.55% | 41.0 |
| kc2 | AdaBoost:PFoil (defaults vote)@10 | 82.75% | 300.9 |
| kc2 | AdaBoost:PFoil (defaults vote)@25 | 82.74% | 533.3 |
| kc2 | AdaBoost:PFoil (defaults vote)@5 | 83.32% | 187.4 |
| kc2 | AdaBoost:PFoil@1 | 82.55% | 41.0 |
| kc2 | AdaBoost:PFoil@10 | 82.37% | 300.9 |
| kc2 | AdaBoost:PFoil@25 | 82.55% | 533.3 |
| kc2 | AdaBoost:PFoil@5 | 83.13% | 187.4 |
| kc2 | AdaBoost:PFossil (defaults vote)@1 | 82.74% | 7.4 |
| kc2 | AdaBoost:PFossil (defaults vote)@10 | 84.86% | 77.7 |
| kc2 | AdaBoost:PFossil (defaults vote)@25 | 82.94% | 220.2 |
| kc2 | AdaBoost:PFossil (defaults vote)@5 | 81.98% | 35.3 |
| kc2 | AdaBoost:PFossil@1 | 82.74% | 7.4 |
| kc2 | AdaBoost:PFossil@10 | 83.32% | 77.7 |
| kc2 | AdaBoost:PFossil@25 | 82.93% | 220.2 |
| kc2 | AdaBoost:PFossil@5 | 82.75% | 35.3 |
| kc2 | AdaBoost:Pypper (defaults vote)@1 | 83.69% | 3.7 |
| kc2 | AdaBoost:Pypper (defaults vote)@10 | 84.08% | 47.4 |
| kc2 | AdaBoost:Pypper (defaults vote)@25 | 84.27% | 115.4 |
| kc2 | AdaBoost:Pypper (defaults vote)@5 | 83.12% | 25.8 |
| kc2 | AdaBoost:Pypper@1 | 83.69% | 3.7 |
| kc2 | AdaBoost:Pypper@10 | 80.83% | 47.4 |
| kc2 | AdaBoost:Pypper@25 | 81.60% | 115.4 |
| kc2 | AdaBoost:Pypper@5 | 80.06% | 25.8 |
| kc2 | Boomer@10 | 83.70% | 8.4 |
| kc2 | Boomer@100 | 82.36% | 67.2 |
| kc2 | Boomer@25 | 84.08% | 19.1 |
| kc2 | Boomer@250 | 81.02% | 127.2 |
| kc2 | Boomer@50 | 83.32% | 36.9 |
| kc2 | Boomer@500 | 81.40% | 195.2 |
| kc2 | ENDER@10 | 79.50% | 9.7 |
| kc2 | ENDER@100 | 84.07% | 95.3 |
| kc2 | ENDER@25 | 82.18% | 24.2 |
| kc2 | ENDER@250 | 83.88% | 233.9 |
| kc2 | ENDER@50 | 84.27% | 48.4 |
| kc2 | ENDER@500 | 84.26% | 459.4 |
| kc2 | Slipper@10 | 83.12% | 6.1 |
| kc2 | Slipper@100 | 82.17% | 48.6 |
| kc2 | Slipper@25 | 82.94% | 14.9 |
| kc2 | Slipper@5 | 83.51% | 2.9 |
| kc2 | Slipper@50 | 81.39% | 28.4 |
| kr-vs-kp | AdaBoost:PFoil (defaults vote)@1 | 99.34% | 40.8 |
| kr-vs-kp | AdaBoost:PFoil (defaults vote)@10 | 99.44% | 462.5 |
| kr-vs-kp | AdaBoost:PFoil (defaults vote)@25 | 99.56% | 1263.4 |
| kr-vs-kp | AdaBoost:PFoil (defaults vote)@5 | 99.41% | 215.5 |
| kr-vs-kp | AdaBoost:PFoil@1 | 99.34% | 40.8 |
| kr-vs-kp | AdaBoost:PFoil@10 | 99.50% | 462.5 |
| kr-vs-kp | AdaBoost:PFoil@25 | 99.66% | 1263.4 |
| kr-vs-kp | AdaBoost:PFoil@5 | 99.50% | 215.5 |
| kr-vs-kp | AdaBoost:PFossil (defaults vote)@1 | 99.37% | 14.5 |
| kr-vs-kp | AdaBoost:PFossil (defaults vote)@10 | 99.50% | 175.0 |
| kr-vs-kp | AdaBoost:PFossil (defaults vote)@25 | 99.56% | 421.4 |
| kr-vs-kp | AdaBoost:PFossil (defaults vote)@5 | 99.50% | 86.7 |
| kr-vs-kp | AdaBoost:PFossil@1 | 99.37% | 14.5 |
| kr-vs-kp | AdaBoost:PFossil@10 | 99.56% | 175.0 |
| kr-vs-kp | AdaBoost:PFossil@25 | 99.66% | 421.4 |
| kr-vs-kp | AdaBoost:PFossil@5 | 99.53% | 86.7 |
| kr-vs-kp | AdaBoost:Pypper (defaults vote)@1 | 99.25% | 23.5 |
| kr-vs-kp | AdaBoost:Pypper (defaults vote)@10 | 99.56% | 173.7 |
| kr-vs-kp | AdaBoost:Pypper (defaults vote)@25 | 99.59% | 377.6 |
| kr-vs-kp | AdaBoost:Pypper (defaults vote)@5 | 99.41% | 89.1 |
| kr-vs-kp | AdaBoost:Pypper@1 | 99.25% | 23.5 |
| kr-vs-kp | AdaBoost:Pypper@10 | 99.50% | 173.7 |
| kr-vs-kp | AdaBoost:Pypper@25 | 99.31% | 377.6 |
| kr-vs-kp | AdaBoost:Pypper@5 | 99.37% | 89.1 |
| kr-vs-kp | Boomer@10 | 93.59% | 5.0 |
| kr-vs-kp | Boomer@100 | 99.37% | 32.8 |
| kr-vs-kp | Boomer@25 | 94.09% | 11.0 |
| kr-vs-kp | Boomer@250 | 99.56% | 67.4 |
| kr-vs-kp | Boomer@50 | 96.72% | 19.2 |
| kr-vs-kp | Boomer@500 | 99.62% | 96.6 |
| kr-vs-kp | ENDER@10 | 90.43% | 4.8 |
| kr-vs-kp | ENDER@100 | 95.68% | 44.3 |
| kr-vs-kp | ENDER@25 | 90.43% | 8.3 |
| kr-vs-kp | ENDER@250 | 97.84% | 141.3 |
| kr-vs-kp | ENDER@50 | 94.24% | 18.3 |
| kr-vs-kp | ENDER@500 | 99.06% | 326.9 |
| kr-vs-kp | Slipper@10 | 96.90% | 6.6 |
| kr-vs-kp | Slipper@100 | 99.59% | 50.6 |
| kr-vs-kp | Slipper@25 | 98.09% | 16.7 |
| kr-vs-kp | Slipper@5 | 93.74% | 3.0 |
| kr-vs-kp | Slipper@50 | 99.25% | 30.5 |
| led24 | AdaBoost:PFoil (defaults vote)@1 | 61.81% | 444.2 |
| led24 | AdaBoost:PFoil (defaults vote)@10 | 68.47% | 3363.2 |
| led24 | AdaBoost:PFoil (defaults vote)@25 | 69.88% | 8220.2 |
| led24 | AdaBoost:PFoil (defaults vote)@5 | 66.12% | 1731.8 |
| led24 | AdaBoost:PFoil@1 | 61.81% | 444.2 |
| led24 | AdaBoost:PFoil@10 | 68.41% | 3363.2 |
| led24 | AdaBoost:PFoil@25 | 69.88% | 8220.2 |
| led24 | AdaBoost:PFoil@5 | 66.12% | 1731.8 |
| led24 | AdaBoost:PFossil (defaults vote)@1 | 70.00% | 45.4 |
| led24 | AdaBoost:PFossil (defaults vote)@10 | 67.12% | 567.5 |
| led24 | AdaBoost:PFossil (defaults vote)@25 | 68.88% | 2146.5 |
| led24 | AdaBoost:PFossil (defaults vote)@5 | 63.09% | 212.4 |
| led24 | AdaBoost:PFossil@1 | 70.00% | 45.4 |
| led24 | AdaBoost:PFossil@10 | 69.41% | 567.5 |
| led24 | AdaBoost:PFossil@25 | 70.31% | 2146.5 |
| led24 | AdaBoost:PFossil@5 | 67.12% | 212.4 |
| led24 | AdaBoost:Pypper (defaults vote)@1 | 68.25% | 33.9 |
| led24 | AdaBoost:Pypper (defaults vote)@10 | 46.97% | 324.9 |
| led24 | AdaBoost:Pypper (defaults vote)@25 | 31.84% | 777.8 |
| led24 | AdaBoost:Pypper (defaults vote)@5 | 51.12% | 162.4 |
| led24 | AdaBoost:Pypper@1 | 68.25% | 33.9 |
| led24 | AdaBoost:Pypper@10 | 70.28% | 324.9 |
| led24 | AdaBoost:Pypper@25 | 69.59% | 777.8 |
| led24 | AdaBoost:Pypper@5 | 69.69% | 162.4 |
| led24 | Boomer@10 | 66.88% | 10.0 |
| led24 | Boomer@100 | 72.44% | 88.5 |
| led24 | Boomer@25 | 71.00% | 24.9 |
| led24 | Boomer@250 | 72.47% | 225.2 |
| led24 | Boomer@50 | 72.22% | 47.0 |
| led24 | Boomer@500 | 71.94% | 461.4 |
| led24 | ENDER@10 | 48.84% | 8.5 |
| led24 | ENDER@100 | 72.72% | 56.8 |
| led24 | ENDER@25 | 63.62% | 18.3 |
| led24 | ENDER@250 | 73.12% | 116.9 |
| led24 | ENDER@50 | 71.88% | 33.5 |
| led24 | ENDER@500 | 73.00% | 256.8 |
| led24 | Slipper@10 | 71.56% | 52.2 |
| led24 | Slipper@100 | 70.25% | 463.5 |
| led24 | Slipper@25 | 72.19% | 127.6 |
| led24 | Slipper@5 | 71.25% | 21.4 |
| led24 | Slipper@50 | 71.34% | 244.9 |
| letter | AdaBoost:PFoil (defaults vote)@1 | 88.78% | 1083.6 |
| letter | AdaBoost:PFoil (defaults vote)@10 | 92.20% | 8731.6 |
| letter | AdaBoost:PFoil (defaults vote)@25 | 93.51% | 20420.0 |
| letter | AdaBoost:PFoil (defaults vote)@5 | 90.74% | 4595.7 |
| letter | AdaBoost:PFoil@1 | 88.78% | 1083.6 |
| letter | AdaBoost:PFoil@10 | 92.20% | 8731.6 |
| letter | AdaBoost:PFoil@25 | 93.51% | 20420.0 |
| letter | AdaBoost:PFoil@5 | 90.74% | 4595.7 |
| letter | AdaBoost:PFossil (defaults vote)@1 | 76.22% | 142.3 |
| letter | AdaBoost:PFossil (defaults vote)@10 | 27.77% | 798.6 |
| letter | AdaBoost:PFossil (defaults vote)@25 | 10.61% | 1855.0 |
| letter | AdaBoost:PFossil (defaults vote)@5 | 44.51% | 457.5 |
| letter | AdaBoost:PFossil@1 | 76.22% | 142.3 |
| letter | AdaBoost:PFossil@10 | 87.45% | 798.6 |
| letter | AdaBoost:PFossil@25 | 90.15% | 1855.0 |
| letter | AdaBoost:PFossil@5 | 84.97% | 457.5 |
| letter | AdaBoost:Pypper (defaults vote)@1 | 81.02% | 378.0 |
| letter | AdaBoost:Pypper (defaults vote)@10 | 57.71% | 2418.3 |
| letter | AdaBoost:Pypper (defaults vote)@25 | 47.44% | 5809.3 |
| letter | AdaBoost:Pypper (defaults vote)@5 | 64.49% | 1296.1 |
| letter | AdaBoost:Pypper@1 | 81.02% | 378.0 |
| letter | AdaBoost:Pypper@10 | 90.18% | 2418.3 |
| letter | AdaBoost:Pypper@25 | 89.90% | 5809.3 |
| letter | AdaBoost:Pypper@5 | 88.74% | 1296.1 |
| letter | Boomer@10 | 23.44% | 10.0 |
| letter | Boomer@100 | 75.52% | 99.9 |
| letter | Boomer@25 | 45.70% | 25.0 |
| letter | Boomer@250 | 84.01% | 249.1 |
| letter | Boomer@50 | 63.81% | 50.0 |
| letter | Boomer@500 | 87.14% | 496.1 |
| letter | ENDER@10 | 29.37% | 10.0 |
| letter | ENDER@100 | 67.55% | 100.0 |
| letter | ENDER@25 | 48.11% | 25.0 |
| letter | ENDER@250 | 73.21% | 249.7 |
| letter | ENDER@50 | 59.33% | 50.0 |
| letter | ENDER@500 | 76.49% | 498.9 |
| letter | Slipper@10 | 80.55% | 154.6 |
| letter | Slipper@100 | 92.96% | 1755.0 |
| letter | Slipper@25 | 87.26% | 425.0 |
| letter | Slipper@5 | 74.34% | 69.5 |
| letter | Slipper@50 | 91.03% | 884.4 |
| lymph | AdaBoost:PFoil (defaults vote)@1 | 82.57% | 17.1 |
| lymph | AdaBoost:PFoil (defaults vote)@10 | 83.19% | 136.4 |
| lymph | AdaBoost:PFoil (defaults vote)@25 | 82.48% | 333.4 |
| lymph | AdaBoost:PFoil (defaults vote)@5 | 79.90% | 70.6 |
| lymph | AdaBoost:PFoil@1 | 82.57% | 17.1 |
| lymph | AdaBoost:PFoil@10 | 81.14% | 136.4 |
| lymph | AdaBoost:PFoil@25 | 83.24% | 333.4 |
| lymph | AdaBoost:PFoil@5 | 77.90% | 70.6 |
| lymph | AdaBoost:PFossil (defaults vote)@1 | 81.71% | 16.2 |
| lymph | AdaBoost:PFossil (defaults vote)@10 | 81.86% | 189.5 |
| lymph | AdaBoost:PFossil (defaults vote)@25 | 81.14% | 447.2 |
| lymph | AdaBoost:PFossil (defaults vote)@5 | 82.48% | 88.2 |
| lymph | AdaBoost:PFossil@1 | 81.71% | 16.2 |
| lymph | AdaBoost:PFossil@10 | 83.19% | 189.5 |
| lymph | AdaBoost:PFossil@25 | 83.86% | 447.2 |
| lymph | AdaBoost:PFossil@5 | 83.14% | 88.2 |
| lymph | AdaBoost:Pypper (defaults vote)@1 | 79.81% | 5.7 |
| lymph | AdaBoost:Pypper (defaults vote)@10 | 79.81% | 51.7 |
| lymph | AdaBoost:Pypper (defaults vote)@25 | 82.48% | 120.5 |
| lymph | AdaBoost:Pypper (defaults vote)@5 | 79.81% | 28.5 |
| lymph | AdaBoost:Pypper@1 | 79.81% | 5.7 |
| lymph | AdaBoost:Pypper@10 | 77.81% | 51.7 |
| lymph | AdaBoost:Pypper@25 | 75.81% | 120.5 |
| lymph | AdaBoost:Pypper@5 | 79.14% | 28.5 |
| lymph | Boomer@10 | 79.71% | 8.4 |
| lymph | Boomer@100 | 85.86% | 54.2 |
| lymph | Boomer@25 | 81.81% | 19.5 |
| lymph | Boomer@250 | 86.52% | 94.4 |
| lymph | Boomer@50 | 83.19% | 33.9 |
| lymph | Boomer@500 | 86.52% | 117.9 |
| lymph | ENDER@10 | 66.86% | 9.8 |
| lymph | ENDER@100 | 81.81% | 90.7 |
| lymph | ENDER@25 | 79.05% | 23.9 |
| lymph | ENDER@250 | 84.52% | 218.9 |
| lymph | ENDER@50 | 81.81% | 47.2 |
| lymph | ENDER@500 | 87.90% | 403.3 |
| lymph | Slipper@10 | 81.76% | 18.0 |
| lymph | Slipper@100 | 87.14% | 88.1 |
| lymph | Slipper@25 | 83.81% | 35.6 |
| lymph | Slipper@5 | 82.48% | 10.2 |
| lymph | Slipper@50 | 87.19% | 56.6 |
| mofn-3-7-10 | AdaBoost:PFoil (defaults vote)@1 | 100.00% | 56.0 |
| mofn-3-7-10 | AdaBoost:PFoil (defaults vote)@10 | 99.85% | 611.1 |
| mofn-3-7-10 | AdaBoost:PFoil (defaults vote)@25 | 99.77% | 1503.9 |
| mofn-3-7-10 | AdaBoost:PFoil (defaults vote)@5 | 99.85% | 302.7 |
| mofn-3-7-10 | AdaBoost:PFoil@1 | 100.00% | 56.0 |
| mofn-3-7-10 | AdaBoost:PFoil@10 | 99.85% | 611.1 |
| mofn-3-7-10 | AdaBoost:PFoil@25 | 99.77% | 1503.9 |
| mofn-3-7-10 | AdaBoost:PFoil@5 | 99.85% | 302.7 |
| mofn-3-7-10 | AdaBoost:PFossil (defaults vote)@1 | 83.68% | 6.4 |
| mofn-3-7-10 | AdaBoost:PFossil (defaults vote)@10 | 100.00% | 141.2 |
| mofn-3-7-10 | AdaBoost:PFossil (defaults vote)@25 | 100.00% | 402.8 |
| mofn-3-7-10 | AdaBoost:PFossil (defaults vote)@5 | 99.55% | 51.8 |
| mofn-3-7-10 | AdaBoost:PFossil@1 | 83.68% | 6.4 |
| mofn-3-7-10 | AdaBoost:PFossil@10 | 96.62% | 141.2 |
| mofn-3-7-10 | AdaBoost:PFossil@25 | 99.70% | 402.8 |
| mofn-3-7-10 | AdaBoost:PFossil@5 | 90.88% | 51.8 |
| mofn-3-7-10 | AdaBoost:Pypper (defaults vote)@1 | 97.21% | 31.6 |
| mofn-3-7-10 | AdaBoost:Pypper (defaults vote)@10 | 100.00% | 225.1 |
| mofn-3-7-10 | AdaBoost:Pypper (defaults vote)@25 | 100.00% | 547.7 |
| mofn-3-7-10 | AdaBoost:Pypper (defaults vote)@5 | 100.00% | 110.0 |
| mofn-3-7-10 | AdaBoost:Pypper@1 | 97.21% | 31.6 |
| mofn-3-7-10 | AdaBoost:Pypper@10 | 100.00% | 225.1 |
| mofn-3-7-10 | AdaBoost:Pypper@25 | 100.00% | 547.7 |
| mofn-3-7-10 | AdaBoost:Pypper@5 | 100.00% | 110.0 |
| mofn-3-7-10 | Boomer@10 | 83.99% | 9.4 |
| mofn-3-7-10 | Boomer@100 | 100.00% | 48.1 |
| mofn-3-7-10 | Boomer@25 | 90.11% | 21.7 |
| mofn-3-7-10 | Boomer@250 | 100.00% | 55.4 |
| mofn-3-7-10 | Boomer@50 | 99.92% | 35.5 |
| mofn-3-7-10 | Boomer@500 | 100.00% | 63.9 |
| mofn-3-7-10 | ENDER@10 | 77.95% | 8.5 |
| mofn-3-7-10 | ENDER@100 | 87.69% | 27.7 |
| mofn-3-7-10 | ENDER@25 | 78.78% | 15.7 |
| mofn-3-7-10 | ENDER@250 | 100.00% | 37.4 |
| mofn-3-7-10 | ENDER@50 | 83.99% | 22.3 |
| mofn-3-7-10 | ENDER@500 | 100.00% | 59.2 |
| mofn-3-7-10 | Slipper@10 | 88.97% | 6.2 |
| mofn-3-7-10 | Slipper@100 | 100.00% | 69.8 |
| mofn-3-7-10 | Slipper@25 | 98.71% | 16.8 |
| mofn-3-7-10 | Slipper@5 | 83.23% | 3.0 |
| mofn-3-7-10 | Slipper@50 | 100.00% | 34.2 |
| molecular-biology_promoters | AdaBoost:PFoil (defaults vote)@1 | 86.09% | 9.0 |
| molecular-biology_promoters | AdaBoost:PFoil (defaults vote)@10 | 93.27% | 72.1 |
| molecular-biology_promoters | AdaBoost:PFoil (defaults vote)@25 | 94.36% | 166.7 |
| molecular-biology_promoters | AdaBoost:PFoil (defaults vote)@5 | 89.64% | 37.4 |
| molecular-biology_promoters | AdaBoost:PFoil@1 | 86.09% | 9.0 |
| molecular-biology_promoters | AdaBoost:PFoil@10 | 88.64% | 72.1 |
| molecular-biology_promoters | AdaBoost:PFoil@25 | 90.55% | 166.7 |
| molecular-biology_promoters | AdaBoost:PFoil@5 | 85.82% | 37.4 |
| molecular-biology_promoters | AdaBoost:PFossil (defaults vote)@1 | 82.27% | 7.4 |
| molecular-biology_promoters | AdaBoost:PFossil (defaults vote)@10 | 85.09% | 70.6 |
| molecular-biology_promoters | AdaBoost:PFossil (defaults vote)@25 | 94.36% | 173.5 |
| molecular-biology_promoters | AdaBoost:PFossil (defaults vote)@5 | 82.09% | 36.4 |
| molecular-biology_promoters | AdaBoost:PFossil@1 | 82.27% | 7.4 |
| molecular-biology_promoters | AdaBoost:PFossil@10 | 87.82% | 70.6 |
| molecular-biology_promoters | AdaBoost:PFossil@25 | 92.55% | 173.5 |
| molecular-biology_promoters | AdaBoost:PFossil@5 | 85.91% | 36.4 |
| molecular-biology_promoters | AdaBoost:Pypper (defaults vote)@1 | 81.36% | 4.3 |
| molecular-biology_promoters | AdaBoost:Pypper (defaults vote)@10 | 88.82% | 38.7 |
| molecular-biology_promoters | AdaBoost:Pypper (defaults vote)@25 | 86.82% | 89.9 |
| molecular-biology_promoters | AdaBoost:Pypper (defaults vote)@5 | 85.91% | 21.2 |
| molecular-biology_promoters | AdaBoost:Pypper@1 | 81.36% | 4.3 |
| molecular-biology_promoters | AdaBoost:Pypper@10 | 87.00% | 38.7 |
| molecular-biology_promoters | AdaBoost:Pypper@25 | 83.18% | 89.9 |
| molecular-biology_promoters | AdaBoost:Pypper@5 | 88.91% | 21.2 |
| molecular-biology_promoters | Boomer@10 | 84.09% | 8.4 |
| molecular-biology_promoters | Boomer@100 | 93.45% | 51.3 |
| molecular-biology_promoters | Boomer@25 | 88.82% | 19.5 |
| molecular-biology_promoters | Boomer@250 | 93.36% | 73.9 |
| molecular-biology_promoters | Boomer@50 | 90.64% | 32.6 |
| molecular-biology_promoters | Boomer@500 | 91.55% | 83.9 |
| molecular-biology_promoters | ENDER@10 | 85.91% | 9.5 |
| molecular-biology_promoters | ENDER@100 | 91.64% | 87.2 |
| molecular-biology_promoters | ENDER@25 | 88.00% | 22.7 |
| molecular-biology_promoters | ENDER@250 | 92.55% | 214.4 |
| molecular-biology_promoters | ENDER@50 | 89.73% | 45.6 |
| molecular-biology_promoters | ENDER@500 | 92.55% | 427.6 |
| molecular-biology_promoters | Slipper@10 | 81.18% | 6.3 |
| molecular-biology_promoters | Slipper@100 | 89.73% | 47.0 |
| molecular-biology_promoters | Slipper@25 | 85.73% | 13.7 |
| molecular-biology_promoters | Slipper@5 | 76.64% | 3.5 |
| molecular-biology_promoters | Slipper@50 | 89.73% | 26.4 |
| monks-problems-1 | AdaBoost:PFoil (defaults vote)@1 | 100.00% | 12.0 |
| monks-problems-1 | AdaBoost:PFoil (defaults vote)@10 | 100.00% | 126.6 |
| monks-problems-1 | AdaBoost:PFoil (defaults vote)@25 | 100.00% | 315.6 |
| monks-problems-1 | AdaBoost:PFoil (defaults vote)@5 | 100.00% | 63.6 |
| monks-problems-1 | AdaBoost:PFoil@1 | 100.00% | 12.0 |
| monks-problems-1 | AdaBoost:PFoil@10 | 100.00% | 126.6 |
| monks-problems-1 | AdaBoost:PFoil@25 | 100.00% | 315.6 |
| monks-problems-1 | AdaBoost:PFoil@5 | 100.00% | 63.6 |
| monks-problems-1 | AdaBoost:PFossil (defaults vote)@1 | 80.41% | 4.0 |
| monks-problems-1 | AdaBoost:PFossil (defaults vote)@10 | 87.20% | 35.1 |
| monks-problems-1 | AdaBoost:PFossil (defaults vote)@25 | 93.17% | 89.1 |
| monks-problems-1 | AdaBoost:PFossil (defaults vote)@5 | 87.23% | 19.3 |
| monks-problems-1 | AdaBoost:PFossil@1 | 80.41% | 4.0 |
| monks-problems-1 | AdaBoost:PFossil@10 | 87.20% | 35.1 |
| monks-problems-1 | AdaBoost:PFossil@25 | 93.17% | 89.1 |
| monks-problems-1 | AdaBoost:PFossil@5 | 86.68% | 19.3 |
| monks-problems-1 | AdaBoost:Pypper (defaults vote)@1 | 96.76% | 7.3 |
| monks-problems-1 | AdaBoost:Pypper (defaults vote)@10 | 100.00% | 69.8 |
| monks-problems-1 | AdaBoost:Pypper (defaults vote)@25 | 100.00% | 173.4 |
| monks-problems-1 | AdaBoost:Pypper (defaults vote)@5 | 100.00% | 37.2 |
| monks-problems-1 | AdaBoost:Pypper@1 | 96.76% | 7.3 |
| monks-problems-1 | AdaBoost:Pypper@10 | 100.00% | 69.8 |
| monks-problems-1 | AdaBoost:Pypper@25 | 100.00% | 173.4 |
| monks-problems-1 | AdaBoost:Pypper@5 | 100.00% | 37.2 |
| monks-problems-1 | Boomer@10 | 74.64% | 2.5 |
| monks-problems-1 | Boomer@100 | 100.00% | 22.2 |
| monks-problems-1 | Boomer@25 | 89.78% | 8.4 |
| monks-problems-1 | Boomer@250 | 100.00% | 27.4 |
| monks-problems-1 | Boomer@50 | 98.57% | 15.7 |
| monks-problems-1 | Boomer@500 | 100.00% | 31.4 |
| monks-problems-1 | ENDER@10 | 74.64% | 3.0 |
| monks-problems-1 | ENDER@100 | 91.38% | 53.5 |
| monks-problems-1 | ENDER@25 | 74.64% | 9.3 |
| monks-problems-1 | ENDER@250 | 100.00% | 120.2 |
| monks-problems-1 | ENDER@50 | 74.82% | 23.2 |
| monks-problems-1 | ENDER@500 | 100.00% | 204.3 |
| monks-problems-1 | Slipper@10 | 95.33% | 6.2 |
| monks-problems-1 | Slipper@100 | 100.00% | 37.4 |
| monks-problems-1 | Slipper@25 | 100.00% | 14.3 |
| monks-problems-1 | Slipper@5 | 80.72% | 2.8 |
| monks-problems-1 | Slipper@50 | 100.00% | 24.6 |
| monks-problems-2 | AdaBoost:PFoil (defaults vote)@1 | 97.50% | 49.3 |
| monks-problems-2 | AdaBoost:PFoil (defaults vote)@10 | 92.34% | 579.6 |
| monks-problems-2 | AdaBoost:PFoil (defaults vote)@25 | 91.18% | 1585.5 |
| monks-problems-2 | AdaBoost:PFoil (defaults vote)@5 | 93.51% | 263.7 |
| monks-problems-2 | AdaBoost:PFoil@1 | 97.50% | 49.3 |
| monks-problems-2 | AdaBoost:PFoil@10 | 93.17% | 579.6 |
| monks-problems-2 | AdaBoost:PFoil@25 | 92.01% | 1585.5 |
| monks-problems-2 | AdaBoost:PFoil@5 | 94.84% | 263.7 |
| monks-problems-2 | AdaBoost:PFossil (defaults vote)@1 | 66.72% | 0.4 |
| monks-problems-2 | AdaBoost:PFossil (defaults vote)@10 | 65.72% | 1.9 |
| monks-problems-2 | AdaBoost:PFossil (defaults vote)@25 | 65.72% | 4.9 |
| monks-problems-2 | AdaBoost:PFossil (defaults vote)@5 | 65.72% | 1.0 |
| monks-problems-2 | AdaBoost:PFossil@1 | 66.72% | 0.4 |
| monks-problems-2 | AdaBoost:PFossil@10 | 66.72% | 1.9 |
| monks-problems-2 | AdaBoost:PFossil@25 | 65.72% | 4.9 |
| monks-problems-2 | AdaBoost:PFossil@5 | 67.72% | 1.0 |
| monks-problems-2 | AdaBoost:Pypper (defaults vote)@1 | 74.03% | 14.5 |
| monks-problems-2 | AdaBoost:Pypper (defaults vote)@10 | 93.51% | 118.2 |
| monks-problems-2 | AdaBoost:Pypper (defaults vote)@25 | 93.34% | 238.8 |
| monks-problems-2 | AdaBoost:Pypper (defaults vote)@5 | 92.35% | 65.0 |
| monks-problems-2 | AdaBoost:Pypper@1 | 74.03% | 14.5 |
| monks-problems-2 | AdaBoost:Pypper@10 | 86.87% | 118.2 |
| monks-problems-2 | AdaBoost:Pypper@25 | 83.37% | 238.8 |
| monks-problems-2 | AdaBoost:Pypper@5 | 87.34% | 65.0 |
| monks-problems-2 | Boomer@10 | 70.23% | 9.6 |
| monks-problems-2 | Boomer@100 | 85.87% | 64.0 |
| monks-problems-2 | Boomer@25 | 69.90% | 21.9 |
| monks-problems-2 | Boomer@250 | 94.84% | 106.1 |
| monks-problems-2 | Boomer@50 | 77.21% | 40.4 |
| monks-problems-2 | Boomer@500 | 97.67% | 145.2 |
| monks-problems-2 | ENDER@10 | 65.72% | 9.7 |
| monks-problems-2 | ENDER@100 | 65.72% | 85.0 |
| monks-problems-2 | ENDER@25 | 65.72% | 23.3 |
| monks-problems-2 | ENDER@250 | 64.40% | 189.6 |
| monks-problems-2 | ENDER@50 | 65.72% | 44.9 |
| monks-problems-2 | ENDER@500 | 65.40% | 331.0 |
| monks-problems-2 | Slipper@10 | 66.90% | 6.1 |
| monks-problems-2 | Slipper@100 | 89.03% | 51.9 |
| monks-problems-2 | Slipper@25 | 75.55% | 15.0 |
| monks-problems-2 | Slipper@5 | 64.57% | 2.7 |
| monks-problems-2 | Slipper@50 | 79.05% | 28.1 |
| monks-problems-3 | AdaBoost:PFoil (defaults vote)@1 | 97.66% | 20.8 |
| monks-problems-3 | AdaBoost:PFoil (defaults vote)@10 | 97.30% | 197.7 |
| monks-problems-3 | AdaBoost:PFoil (defaults vote)@25 | 97.66% | 425.2 |
| monks-problems-3 | AdaBoost:PFoil (defaults vote)@5 | 97.66% | 107.2 |
| monks-problems-3 | AdaBoost:PFoil@1 | 97.66% | 20.8 |
| monks-problems-3 | AdaBoost:PFoil@10 | 97.30% | 197.7 |
| monks-problems-3 | AdaBoost:PFoil@25 | 97.66% | 425.2 |
| monks-problems-3 | AdaBoost:PFoil@5 | 97.66% | 107.2 |
| monks-problems-3 | AdaBoost:PFossil (defaults vote)@1 | 98.92% | 6.8 |
| monks-problems-3 | AdaBoost:PFossil (defaults vote)@10 | 98.38% | 86.8 |
| monks-problems-3 | AdaBoost:PFossil (defaults vote)@25 | 98.74% | 209.3 |
| monks-problems-3 | AdaBoost:PFossil (defaults vote)@5 | 98.38% | 43.9 |
| monks-problems-3 | AdaBoost:PFossil@1 | 98.92% | 6.8 |
| monks-problems-3 | AdaBoost:PFossil@10 | 98.20% | 86.8 |
| monks-problems-3 | AdaBoost:PFossil@25 | 98.74% | 209.3 |
| monks-problems-3 | AdaBoost:PFossil@5 | 98.20% | 43.9 |
| monks-problems-3 | AdaBoost:Pypper (defaults vote)@1 | 98.92% | 5.0 |
| monks-problems-3 | AdaBoost:Pypper (defaults vote)@10 | 98.02% | 55.9 |
| monks-problems-3 | AdaBoost:Pypper (defaults vote)@25 | 98.38% | 133.5 |
| monks-problems-3 | AdaBoost:Pypper (defaults vote)@5 | 97.66% | 32.7 |
| monks-problems-3 | AdaBoost:Pypper@1 | 98.92% | 5.0 |
| monks-problems-3 | AdaBoost:Pypper@10 | 97.48% | 55.9 |
| monks-problems-3 | AdaBoost:Pypper@25 | 98.20% | 133.5 |
| monks-problems-3 | AdaBoost:Pypper@5 | 97.66% | 32.7 |
| monks-problems-3 | Boomer@10 | 97.48% | 4.4 |
| monks-problems-3 | Boomer@100 | 98.92% | 28.0 |
| monks-problems-3 | Boomer@25 | 97.48% | 6.7 |
| monks-problems-3 | Boomer@250 | 98.20% | 46.1 |
| monks-problems-3 | Boomer@50 | 98.92% | 15.6 |
| monks-problems-3 | Boomer@500 | 97.66% | 58.7 |
| monks-problems-3 | ENDER@10 | 96.40% | 3.2 |
| monks-problems-3 | ENDER@100 | 98.19% | 28.1 |
| monks-problems-3 | ENDER@25 | 96.40% | 4.4 |
| monks-problems-3 | ENDER@250 | 98.92% | 100.6 |
| monks-problems-3 | ENDER@50 | 96.40% | 8.5 |
| monks-problems-3 | ENDER@500 | 98.92% | 201.5 |
| monks-problems-3 | Slipper@10 | 98.92% | 5.9 |
| monks-problems-3 | Slipper@100 | 97.84% | 34.4 |
| monks-problems-3 | Slipper@25 | 98.92% | 11.7 |
| monks-problems-3 | Slipper@5 | 98.20% | 3.8 |
| monks-problems-3 | Slipper@50 | 98.38% | 21.7 |
| mushroom | AdaBoost:PFoil (defaults vote)@1 | 100.00% | 11.5 |
| mushroom | AdaBoost:PFoil (defaults vote)@10 | 100.00% | 121.2 |
| mushroom | AdaBoost:PFoil (defaults vote)@25 | 100.00% | 303.8 |
| mushroom | AdaBoost:PFoil (defaults vote)@5 | 100.00% | 60.1 |
| mushroom | AdaBoost:PFoil@1 | 100.00% | 11.5 |
| mushroom | AdaBoost:PFoil@10 | 100.00% | 121.2 |
| mushroom | AdaBoost:PFoil@25 | 100.00% | 303.8 |
| mushroom | AdaBoost:PFoil@5 | 100.00% | 60.1 |
| mushroom | AdaBoost:PFossil (defaults vote)@1 | 99.95% | 12.3 |
| mushroom | AdaBoost:PFossil (defaults vote)@10 | 100.00% | 135.2 |
| mushroom | AdaBoost:PFossil (defaults vote)@25 | 99.99% | 335.9 |
| mushroom | AdaBoost:PFossil (defaults vote)@5 | 99.98% | 66.5 |
| mushroom | AdaBoost:PFossil@1 | 99.95% | 12.3 |
| mushroom | AdaBoost:PFossil@10 | 100.00% | 135.2 |
| mushroom | AdaBoost:PFossil@25 | 99.99% | 335.9 |
| mushroom | AdaBoost:PFossil@5 | 99.98% | 66.5 |
| mushroom | AdaBoost:Pypper (defaults vote)@1 | 99.94% | 9.7 |
| mushroom | AdaBoost:Pypper (defaults vote)@10 | 100.00% | 106.9 |
| mushroom | AdaBoost:Pypper (defaults vote)@25 | 100.00% | 269.5 |
| mushroom | AdaBoost:Pypper (defaults vote)@5 | 100.00% | 53.5 |
| mushroom | AdaBoost:Pypper@1 | 99.94% | 9.7 |
| mushroom | AdaBoost:Pypper@10 | 100.00% | 106.9 |
| mushroom | AdaBoost:Pypper@25 | 100.00% | 269.5 |
| mushroom | AdaBoost:Pypper@5 | 100.00% | 53.5 |
| mushroom | Boomer@10 | 98.92% | 5.7 |
| mushroom | Boomer@100 | 99.95% | 24.0 |
| mushroom | Boomer@25 | 98.97% | 11.4 |
| mushroom | Boomer@250 | 100.00% | 34.3 |
| mushroom | Boomer@50 | 99.95% | 15.3 |
| mushroom | Boomer@500 | 100.00% | 38.7 |
| mushroom | ENDER@10 | 98.52% | 6.2 |
| mushroom | ENDER@100 | 99.91% | 39.9 |
| mushroom | ENDER@25 | 98.62% | 12.9 |
| mushroom | ENDER@250 | 99.98% | 78.1 |
| mushroom | ENDER@50 | 99.51% | 24.5 |
| mushroom | ENDER@500 | 100.00% | 143.5 |
| mushroom | Slipper@10 | 100.00% | 6.6 |
| mushroom | Slipper@100 | 100.00% | 17.9 |
| mushroom | Slipper@25 | 100.00% | 10.1 |
| mushroom | Slipper@5 | 98.08% | 3.6 |
| mushroom | Slipper@50 | 100.00% | 13.7 |
| optdigits | AdaBoost:PFoil (defaults vote)@1 | 93.35% | 138.8 |
| optdigits | AdaBoost:PFoil (defaults vote)@10 | 96.99% | 1264.6 |
| optdigits | AdaBoost:PFoil (defaults vote)@25 | 97.78% | 3315.5 |
| optdigits | AdaBoost:PFoil (defaults vote)@5 | 95.94% | 611.0 |
| optdigits | AdaBoost:PFoil@1 | 93.35% | 138.8 |
| optdigits | AdaBoost:PFoil@10 | 97.05% | 1264.6 |
| optdigits | AdaBoost:PFoil@25 | 97.83% | 3315.5 |
| optdigits | AdaBoost:PFoil@5 | 96.26% | 611.0 |
| optdigits | AdaBoost:PFossil (defaults vote)@1 | 90.30% | 81.3 |
| optdigits | AdaBoost:PFossil (defaults vote)@10 | 89.34% | 645.1 |
| optdigits | AdaBoost:PFossil (defaults vote)@25 | 87.94% | 1770.1 |
| optdigits | AdaBoost:PFossil (defaults vote)@5 | 89.29% | 319.6 |
| optdigits | AdaBoost:PFossil@1 | 90.30% | 81.3 |
| optdigits | AdaBoost:PFossil@10 | 96.48% | 645.1 |
| optdigits | AdaBoost:PFossil@25 | 96.60% | 1770.1 |
| optdigits | AdaBoost:PFossil@5 | 95.41% | 319.6 |
| optdigits | AdaBoost:Pypper (defaults vote)@1 | 91.39% | 81.2 |
| optdigits | AdaBoost:Pypper (defaults vote)@10 | 92.10% | 562.9 |
| optdigits | AdaBoost:Pypper (defaults vote)@25 | 92.86% | 1322.3 |
| optdigits | AdaBoost:Pypper (defaults vote)@5 | 91.00% | 313.9 |
| optdigits | AdaBoost:Pypper@1 | 91.39% | 81.2 |
| optdigits | AdaBoost:Pypper@10 | 96.10% | 562.9 |
| optdigits | AdaBoost:Pypper@25 | 95.66% | 1322.3 |
| optdigits | AdaBoost:Pypper@5 | 95.32% | 313.9 |
| optdigits | Boomer@10 | 67.58% | 10.0 |
| optdigits | Boomer@100 | 95.48% | 99.3 |
| optdigits | Boomer@25 | 86.96% | 25.0 |
| optdigits | Boomer@250 | 96.98% | 247.4 |
| optdigits | Boomer@50 | 92.70% | 49.8 |
| optdigits | Boomer@500 | 97.72% | 488.5 |
| optdigits | ENDER@10 | 64.96% | 10.0 |
| optdigits | ENDER@100 | 91.85% | 100.0 |
| optdigits | ENDER@25 | 83.67% | 25.0 |
| optdigits | ENDER@250 | 94.32% | 250.0 |
| optdigits | ENDER@50 | 89.34% | 50.0 |
| optdigits | ENDER@500 | 95.96% | 500.0 |
| optdigits | Slipper@10 | 93.65% | 56.0 |
| optdigits | Slipper@100 | 97.78% | 630.8 |
| optdigits | Slipper@25 | 96.46% | 153.4 |
| optdigits | Slipper@5 | 87.30% | 24.4 |
| optdigits | Slipper@50 | 97.33% | 314.7 |
| ozone-level-8hr | AdaBoost:PFoil (defaults vote)@1 | 93.29% | 56.6 |
| ozone-level-8hr | AdaBoost:PFoil (defaults vote)@10 | 93.92% | 553.6 |
| ozone-level-8hr | AdaBoost:PFoil (defaults vote)@25 | 94.00% | 1374.3 |
| ozone-level-8hr | AdaBoost:PFoil (defaults vote)@5 | 93.57% | 283.3 |
| ozone-level-8hr | AdaBoost:PFoil@1 | 93.29% | 56.6 |
| ozone-level-8hr | AdaBoost:PFoil@10 | 94.20% | 553.6 |
| ozone-level-8hr | AdaBoost:PFoil@25 | 94.00% | 1374.3 |
| ozone-level-8hr | AdaBoost:PFoil@5 | 93.61% | 283.3 |
| ozone-level-8hr | AdaBoost:PFossil (defaults vote)@1 | 93.33% | 2.9 |
| ozone-level-8hr | AdaBoost:PFossil (defaults vote)@10 | 93.45% | 118.4 |
| ozone-level-8hr | AdaBoost:PFossil (defaults vote)@25 | 93.96% | 418.0 |
| ozone-level-8hr | AdaBoost:PFossil (defaults vote)@5 | 92.70% | 45.0 |
| ozone-level-8hr | AdaBoost:PFossil@1 | 93.33% | 2.9 |
| ozone-level-8hr | AdaBoost:PFossil@10 | 91.24% | 118.4 |
| ozone-level-8hr | AdaBoost:PFossil@25 | 92.97% | 418.0 |
| ozone-level-8hr | AdaBoost:PFossil@5 | 87.96% | 45.0 |
| ozone-level-8hr | AdaBoost:Pypper (defaults vote)@1 | 93.37% | 7.3 |
| ozone-level-8hr | AdaBoost:Pypper (defaults vote)@10 | 92.94% | 107.2 |
| ozone-level-8hr | AdaBoost:Pypper (defaults vote)@25 | 93.69% | 251.4 |
| ozone-level-8hr | AdaBoost:Pypper (defaults vote)@5 | 92.70% | 55.9 |
| ozone-level-8hr | AdaBoost:Pypper@1 | 93.37% | 7.3 |
| ozone-level-8hr | AdaBoost:Pypper@10 | 90.33% | 107.2 |
| ozone-level-8hr | AdaBoost:Pypper@25 | 89.70% | 251.4 |
| ozone-level-8hr | AdaBoost:Pypper@5 | 89.94% | 55.9 |
| ozone-level-8hr | Boomer@10 | 93.76% | 9.4 |
| ozone-level-8hr | Boomer@100 | 93.88% | 88.4 |
| ozone-level-8hr | Boomer@25 | 93.76% | 23.4 |
| ozone-level-8hr | Boomer@250 | 93.92% | 208.9 |
| ozone-level-8hr | Boomer@50 | 93.88% | 45.9 |
| ozone-level-8hr | Boomer@500 | 93.96% | 387.2 |
| ozone-level-8hr | ENDER@10 | 93.69% | 10.0 |
| ozone-level-8hr | ENDER@100 | 93.77% | 100.0 |
| ozone-level-8hr | ENDER@25 | 93.65% | 25.0 |
| ozone-level-8hr | ENDER@250 | 93.92% | 249.8 |
| ozone-level-8hr | ENDER@50 | 93.69% | 50.0 |
| ozone-level-8hr | ENDER@500 | 93.80% | 497.5 |
| ozone-level-8hr | Slipper@10 | 93.45% | 6.1 |
| ozone-level-8hr | Slipper@100 | 93.53% | 63.2 |
| ozone-level-8hr | Slipper@25 | 93.33% | 16.2 |
| ozone-level-8hr | Slipper@5 | 93.61% | 2.6 |
| ozone-level-8hr | Slipper@50 | 93.21% | 33.4 |
| pc1 | AdaBoost:PFoil (defaults vote)@1 | 93.06% | 48.8 |
| pc1 | AdaBoost:PFoil (defaults vote)@10 | 91.34% | 439.9 |
| pc1 | AdaBoost:PFoil (defaults vote)@25 | 91.70% | 794.6 |
| pc1 | AdaBoost:PFoil (defaults vote)@5 | 91.07% | 263.9 |
| pc1 | AdaBoost:PFoil@1 | 93.06% | 48.8 |
| pc1 | AdaBoost:PFoil@10 | 91.43% | 439.9 |
| pc1 | AdaBoost:PFoil@25 | 91.52% | 794.6 |
| pc1 | AdaBoost:PFoil@5 | 91.07% | 263.9 |
| pc1 | AdaBoost:PFossil (defaults vote)@1 | 92.88% | 7.2 |
| pc1 | AdaBoost:PFossil (defaults vote)@10 | 92.97% | 64.3 |
| pc1 | AdaBoost:PFossil (defaults vote)@25 | 92.97% | 167.0 |
| pc1 | AdaBoost:PFossil (defaults vote)@5 | 92.88% | 35.5 |
| pc1 | AdaBoost:PFossil@1 | 92.88% | 7.2 |
| pc1 | AdaBoost:PFossil@10 | 92.70% | 64.3 |
| pc1 | AdaBoost:PFossil@25 | 92.70% | 167.0 |
| pc1 | AdaBoost:PFossil@5 | 92.61% | 35.5 |
| pc1 | AdaBoost:Pypper (defaults vote)@1 | 93.15% | 4.3 |
| pc1 | AdaBoost:Pypper (defaults vote)@10 | 93.15% | 67.8 |
| pc1 | AdaBoost:Pypper (defaults vote)@25 | 93.24% | 148.6 |
| pc1 | AdaBoost:Pypper (defaults vote)@5 | 93.51% | 38.9 |
| pc1 | AdaBoost:Pypper@1 | 93.15% | 4.3 |
| pc1 | AdaBoost:Pypper@10 | 87.74% | 67.8 |
| pc1 | AdaBoost:Pypper@25 | 88.19% | 148.6 |
| pc1 | AdaBoost:Pypper@5 | 87.01% | 38.9 |
| pc1 | Boomer@10 | 93.15% | 8.4 |
| pc1 | Boomer@100 | 93.06% | 54.8 |
| pc1 | Boomer@25 | 92.88% | 17.6 |
| pc1 | Boomer@250 | 92.69% | 111.7 |
| pc1 | Boomer@50 | 93.24% | 32.2 |
| pc1 | Boomer@500 | 92.51% | 173.7 |
| pc1 | ENDER@10 | 93.06% | 9.5 |
| pc1 | ENDER@100 | 93.06% | 91.8 |
| pc1 | ENDER@25 | 93.06% | 23.3 |
| pc1 | ENDER@250 | 93.15% | 228.3 |
| pc1 | ENDER@50 | 93.06% | 46.1 |
| pc1 | ENDER@500 | 93.06% | 443.9 |
| pc1 | Slipper@10 | 93.15% | 6.1 |
| pc1 | Slipper@100 | 92.69% | 50.3 |
| pc1 | Slipper@25 | 92.70% | 15.6 |
| pc1 | Slipper@5 | 92.88% | 3.0 |
| pc1 | Slipper@50 | 92.88% | 28.7 |
| pc3 | AdaBoost:PFoil (defaults vote)@1 | 87.78% | 72.1 |
| pc3 | AdaBoost:PFoil (defaults vote)@10 | 89.06% | 621.5 |
| pc3 | AdaBoost:PFoil (defaults vote)@25 | 89.00% | 1055.3 |
| pc3 | AdaBoost:PFoil (defaults vote)@5 | 89.25% | 382.7 |
| pc3 | AdaBoost:PFoil@1 | 87.78% | 72.1 |
| pc3 | AdaBoost:PFoil@10 | 88.87% | 621.5 |
| pc3 | AdaBoost:PFoil@25 | 88.74% | 1055.3 |
| pc3 | AdaBoost:PFoil@5 | 89.12% | 382.7 |
| pc3 | AdaBoost:PFossil (defaults vote)@1 | 85.09% | 2.1 |
| pc3 | AdaBoost:PFossil (defaults vote)@10 | 88.49% | 61.0 |
| pc3 | AdaBoost:PFossil (defaults vote)@25 | 88.68% | 166.4 |
| pc3 | AdaBoost:PFossil (defaults vote)@5 | 87.91% | 24.6 |
| pc3 | AdaBoost:PFossil@1 | 85.09% | 2.1 |
| pc3 | AdaBoost:PFossil@10 | 86.24% | 61.0 |
| pc3 | AdaBoost:PFossil@25 | 87.33% | 166.4 |
| pc3 | AdaBoost:PFossil@5 | 85.86% | 24.6 |
| pc3 | AdaBoost:Pypper (defaults vote)@1 | 88.61% | 3.9 |
| pc3 | AdaBoost:Pypper (defaults vote)@10 | 88.10% | 83.1 |
| pc3 | AdaBoost:Pypper (defaults vote)@25 | 88.22% | 190.5 |
| pc3 | AdaBoost:Pypper (defaults vote)@5 | 87.58% | 46.8 |
| pc3 | AdaBoost:Pypper@1 | 88.61% | 3.9 |
| pc3 | AdaBoost:Pypper@10 | 79.20% | 83.1 |
| pc3 | AdaBoost:Pypper@25 | 81.12% | 190.5 |
| pc3 | AdaBoost:Pypper@5 | 81.12% | 46.8 |
| pc3 | Boomer@10 | 89.57% | 9.3 |
| pc3 | Boomer@100 | 89.51% | 76.7 |
| pc3 | Boomer@25 | 89.63% | 20.9 |
| pc3 | Boomer@250 | 89.63% | 180.5 |
| pc3 | Boomer@50 | 89.31% | 39.1 |
| pc3 | Boomer@500 | 89.38% | 317.1 |
| pc3 | ENDER@10 | 89.76% | 10.0 |
| pc3 | ENDER@100 | 89.25% | 99.5 |
| pc3 | ENDER@25 | 89.76% | 24.8 |
| pc3 | ENDER@250 | 89.25% | 247.6 |
| pc3 | ENDER@50 | 89.64% | 49.7 |
| pc3 | ENDER@500 | 89.25% | 491.4 |
| pc3 | Slipper@10 | 89.00% | 6.0 |
| pc3 | Slipper@100 | 88.16% | 56.8 |
| pc3 | Slipper@25 | 88.36% | 15.6 |
| pc3 | Slipper@5 | 88.68% | 2.9 |
| pc3 | Slipper@50 | 88.42% | 31.1 |
| pc4 | AdaBoost:PFoil (defaults vote)@1 | 89.85% | 52.3 |
| pc4 | AdaBoost:PFoil (defaults vote)@10 | 89.98% | 497.3 |
| pc4 | AdaBoost:PFoil (defaults vote)@25 | 90.40% | 885.4 |
| pc4 | AdaBoost:PFoil (defaults vote)@5 | 90.33% | 285.4 |
| pc4 | AdaBoost:PFoil@1 | 89.85% | 52.3 |
| pc4 | AdaBoost:PFoil@10 | 90.05% | 497.3 |
| pc4 | AdaBoost:PFoil@25 | 90.60% | 885.4 |
| pc4 | AdaBoost:PFoil@5 | 90.26% | 285.4 |
| pc4 | AdaBoost:PFossil (defaults vote)@1 | 89.51% | 13.8 |
| pc4 | AdaBoost:PFossil (defaults vote)@10 | 89.71% | 114.3 |
| pc4 | AdaBoost:PFossil (defaults vote)@25 | 90.33% | 333.2 |
| pc4 | AdaBoost:PFossil (defaults vote)@5 | 89.85% | 51.9 |
| pc4 | AdaBoost:PFossil@1 | 89.51% | 13.8 |
| pc4 | AdaBoost:PFossil@10 | 89.71% | 114.3 |
| pc4 | AdaBoost:PFossil@25 | 90.19% | 333.2 |
| pc4 | AdaBoost:PFossil@5 | 88.96% | 51.9 |
| pc4 | AdaBoost:Pypper (defaults vote)@1 | 88.55% | 8.2 |
| pc4 | AdaBoost:Pypper (defaults vote)@10 | 89.71% | 93.8 |
| pc4 | AdaBoost:Pypper (defaults vote)@25 | 90.54% | 206.7 |
| pc4 | AdaBoost:Pypper (defaults vote)@5 | 89.09% | 50.9 |
| pc4 | AdaBoost:Pypper@1 | 88.55% | 8.2 |
| pc4 | AdaBoost:Pypper@10 | 87.04% | 93.8 |
| pc4 | AdaBoost:Pypper@25 | 85.46% | 206.7 |
| pc4 | AdaBoost:Pypper@5 | 86.56% | 50.9 |
| pc4 | Boomer@10 | 89.99% | 6.9 |
| pc4 | Boomer@100 | 90.19% | 77.8 |
| pc4 | Boomer@25 | 89.99% | 20.7 |
| pc4 | Boomer@250 | 90.40% | 176.1 |
| pc4 | Boomer@50 | 89.85% | 40.3 |
| pc4 | Boomer@500 | 90.95% | 306.8 |
| pc4 | ENDER@10 | 87.79% | 7.7 |
| pc4 | ENDER@100 | 90.19% | 90.3 |
| pc4 | ENDER@25 | 88.00% | 20.2 |
| pc4 | ENDER@250 | 89.78% | 237.5 |
| pc4 | ENDER@50 | 89.57% | 42.3 |
| pc4 | ENDER@500 | 89.85% | 482.2 |
| pc4 | Slipper@10 | 89.65% | 5.3 |
| pc4 | Slipper@100 | 89.57% | 54.0 |
| pc4 | Slipper@25 | 89.85% | 14.6 |
| pc4 | Slipper@5 | 88.68% | 2.8 |
| pc4 | Slipper@50 | 89.37% | 29.2 |
| phoneme | AdaBoost:PFoil (defaults vote)@1 | 85.33% | 394.7 |
| phoneme | AdaBoost:PFoil (defaults vote)@10 | 86.03% | 3583.6 |
| phoneme | AdaBoost:PFoil (defaults vote)@25 | 85.68% | 7051.4 |
| phoneme | AdaBoost:PFoil (defaults vote)@5 | 85.60% | 2037.5 |
| phoneme | AdaBoost:PFoil@1 | 85.33% | 394.7 |
| phoneme | AdaBoost:PFoil@10 | 86.03% | 3583.6 |
| phoneme | AdaBoost:PFoil@25 | 85.68% | 7051.4 |
| phoneme | AdaBoost:PFoil@5 | 85.62% | 2037.5 |
| phoneme | AdaBoost:PFossil (defaults vote)@1 | 78.35% | 4.4 |
| phoneme | AdaBoost:PFossil (defaults vote)@10 | 79.85% | 29.8 |
| phoneme | AdaBoost:PFossil (defaults vote)@25 | 80.35% | 76.3 |
| phoneme | AdaBoost:PFossil (defaults vote)@5 | 79.66% | 15.2 |
| phoneme | AdaBoost:PFossil@1 | 78.35% | 4.4 |
| phoneme | AdaBoost:PFossil@10 | 78.13% | 29.8 |
| phoneme | AdaBoost:PFossil@25 | 78.31% | 76.3 |
| phoneme | AdaBoost:PFossil@5 | 78.15% | 15.2 |
| phoneme | AdaBoost:Pypper (defaults vote)@1 | 83.44% | 31.0 |
| phoneme | AdaBoost:Pypper (defaults vote)@10 | 84.29% | 146.7 |
| phoneme | AdaBoost:Pypper (defaults vote)@25 | 84.47% | 315.2 |
| phoneme | AdaBoost:Pypper (defaults vote)@5 | 83.97% | 101.3 |
| phoneme | AdaBoost:Pypper@1 | 83.44% | 31.0 |
| phoneme | AdaBoost:Pypper@10 | 82.12% | 146.7 |
| phoneme | AdaBoost:Pypper@25 | 81.94% | 315.2 |
| phoneme | AdaBoost:Pypper@5 | 83.31% | 101.3 |
| phoneme | Boomer@10 | 78.35% | 9.7 |
| phoneme | Boomer@100 | 84.84% | 85.5 |
| phoneme | Boomer@25 | 81.09% | 23.1 |
| phoneme | Boomer@250 | 85.62% | 191.0 |
| phoneme | Boomer@50 | 82.66% | 44.8 |
| phoneme | Boomer@500 | 85.97% | 335.2 |
| phoneme | ENDER@10 | 70.65% | 9.6 |
| phoneme | ENDER@100 | 81.64% | 91.0 |
| phoneme | ENDER@25 | 78.00% | 23.4 |
| phoneme | ENDER@250 | 83.29% | 225.1 |
| phoneme | ENDER@50 | 79.81% | 46.7 |
| phoneme | ENDER@500 | 84.31% | 449.1 |
| phoneme | Slipper@10 | 80.96% | 6.5 |
| phoneme | Slipper@100 | 84.49% | 62.0 |
| phoneme | Slipper@25 | 82.90% | 17.0 |
| phoneme | Slipper@5 | 79.03% | 3.0 |
| phoneme | Slipper@50 | 83.72% | 33.9 |
| primary-tumor | AdaBoost:PFoil (defaults vote)@1 | 43.35% | 99.1 |
| primary-tumor | AdaBoost:PFoil (defaults vote)@10 | 36.59% | 982.1 |
| primary-tumor | AdaBoost:PFoil (defaults vote)@25 | 38.05% | 2333.5 |
| primary-tumor | AdaBoost:PFoil (defaults vote)@5 | 34.22% | 513.0 |
| primary-tumor | AdaBoost:PFoil@1 | 43.35% | 99.1 |
| primary-tumor | AdaBoost:PFoil@10 | 36.59% | 982.1 |
| primary-tumor | AdaBoost:PFoil@25 | 38.05% | 2333.5 |
| primary-tumor | AdaBoost:PFoil@5 | 34.22% | 513.0 |
| primary-tumor | AdaBoost:PFossil (defaults vote)@1 | 43.38% | 66.3 |
| primary-tumor | AdaBoost:PFossil (defaults vote)@10 | 39.80% | 576.5 |
| primary-tumor | AdaBoost:PFossil (defaults vote)@25 | 37.18% | 1256.9 |
| primary-tumor | AdaBoost:PFossil (defaults vote)@5 | 39.80% | 309.8 |
| primary-tumor | AdaBoost:PFossil@1 | 43.38% | 66.3 |
| primary-tumor | AdaBoost:PFossil@10 | 36.86% | 576.5 |
| primary-tumor | AdaBoost:PFossil@25 | 33.64% | 1256.9 |
| primary-tumor | AdaBoost:PFossil@5 | 37.46% | 309.8 |
| primary-tumor | AdaBoost:Pypper (defaults vote)@1 | 37.47% | 9.1 |
| primary-tumor | AdaBoost:Pypper (defaults vote)@10 | 29.20% | 99.1 |
| primary-tumor | AdaBoost:Pypper (defaults vote)@25 | 27.43% | 250.3 |
| primary-tumor | AdaBoost:Pypper (defaults vote)@5 | 33.91% | 53.0 |
| primary-tumor | AdaBoost:Pypper@1 | 37.47% | 9.1 |
| primary-tumor | AdaBoost:Pypper@10 | 39.84% | 99.1 |
| primary-tumor | AdaBoost:Pypper@25 | 40.15% | 250.3 |
| primary-tumor | AdaBoost:Pypper@5 | 37.76% | 53.0 |
| primary-tumor | Boomer@10 | 38.65% | 10.0 |
| primary-tumor | Boomer@100 | 45.45% | 84.8 |
| primary-tumor | Boomer@25 | 42.20% | 24.6 |
| primary-tumor | Boomer@250 | 44.85% | 178.8 |
| primary-tumor | Boomer@50 | 43.38% | 47.6 |
| primary-tumor | Boomer@500 | 43.36% | 293.0 |
| primary-tumor | ENDER@10 | 27.44% | 9.3 |
| primary-tumor | ENDER@100 | 44.23% | 89.6 |
| primary-tumor | ENDER@25 | 31.28% | 22.8 |
| primary-tumor | ENDER@250 | 48.36% | 219.5 |
| primary-tumor | ENDER@50 | 37.76% | 45.0 |
| primary-tumor | ENDER@500 | 48.07% | 425.4 |
| primary-tumor | Slipper@10 | 43.08% | 107.7 |
| primary-tumor | Slipper@100 | 41.60% | 736.4 |
| primary-tumor | Slipper@25 | 41.90% | 249.6 |
| primary-tumor | Slipper@5 | 41.59% | 50.9 |
| primary-tumor | Slipper@50 | 41.89% | 447.6 |
| qsar-biodeg | AdaBoost:PFoil (defaults vote)@1 | 84.55% | 62.7 |
| qsar-biodeg | AdaBoost:PFoil (defaults vote)@10 | 84.46% | 527.6 |
| qsar-biodeg | AdaBoost:PFoil (defaults vote)@25 | 84.93% | 850.2 |
| qsar-biodeg | AdaBoost:PFoil (defaults vote)@5 | 84.17% | 323.2 |
| qsar-biodeg | AdaBoost:PFoil@1 | 84.55% | 62.7 |
| qsar-biodeg | AdaBoost:PFoil@10 | 84.65% | 527.6 |
| qsar-biodeg | AdaBoost:PFoil@25 | 85.03% | 850.2 |
| qsar-biodeg | AdaBoost:PFoil@5 | 83.89% | 323.2 |
| qsar-biodeg | AdaBoost:PFossil (defaults vote)@1 | 84.65% | 12.7 |
| qsar-biodeg | AdaBoost:PFossil (defaults vote)@10 | 84.55% | 100.2 |
| qsar-biodeg | AdaBoost:PFossil (defaults vote)@25 | 85.79% | 275.7 |
| qsar-biodeg | AdaBoost:PFossil (defaults vote)@5 | 85.22% | 46.4 |
| qsar-biodeg | AdaBoost:PFossil@1 | 84.65% | 12.7 |
| qsar-biodeg | AdaBoost:PFossil@10 | 84.46% | 100.2 |
| qsar-biodeg | AdaBoost:PFossil@25 | 85.70% | 275.7 |
| qsar-biodeg | AdaBoost:PFossil@5 | 83.71% | 46.4 |
| qsar-biodeg | AdaBoost:Pypper (defaults vote)@1 | 83.70% | 13.3 |
| qsar-biodeg | AdaBoost:Pypper (defaults vote)@10 | 84.46% | 105.3 |
| qsar-biodeg | AdaBoost:Pypper (defaults vote)@25 | 84.55% | 223.6 |
| qsar-biodeg | AdaBoost:Pypper (defaults vote)@5 | 83.80% | 61.6 |
| qsar-biodeg | AdaBoost:Pypper@1 | 83.70% | 13.3 |
| qsar-biodeg | AdaBoost:Pypper@10 | 82.19% | 105.3 |
| qsar-biodeg | AdaBoost:Pypper@25 | 81.43% | 223.6 |
| qsar-biodeg | AdaBoost:Pypper@5 | 82.76% | 61.6 |
| qsar-biodeg | Boomer@10 | 80.95% | 10.0 |
| qsar-biodeg | Boomer@100 | 85.41% | 85.6 |
| qsar-biodeg | Boomer@25 | 84.64% | 24.3 |
| qsar-biodeg | Boomer@250 | 86.26% | 186.6 |
| qsar-biodeg | Boomer@50 | 85.60% | 46.5 |
| qsar-biodeg | Boomer@500 | 85.50% | 331.3 |
| qsar-biodeg | ENDER@10 | 77.44% | 10.0 |
| qsar-biodeg | ENDER@100 | 85.50% | 99.9 |
| qsar-biodeg | ENDER@25 | 82.18% | 24.9 |
| qsar-biodeg | ENDER@250 | 86.27% | 249.0 |
| qsar-biodeg | ENDER@50 | 84.54% | 49.9 |
| qsar-biodeg | ENDER@500 | 86.55% | 496.2 |
| qsar-biodeg | Slipper@10 | 82.95% | 6.0 |
| qsar-biodeg | Slipper@100 | 84.47% | 57.8 |
| qsar-biodeg | Slipper@25 | 82.95% | 16.6 |
| qsar-biodeg | Slipper@5 | 80.96% | 2.6 |
| qsar-biodeg | Slipper@50 | 83.13% | 31.6 |
| segment | AdaBoost:PFoil (defaults vote)@1 | 95.19% | 68.8 |
| segment | AdaBoost:PFoil (defaults vote)@10 | 94.94% | 510.6 |
| segment | AdaBoost:PFoil (defaults vote)@25 | 96.75% | 1058.6 |
| segment | AdaBoost:PFoil (defaults vote)@5 | 96.19% | 302.3 |
| segment | AdaBoost:PFoil@1 | 95.19% | 68.8 |
| segment | AdaBoost:PFoil@10 | 94.98% | 510.6 |
| segment | AdaBoost:PFoil@25 | 96.71% | 1058.6 |
| segment | AdaBoost:PFoil@5 | 96.28% | 302.3 |
| segment | AdaBoost:PFossil (defaults vote)@1 | 93.33% | 30.5 |
| segment | AdaBoost:PFossil (defaults vote)@10 | 94.11% | 319.3 |
| segment | AdaBoost:PFossil (defaults vote)@25 | 94.94% | 753.8 |
| segment | AdaBoost:PFossil (defaults vote)@5 | 94.85% | 174.3 |
| segment | AdaBoost:PFossil@1 | 93.33% | 30.5 |
| segment | AdaBoost:PFossil@10 | 95.45% | 319.3 |
| segment | AdaBoost:PFossil@25 | 96.49% | 753.8 |
| segment | AdaBoost:PFossil@5 | 96.06% | 174.3 |
| segment | AdaBoost:Pypper (defaults vote)@1 | 94.03% | 24.8 |
| segment | AdaBoost:Pypper (defaults vote)@10 | 94.29% | 198.2 |
| segment | AdaBoost:Pypper (defaults vote)@25 | 95.58% | 449.3 |
| segment | AdaBoost:Pypper (defaults vote)@5 | 93.64% | 116.3 |
| segment | AdaBoost:Pypper@1 | 94.03% | 24.8 |
| segment | AdaBoost:Pypper@10 | 94.81% | 198.2 |
| segment | AdaBoost:Pypper@25 | 93.90% | 449.3 |
| segment | AdaBoost:Pypper@5 | 95.63% | 116.3 |
| segment | Boomer@10 | 85.02% | 8.0 |
| segment | Boomer@100 | 95.45% | 65.5 |
| segment | Boomer@25 | 93.20% | 17.9 |
| segment | Boomer@250 | 96.45% | 173.4 |
| segment | Boomer@50 | 94.20% | 32.5 |
| segment | Boomer@500 | 96.54% | 315.6 |
| segment | ENDER@10 | 65.76% | 6.2 |
| segment | ENDER@100 | 93.33% | 63.5 |
| segment | ENDER@25 | 90.91% | 15.9 |
| segment | ENDER@250 | 94.29% | 178.6 |
| segment | ENDER@50 | 92.81% | 31.1 |
| segment | ENDER@500 | 95.06% | 406.3 |
| segment | Slipper@10 | 94.24% | 32.8 |
| segment | Slipper@100 | 96.71% | 274.5 |
| segment | Slipper@25 | 95.84% | 79.0 |
| segment | Slipper@5 | 92.90% | 16.5 |
| segment | Slipper@50 | 96.49% | 149.8 |
| sick | AdaBoost:PFoil (defaults vote)@1 | 97.99% | 63.5 |
| sick | AdaBoost:PFoil (defaults vote)@10 | 97.96% | 575.5 |
| sick | AdaBoost:PFoil (defaults vote)@25 | 97.93% | 1111.3 |
| sick | AdaBoost:PFoil (defaults vote)@5 | 97.91% | 321.9 |
| sick | AdaBoost:PFoil@1 | 97.99% | 63.5 |
| sick | AdaBoost:PFoil@10 | 97.99% | 575.5 |
| sick | AdaBoost:PFoil@25 | 97.96% | 1111.3 |
| sick | AdaBoost:PFoil@5 | 97.93% | 321.9 |
| sick | AdaBoost:PFossil (defaults vote)@1 | 98.30% | 16.4 |
| sick | AdaBoost:PFossil (defaults vote)@10 | 98.25% | 121.9 |
| sick | AdaBoost:PFossil (defaults vote)@25 | 98.33% | 317.3 |
| sick | AdaBoost:PFossil (defaults vote)@5 | 98.17% | 59.5 |
| sick | AdaBoost:PFossil@1 | 98.30% | 16.4 |
| sick | AdaBoost:PFossil@10 | 98.30% | 121.9 |
| sick | AdaBoost:PFossil@25 | 98.33% | 317.3 |
| sick | AdaBoost:PFossil@5 | 97.93% | 59.5 |
| sick | AdaBoost:Pypper (defaults vote)@1 | 98.30% | 10.5 |
| sick | AdaBoost:Pypper (defaults vote)@10 | 98.30% | 92.8 |
| sick | AdaBoost:Pypper (defaults vote)@25 | 98.52% | 200.2 |
| sick | AdaBoost:Pypper (defaults vote)@5 | 98.41% | 53.2 |
| sick | AdaBoost:Pypper@1 | 98.30% | 10.5 |
| sick | AdaBoost:Pypper@10 | 97.99% | 92.8 |
| sick | AdaBoost:Pypper@25 | 97.96% | 200.2 |
| sick | AdaBoost:Pypper@5 | 97.99% | 53.2 |
| sick | Boomer@10 | 98.12% | 8.4 |
| sick | Boomer@100 | 98.28% | 56.4 |
| sick | Boomer@25 | 98.06% | 19.1 |
| sick | Boomer@250 | 98.33% | 111.0 |
| sick | Boomer@50 | 98.17% | 33.6 |
| sick | Boomer@500 | 98.20% | 177.7 |
| sick | ENDER@10 | 93.88% | 9.0 |
| sick | ENDER@100 | 98.14% | 86.8 |
| sick | ENDER@25 | 97.75% | 20.6 |
| sick | ENDER@250 | 98.06% | 223.4 |
| sick | ENDER@50 | 98.06% | 41.4 |
| sick | ENDER@500 | 98.06% | 445.2 |
| sick | Slipper@10 | 97.77% | 6.0 |
| sick | Slipper@100 | 98.33% | 53.4 |
| sick | Slipper@25 | 98.17% | 15.5 |
| sick | Slipper@5 | 97.59% | 3.0 |
| sick | Slipper@50 | 98.12% | 29.2 |
| solar-flare | AdaBoost:PFoil (defaults vote)@1 | 73.73% | 85.2 |
| solar-flare | AdaBoost:PFoil (defaults vote)@10 | 72.24% | 833.1 |
| solar-flare | AdaBoost:PFoil (defaults vote)@25 | 70.18% | 1579.1 |
| solar-flare | AdaBoost:PFoil (defaults vote)@5 | 71.76% | 491.2 |
| solar-flare | AdaBoost:PFoil@1 | 73.73% | 85.2 |
| solar-flare | AdaBoost:PFoil@10 | 72.24% | 833.1 |
| solar-flare | AdaBoost:PFoil@25 | 70.18% | 1579.1 |
| solar-flare | AdaBoost:PFoil@5 | 71.76% | 491.2 |
| solar-flare | AdaBoost:PFossil (defaults vote)@1 | 74.02% | 14.5 |
| solar-flare | AdaBoost:PFossil (defaults vote)@10 | 71.10% | 137.9 |
| solar-flare | AdaBoost:PFossil (defaults vote)@25 | 71.86% | 356.2 |
| solar-flare | AdaBoost:PFossil (defaults vote)@5 | 72.14% | 69.6 |
| solar-flare | AdaBoost:PFossil@1 | 74.02% | 14.5 |
| solar-flare | AdaBoost:PFossil@10 | 72.04% | 137.9 |
| solar-flare | AdaBoost:PFossil@25 | 72.70% | 356.2 |
| solar-flare | AdaBoost:PFossil@5 | 72.79% | 69.6 |
| solar-flare | AdaBoost:Pypper (defaults vote)@1 | 69.52% | 7.5 |
| solar-flare | AdaBoost:Pypper (defaults vote)@10 | 68.67% | 114.2 |
| solar-flare | AdaBoost:Pypper (defaults vote)@25 | 66.13% | 278.4 |
| solar-flare | AdaBoost:Pypper (defaults vote)@5 | 68.77% | 57.5 |
| solar-flare | AdaBoost:Pypper@1 | 69.52% | 7.5 |
| solar-flare | AdaBoost:Pypper@10 | 73.92% | 114.2 |
| solar-flare | AdaBoost:Pypper@25 | 73.64% | 278.4 |
| solar-flare | AdaBoost:Pypper@5 | 73.27% | 57.5 |
| solar-flare | Boomer@10 | 72.98% | 6.0 |
| solar-flare | Boomer@100 | 74.11% | 58.1 |
| solar-flare | Boomer@25 | 74.11% | 13.6 |
| solar-flare | Boomer@250 | 72.89% | 165.0 |
| solar-flare | Boomer@50 | 75.05% | 29.7 |
| solar-flare | Boomer@500 | 73.45% | 331.1 |
| solar-flare | ENDER@10 | 41.93% | 4.5 |
| solar-flare | ENDER@100 | 75.05% | 67.6 |
| solar-flare | ENDER@25 | 71.48% | 13.2 |
| solar-flare | ENDER@250 | 74.58% | 202.5 |
| solar-flare | ENDER@50 | 74.02% | 28.9 |
| solar-flare | ENDER@500 | 74.58% | 440.2 |
| solar-flare | Slipper@10 | 73.83% | 27.2 |
| solar-flare | Slipper@100 | 73.27% | 173.3 |
| solar-flare | Slipper@25 | 74.02% | 66.0 |
| solar-flare | Slipper@5 | 73.17% | 12.4 |
| solar-flare | Slipper@50 | 73.36% | 111.4 |
| sonar | AdaBoost:PFoil (defaults vote)@1 | 77.90% | 14.8 |
| sonar | AdaBoost:PFoil (defaults vote)@10 | 78.40% | 113.7 |
| sonar | AdaBoost:PFoil (defaults vote)@25 | 83.69% | 263.9 |
| sonar | AdaBoost:PFoil (defaults vote)@5 | 76.50% | 59.6 |
| sonar | AdaBoost:PFoil@1 | 77.90% | 14.8 |
| sonar | AdaBoost:PFoil@10 | 82.26% | 113.7 |
| sonar | AdaBoost:PFoil@25 | 83.64% | 263.9 |
| sonar | AdaBoost:PFoil@5 | 76.50% | 59.6 |
| sonar | AdaBoost:PFossil (defaults vote)@1 | 73.55% | 16.7 |
| sonar | AdaBoost:PFossil (defaults vote)@10 | 79.40% | 144.5 |
| sonar | AdaBoost:PFossil (defaults vote)@25 | 79.43% | 343.9 |
| sonar | AdaBoost:PFossil (defaults vote)@5 | 75.50% | 75.9 |
| sonar | AdaBoost:PFossil@1 | 73.55% | 16.7 |
| sonar | AdaBoost:PFossil@10 | 80.36% | 144.5 |
| sonar | AdaBoost:PFossil@25 | 80.36% | 343.9 |
| sonar | AdaBoost:PFossil@5 | 78.38% | 75.9 |
| sonar | AdaBoost:Pypper (defaults vote)@1 | 73.57% | 6.6 |
| sonar | AdaBoost:Pypper (defaults vote)@10 | 83.67% | 63.1 |
| sonar | AdaBoost:Pypper (defaults vote)@25 | 87.05% | 144.7 |
| sonar | AdaBoost:Pypper (defaults vote)@5 | 79.83% | 34.1 |
| sonar | AdaBoost:Pypper@1 | 73.57% | 6.6 |
| sonar | AdaBoost:Pypper@10 | 79.31% | 63.1 |
| sonar | AdaBoost:Pypper@25 | 80.31% | 144.7 |
| sonar | AdaBoost:Pypper@5 | 77.40% | 34.1 |
| sonar | Boomer@10 | 76.48% | 10.0 |
| sonar | Boomer@100 | 85.62% | 72.8 |
| sonar | Boomer@25 | 80.86% | 23.0 |
| sonar | Boomer@250 | 86.10% | 125.5 |
| sonar | Boomer@50 | 82.26% | 41.5 |
| sonar | Boomer@500 | 86.10% | 157.7 |
| sonar | ENDER@10 | 72.62% | 10.0 |
| sonar | ENDER@100 | 79.83% | 99.6 |
| sonar | ENDER@25 | 75.50% | 25.0 |
| sonar | ENDER@250 | 83.69% | 248.7 |
| sonar | ENDER@50 | 78.38% | 49.9 |
| sonar | ENDER@500 | 84.14% | 495.0 |
| sonar | Slipper@10 | 71.60% | 7.2 |
| sonar | Slipper@100 | 79.38% | 51.7 |
| sonar | Slipper@25 | 72.62% | 17.9 |
| sonar | Slipper@5 | 70.64% | 3.4 |
| sonar | Slipper@50 | 73.60% | 31.1 |
| soybean | AdaBoost:PFoil (defaults vote)@1 | 90.92% | 53.1 |
| soybean | AdaBoost:PFoil (defaults vote)@10 | 91.95% | 457.8 |
| soybean | AdaBoost:PFoil (defaults vote)@25 | 92.83% | 1113.3 |
| soybean | AdaBoost:PFoil (defaults vote)@5 | 91.51% | 243.4 |
| soybean | AdaBoost:PFoil@1 | 90.92% | 53.1 |
| soybean | AdaBoost:PFoil@10 | 91.95% | 457.8 |
| soybean | AdaBoost:PFoil@25 | 92.83% | 1113.3 |
| soybean | AdaBoost:PFoil@5 | 91.22% | 243.4 |
| soybean | AdaBoost:PFossil (defaults vote)@1 | 92.24% | 42.1 |
| soybean | AdaBoost:PFossil (defaults vote)@10 | 91.66% | 444.0 |
| soybean | AdaBoost:PFossil (defaults vote)@25 | 90.78% | 1080.3 |
| soybean | AdaBoost:PFossil (defaults vote)@5 | 92.10% | 222.5 |
| soybean | AdaBoost:PFossil@1 | 92.24% | 42.1 |
| soybean | AdaBoost:PFossil@10 | 92.55% | 444.0 |
| soybean | AdaBoost:PFossil@25 | 91.80% | 1080.3 |
| soybean | AdaBoost:PFossil@5 | 92.39% | 222.5 |
| soybean | AdaBoost:Pypper (defaults vote)@1 | 90.50% | 28.2 |
| soybean | AdaBoost:Pypper (defaults vote)@10 | 74.68% | 161.5 |
| soybean | AdaBoost:Pypper (defaults vote)@25 | 67.79% | 383.5 |
| soybean | AdaBoost:Pypper (defaults vote)@5 | 78.19% | 83.5 |
| soybean | AdaBoost:Pypper@1 | 90.50% | 28.2 |
| soybean | AdaBoost:Pypper@10 | 85.36% | 161.5 |
| soybean | AdaBoost:Pypper@25 | 84.48% | 383.5 |
| soybean | AdaBoost:Pypper@5 | 87.86% | 83.5 |
| soybean | Boomer@10 | 67.65% | 10.0 |
| soybean | Boomer@100 | 93.42% | 44.8 |
| soybean | Boomer@25 | 90.93% | 24.7 |
| soybean | Boomer@250 | 95.03% | 83.6 |
| soybean | Boomer@50 | 91.36% | 33.4 |
| soybean | Boomer@500 | 94.29% | 147.8 |
| soybean | ENDER@10 | 49.36% | 9.7 |
| soybean | ENDER@100 | 88.74% | 76.8 |
| soybean | ENDER@25 | 56.66% | 22.7 |
| soybean | ENDER@250 | 91.81% | 164.1 |
| soybean | ENDER@50 | 67.07% | 40.9 |
| soybean | ENDER@500 | 92.39% | 323.5 |
| soybean | Slipper@10 | 92.40% | 57.5 |
| soybean | Slipper@100 | 93.85% | 373.6 |
| soybean | Slipper@25 | 93.56% | 127.5 |
| soybean | Slipper@5 | 90.05% | 32.3 |
| soybean | Slipper@50 | 93.71% | 222.8 |
| spambase | AdaBoost:PFoil (defaults vote)@1 | 93.87% | 126.1 |
| spambase | AdaBoost:PFoil (defaults vote)@10 | 94.76% | 1136.2 |
| spambase | AdaBoost:PFoil (defaults vote)@25 | 94.74% | 1931.2 |
| spambase | AdaBoost:PFoil (defaults vote)@5 | 94.57% | 698.3 |
| spambase | AdaBoost:PFoil@1 | 93.87% | 126.1 |
| spambase | AdaBoost:PFoil@10 | 94.83% | 1136.2 |
| spambase | AdaBoost:PFoil@25 | 94.78% | 1931.2 |
| spambase | AdaBoost:PFoil@5 | 94.63% | 698.3 |
| spambase | AdaBoost:PFossil (defaults vote)@1 | 92.81% | 12.1 |
| spambase | AdaBoost:PFossil (defaults vote)@10 | 93.85% | 90.5 |
| spambase | AdaBoost:PFossil (defaults vote)@25 | 94.13% | 221.5 |
| spambase | AdaBoost:PFossil (defaults vote)@5 | 93.54% | 45.2 |
| spambase | AdaBoost:PFossil@1 | 92.81% | 12.1 |
| spambase | AdaBoost:PFossil@10 | 94.26% | 90.5 |
| spambase | AdaBoost:PFossil@25 | 94.59% | 221.5 |
| spambase | AdaBoost:PFossil@5 | 93.76% | 45.2 |
| spambase | AdaBoost:Pypper (defaults vote)@1 | 93.11% | 26.4 |
| spambase | AdaBoost:Pypper (defaults vote)@10 | 94.05% | 156.7 |
| spambase | AdaBoost:Pypper (defaults vote)@25 | 94.37% | 314.7 |
| spambase | AdaBoost:Pypper (defaults vote)@5 | 93.76% | 102.1 |
| spambase | AdaBoost:Pypper@1 | 93.11% | 26.4 |
| spambase | AdaBoost:Pypper@10 | 92.09% | 156.7 |
| spambase | AdaBoost:Pypper@25 | 91.96% | 314.7 |
| spambase | AdaBoost:Pypper@5 | 93.02% | 102.1 |
| spambase | Boomer@10 | 91.33% | 10.0 |
| spambase | Boomer@100 | 94.91% | 84.4 |
| spambase | Boomer@25 | 93.15% | 24.6 |
| spambase | Boomer@250 | 95.52% | 178.1 |
| spambase | Boomer@50 | 94.37% | 46.1 |
| spambase | Boomer@500 | 95.74% | 302.9 |
| spambase | ENDER@10 | 86.92% | 10.0 |
| spambase | ENDER@100 | 94.41% | 99.3 |
| spambase | ENDER@25 | 91.68% | 25.0 |
| spambase | ENDER@250 | 95.13% | 247.4 |
| spambase | ENDER@50 | 93.44% | 50.0 |
| spambase | ENDER@500 | 95.31% | 496.3 |
| spambase | Slipper@10 | 91.18% | 6.8 |
| spambase | Slipper@100 | 93.83% | 63.3 |
| spambase | Slipper@25 | 92.78% | 18.0 |
| spambase | Slipper@5 | 88.09% | 3.0 |
| spambase | Slipper@50 | 93.65% | 34.3 |
| splice | AdaBoost:PFoil (defaults vote)@1 | 92.76% | 78.2 |
| splice | AdaBoost:PFoil (defaults vote)@10 | 95.92% | 591.3 |
| splice | AdaBoost:PFoil (defaults vote)@25 | 96.18% | 1034.8 |
| splice | AdaBoost:PFoil (defaults vote)@5 | 95.33% | 367.7 |
| splice | AdaBoost:PFoil@1 | 92.76% | 78.2 |
| splice | AdaBoost:PFoil@10 | 96.05% | 591.3 |
| splice | AdaBoost:PFoil@25 | 96.08% | 1034.8 |
| splice | AdaBoost:PFoil@5 | 95.58% | 367.7 |
| splice | AdaBoost:PFossil (defaults vote)@1 | 94.23% | 23.7 |
| splice | AdaBoost:PFossil (defaults vote)@10 | 94.73% | 321.9 |
| splice | AdaBoost:PFossil (defaults vote)@25 | 95.14% | 869.7 |
| splice | AdaBoost:PFossil (defaults vote)@5 | 93.73% | 153.5 |
| splice | AdaBoost:PFossil@1 | 94.23% | 23.7 |
| splice | AdaBoost:PFossil@10 | 94.86% | 321.9 |
| splice | AdaBoost:PFossil@25 | 94.61% | 869.7 |
| splice | AdaBoost:PFossil@5 | 94.83% | 153.5 |
| splice | AdaBoost:Pypper (defaults vote)@1 | 93.20% | 26.8 |
| splice | AdaBoost:Pypper (defaults vote)@10 | 94.04% | 214.3 |
| splice | AdaBoost:Pypper (defaults vote)@25 | 95.14% | 475.2 |
| splice | AdaBoost:Pypper (defaults vote)@5 | 92.85% | 119.0 |
| splice | AdaBoost:Pypper@1 | 93.20% | 26.8 |
| splice | AdaBoost:Pypper@10 | 94.42% | 214.3 |
| splice | AdaBoost:Pypper@25 | 92.76% | 475.2 |
| splice | AdaBoost:Pypper@5 | 94.26% | 119.0 |
| splice | Boomer@10 | 91.66% | 9.9 |
| splice | Boomer@100 | 96.30% | 92.9 |
| splice | Boomer@25 | 95.20% | 21.8 |
| splice | Boomer@250 | 96.52% | 234.6 |
| splice | Boomer@50 | 96.24% | 43.7 |
| splice | Boomer@500 | 96.55% | 451.3 |
| splice | ENDER@10 | 61.88% | 5.8 |
| splice | ENDER@100 | 95.08% | 66.9 |
| splice | ENDER@25 | 92.66% | 15.8 |
| splice | ENDER@250 | 96.08% | 206.9 |
| splice | ENDER@50 | 94.73% | 31.0 |
| splice | ENDER@500 | 96.30% | 452.9 |
| splice | Slipper@10 | 94.20% | 17.5 |
| splice | Slipper@100 | 95.67% | 187.3 |
| splice | Slipper@25 | 94.89% | 47.6 |
| splice | Slipper@5 | 92.23% | 7.2 |
| splice | Slipper@50 | 95.71% | 97.0 |
| texture | AdaBoost:PFoil (defaults vote)@1 | 94.51% | 156.3 |
| texture | AdaBoost:PFoil (defaults vote)@10 | 97.02% | 1281.6 |
| texture | AdaBoost:PFoil (defaults vote)@25 | 97.78% | 3147.1 |
| texture | AdaBoost:PFoil (defaults vote)@5 | 96.16% | 649.3 |
| texture | AdaBoost:PFoil@1 | 94.51% | 156.3 |
| texture | AdaBoost:PFoil@10 | 97.04% | 1281.6 |
| texture | AdaBoost:PFoil@25 | 97.78% | 3147.1 |
| texture | AdaBoost:PFoil@5 | 96.31% | 649.3 |
| texture | AdaBoost:PFossil (defaults vote)@1 | 92.22% | 77.9 |
| texture | AdaBoost:PFossil (defaults vote)@10 | 95.15% | 692.8 |
| texture | AdaBoost:PFossil (defaults vote)@25 | 95.93% | 1674.7 |
| texture | AdaBoost:PFossil (defaults vote)@5 | 94.82% | 379.1 |
| texture | AdaBoost:PFossil@1 | 92.22% | 77.9 |
| texture | AdaBoost:PFossil@10 | 96.40% | 692.8 |
| texture | AdaBoost:PFossil@25 | 96.27% | 1674.7 |
| texture | AdaBoost:PFossil@5 | 95.89% | 379.1 |
| texture | AdaBoost:Pypper (defaults vote)@1 | 92.40% | 81.3 |
| texture | AdaBoost:Pypper (defaults vote)@10 | 94.35% | 522.5 |
| texture | AdaBoost:Pypper (defaults vote)@25 | 95.04% | 1170.3 |
| texture | AdaBoost:Pypper (defaults vote)@5 | 93.09% | 290.8 |
| texture | AdaBoost:Pypper@1 | 92.40% | 81.3 |
| texture | AdaBoost:Pypper@10 | 95.27% | 522.5 |
| texture | AdaBoost:Pypper@25 | 93.20% | 1170.3 |
| texture | AdaBoost:Pypper@5 | 95.60% | 290.8 |
| texture | Boomer@10 | 71.31% | 10.0 |
| texture | Boomer@100 | 93.80% | 89.4 |
| texture | Boomer@25 | 86.24% | 24.9 |
| texture | Boomer@250 | 96.47% | 223.4 |
| texture | Boomer@50 | 90.96% | 46.4 |
| texture | Boomer@500 | 97.38% | 430.4 |
| texture | ENDER@10 | 56.25% | 9.4 |
| texture | ENDER@100 | 87.65% | 88.1 |
| texture | ENDER@25 | 79.51% | 22.9 |
| texture | ENDER@250 | 90.71% | 221.6 |
| texture | ENDER@50 | 84.44% | 45.0 |
| texture | ENDER@500 | 93.69% | 452.2 |
| texture | Slipper@10 | 93.53% | 60.5 |
| texture | Slipper@100 | 97.55% | 606.5 |
| texture | Slipper@25 | 96.15% | 158.6 |
| texture | Slipper@5 | 87.93% | 26.5 |
| texture | Slipper@50 | 96.98% | 315.9 |
| tic-tac-toe | AdaBoost:PFoil (defaults vote)@1 | 99.06% | 23.2 |
| tic-tac-toe | AdaBoost:PFoil (defaults vote)@10 | 98.64% | 237.0 |
| tic-tac-toe | AdaBoost:PFoil (defaults vote)@25 | 98.85% | 611.1 |
| tic-tac-toe | AdaBoost:PFoil (defaults vote)@5 | 98.75% | 118.5 |
| tic-tac-toe | AdaBoost:PFoil@1 | 99.06% | 23.2 |
| tic-tac-toe | AdaBoost:PFoil@10 | 99.48% | 237.0 |
| tic-tac-toe | AdaBoost:PFoil@25 | 99.79% | 611.1 |
| tic-tac-toe | AdaBoost:PFoil@5 | 99.48% | 118.5 |
| tic-tac-toe | AdaBoost:PFossil (defaults vote)@1 | 97.71% | 14.7 |
| tic-tac-toe | AdaBoost:PFossil (defaults vote)@10 | 98.85% | 187.2 |
| tic-tac-toe | AdaBoost:PFossil (defaults vote)@25 | 98.54% | 588.3 |
| tic-tac-toe | AdaBoost:PFossil (defaults vote)@5 | 97.50% | 75.4 |
| tic-tac-toe | AdaBoost:PFossil@1 | 97.71% | 14.7 |
| tic-tac-toe | AdaBoost:PFossil@10 | 99.06% | 187.2 |
| tic-tac-toe | AdaBoost:PFossil@25 | 98.85% | 588.3 |
| tic-tac-toe | AdaBoost:PFossil@5 | 97.92% | 75.4 |
| tic-tac-toe | AdaBoost:Pypper (defaults vote)@1 | 98.33% | 16.6 |
| tic-tac-toe | AdaBoost:Pypper (defaults vote)@10 | 98.75% | 152.0 |
| tic-tac-toe | AdaBoost:Pypper (defaults vote)@25 | 99.27% | 377.4 |
| tic-tac-toe | AdaBoost:Pypper (defaults vote)@5 | 98.43% | 80.4 |
| tic-tac-toe | AdaBoost:Pypper@1 | 98.33% | 16.6 |
| tic-tac-toe | AdaBoost:Pypper@10 | 99.17% | 152.0 |
| tic-tac-toe | AdaBoost:Pypper@25 | 99.79% | 377.4 |
| tic-tac-toe | AdaBoost:Pypper@5 | 98.85% | 80.4 |
| tic-tac-toe | Boomer@10 | 79.12% | 8.0 |
| tic-tac-toe | Boomer@100 | 98.44% | 61.7 |
| tic-tac-toe | Boomer@25 | 93.31% | 18.2 |
| tic-tac-toe | Boomer@250 | 99.48% | 117.7 |
| tic-tac-toe | Boomer@50 | 98.33% | 33.0 |
| tic-tac-toe | Boomer@500 | 100.00% | 183.7 |
| tic-tac-toe | ENDER@10 | 65.34% | 7.9 |
| tic-tac-toe | ENDER@100 | 77.04% | 82.3 |
| tic-tac-toe | ENDER@25 | 71.30% | 19.9 |
| tic-tac-toe | ENDER@250 | 82.67% | 207.5 |
| tic-tac-toe | ENDER@50 | 73.80% | 41.0 |
| tic-tac-toe | ENDER@500 | 90.29% | 405.9 |
| tic-tac-toe | Slipper@10 | 97.71% | 8.0 |
| tic-tac-toe | Slipper@100 | 98.54% | 58.1 |
| tic-tac-toe | Slipper@25 | 98.44% | 16.9 |
| tic-tac-toe | Slipper@5 | 83.61% | 4.0 |
| tic-tac-toe | Slipper@50 | 97.71% | 30.1 |
| vehicle | AdaBoost:PFoil (defaults vote)@1 | 71.87% | 87.8 |
| vehicle | AdaBoost:PFoil (defaults vote)@10 | 74.59% | 792.6 |
| vehicle | AdaBoost:PFoil (defaults vote)@25 | 75.55% | 1897.4 |
| vehicle | AdaBoost:PFoil (defaults vote)@5 | 74.60% | 404.4 |
| vehicle | AdaBoost:PFoil@1 | 71.87% | 87.8 |
| vehicle | AdaBoost:PFoil@10 | 74.59% | 792.6 |
| vehicle | AdaBoost:PFoil@25 | 75.43% | 1897.4 |
| vehicle | AdaBoost:PFoil@5 | 74.71% | 404.4 |
| vehicle | AdaBoost:PFossil (defaults vote)@1 | 71.64% | 26.1 |
| vehicle | AdaBoost:PFossil (defaults vote)@10 | 71.40% | 216.8 |
| vehicle | AdaBoost:PFossil (defaults vote)@25 | 70.93% | 537.6 |
| vehicle | AdaBoost:PFossil (defaults vote)@5 | 70.81% | 110.9 |
| vehicle | AdaBoost:PFossil@1 | 71.64% | 26.1 |
| vehicle | AdaBoost:PFossil@10 | 75.54% | 216.8 |
| vehicle | AdaBoost:PFossil@25 | 76.25% | 537.6 |
| vehicle | AdaBoost:PFossil@5 | 75.19% | 110.9 |
| vehicle | AdaBoost:Pypper (defaults vote)@1 | 63.95% | 17.4 |
| vehicle | AdaBoost:Pypper (defaults vote)@10 | 66.55% | 136.1 |
| vehicle | AdaBoost:Pypper (defaults vote)@25 | 70.23% | 321.4 |
| vehicle | AdaBoost:Pypper (defaults vote)@5 | 66.20% | 72.2 |
| vehicle | AdaBoost:Pypper@1 | 63.95% | 17.4 |
| vehicle | AdaBoost:Pypper@10 | 71.75% | 136.1 |
| vehicle | AdaBoost:Pypper@25 | 74.48% | 321.4 |
| vehicle | AdaBoost:Pypper@5 | 72.34% | 72.2 |
| vehicle | Boomer@10 | 65.62% | 10.0 |
| vehicle | Boomer@100 | 76.02% | 91.9 |
| vehicle | Boomer@25 | 70.11% | 24.5 |
| vehicle | Boomer@250 | 76.37% | 217.9 |
| vehicle | Boomer@50 | 74.72% | 47.1 |
| vehicle | Boomer@500 | 76.61% | 401.4 |
| vehicle | ENDER@10 | 61.46% | 10.0 |
| vehicle | ENDER@100 | 70.69% | 99.6 |
| vehicle | ENDER@25 | 67.86% | 24.9 |
| vehicle | ENDER@250 | 73.89% | 247.6 |
| vehicle | ENDER@50 | 69.27% | 49.8 |
| vehicle | ENDER@500 | 74.72% | 495.8 |
| vehicle | Slipper@10 | 71.28% | 24.2 |
| vehicle | Slipper@100 | 73.05% | 209.5 |
| vehicle | Slipper@25 | 73.65% | 61.9 |
| vehicle | Slipper@5 | 67.37% | 12.0 |
| vehicle | Slipper@50 | 73.29% | 115.2 |
| vote | AdaBoost:PFoil (defaults vote)@1 | 94.71% | 23.3 |
| vote | AdaBoost:PFoil (defaults vote)@10 | 95.18% | 173.3 |
| vote | AdaBoost:PFoil (defaults vote)@25 | 94.72% | 436.1 |
| vote | AdaBoost:PFoil (defaults vote)@5 | 94.95% | 91.9 |
| vote | AdaBoost:PFoil@1 | 94.71% | 23.3 |
| vote | AdaBoost:PFoil@10 | 95.41% | 173.3 |
| vote | AdaBoost:PFoil@25 | 94.95% | 436.1 |
| vote | AdaBoost:PFoil@5 | 95.42% | 91.9 |
| vote | AdaBoost:PFossil (defaults vote)@1 | 95.18% | 10.2 |
| vote | AdaBoost:PFossil (defaults vote)@10 | 95.42% | 96.1 |
| vote | AdaBoost:PFossil (defaults vote)@25 | 94.95% | 252.1 |
| vote | AdaBoost:PFossil (defaults vote)@5 | 95.18% | 48.8 |
| vote | AdaBoost:PFossil@1 | 95.18% | 10.2 |
| vote | AdaBoost:PFossil@10 | 95.88% | 96.1 |
| vote | AdaBoost:PFossil@25 | 95.18% | 252.1 |
| vote | AdaBoost:PFossil@5 | 95.41% | 48.8 |
| vote | AdaBoost:Pypper (defaults vote)@1 | 96.09% | 4.8 |
| vote | AdaBoost:Pypper (defaults vote)@10 | 95.64% | 50.8 |
| vote | AdaBoost:Pypper (defaults vote)@25 | 95.87% | 121.9 |
| vote | AdaBoost:Pypper (defaults vote)@5 | 95.87% | 25.4 |
| vote | AdaBoost:Pypper@1 | 96.09% | 4.8 |
| vote | AdaBoost:Pypper@10 | 95.64% | 50.8 |
| vote | AdaBoost:Pypper@25 | 95.88% | 121.9 |
| vote | AdaBoost:Pypper@5 | 96.10% | 25.4 |
| vote | Boomer@10 | 95.65% | 5.1 |
| vote | Boomer@100 | 95.87% | 45.6 |
| vote | Boomer@25 | 95.87% | 13.1 |
| vote | Boomer@250 | 95.86% | 74.8 |
| vote | Boomer@50 | 95.64% | 26.4 |
| vote | Boomer@500 | 95.86% | 92.5 |
| vote | ENDER@10 | 95.18% | 3.7 |
| vote | ENDER@100 | 95.42% | 36.9 |
| vote | ENDER@25 | 95.42% | 8.7 |
| vote | ENDER@250 | 96.33% | 92.8 |
| vote | ENDER@50 | 95.42% | 16.6 |
| vote | ENDER@500 | 95.87% | 169.9 |
| vote | Slipper@10 | 95.43% | 5.2 |
| vote | Slipper@100 | 94.03% | 22.9 |
| vote | Slipper@25 | 94.50% | 11.5 |
| vote | Slipper@5 | 95.42% | 2.9 |
| vote | Slipper@50 | 94.73% | 17.0 |
| vowel | AdaBoost:PFoil (defaults vote)@1 | 81.82% | 115.8 |
| vowel | AdaBoost:PFoil (defaults vote)@10 | 87.68% | 962.8 |
| vowel | AdaBoost:PFoil (defaults vote)@25 | 90.91% | 2360.8 |
| vowel | AdaBoost:PFoil (defaults vote)@5 | 85.96% | 483.6 |
| vowel | AdaBoost:PFoil@1 | 81.82% | 115.8 |
| vowel | AdaBoost:PFoil@10 | 87.78% | 962.8 |
| vowel | AdaBoost:PFoil@25 | 90.91% | 2360.8 |
| vowel | AdaBoost:PFoil@5 | 86.26% | 483.6 |
| vowel | AdaBoost:PFossil (defaults vote)@1 | 77.27% | 94.9 |
| vowel | AdaBoost:PFossil (defaults vote)@10 | 79.49% | 797.6 |
| vowel | AdaBoost:PFossil (defaults vote)@25 | 80.51% | 1974.5 |
| vowel | AdaBoost:PFossil (defaults vote)@5 | 78.28% | 411.9 |
| vowel | AdaBoost:PFossil@1 | 77.27% | 94.9 |
| vowel | AdaBoost:PFossil@10 | 90.81% | 797.6 |
| vowel | AdaBoost:PFossil@25 | 91.41% | 1974.5 |
| vowel | AdaBoost:PFossil@5 | 87.68% | 411.9 |
| vowel | AdaBoost:Pypper (defaults vote)@1 | 73.84% | 68.9 |
| vowel | AdaBoost:Pypper (defaults vote)@10 | 65.56% | 390.3 |
| vowel | AdaBoost:Pypper (defaults vote)@25 | 66.57% | 925.2 |
| vowel | AdaBoost:Pypper (defaults vote)@5 | 64.55% | 213.6 |
| vowel | AdaBoost:Pypper@1 | 73.84% | 68.9 |
| vowel | AdaBoost:Pypper@10 | 84.24% | 390.3 |
| vowel | AdaBoost:Pypper@25 | 83.43% | 925.2 |
| vowel | AdaBoost:Pypper@5 | 83.64% | 213.6 |
| vowel | Boomer@10 | 46.06% | 10.0 |
| vowel | Boomer@100 | 79.49% | 93.6 |
| vowel | Boomer@25 | 61.92% | 25.0 |
| vowel | Boomer@250 | 87.47% | 217.2 |
| vowel | Boomer@50 | 70.10% | 48.4 |
| vowel | Boomer@500 | 89.70% | 393.0 |
| vowel | ENDER@10 | 35.66% | 10.0 |
| vowel | ENDER@100 | 62.73% | 99.4 |
| vowel | ENDER@25 | 49.49% | 25.0 |
| vowel | ENDER@250 | 70.91% | 247.5 |
| vowel | ENDER@50 | 55.45% | 49.8 |
| vowel | ENDER@500 | 78.89% | 495.7 |
| vowel | Slipper@10 | 75.76% | 69.3 |
| vowel | Slipper@100 | 92.02% | 613.5 |
| vowel | Slipper@25 | 87.37% | 175.9 |
| vowel | Slipper@5 | 65.86% | 32.0 |
| vowel | Slipper@50 | 89.29% | 341.1 |
| wdbc | AdaBoost:PFoil (defaults vote)@1 | 94.38% | 15.4 |
| wdbc | AdaBoost:PFoil (defaults vote)@10 | 95.78% | 135.7 |
| wdbc | AdaBoost:PFoil (defaults vote)@25 | 95.78% | 317.4 |
| wdbc | AdaBoost:PFoil (defaults vote)@5 | 95.60% | 70.5 |
| wdbc | AdaBoost:PFoil@1 | 94.38% | 15.4 |
| wdbc | AdaBoost:PFoil@10 | 95.96% | 135.7 |
| wdbc | AdaBoost:PFoil@25 | 95.96% | 317.4 |
| wdbc | AdaBoost:PFoil@5 | 95.60% | 70.5 |
| wdbc | AdaBoost:PFossil (defaults vote)@1 | 94.56% | 11.7 |
| wdbc | AdaBoost:PFossil (defaults vote)@10 | 95.43% | 168.3 |
| wdbc | AdaBoost:PFossil (defaults vote)@25 | 95.78% | 385.5 |
| wdbc | AdaBoost:PFossil (defaults vote)@5 | 95.78% | 79.7 |
| wdbc | AdaBoost:PFossil@1 | 94.56% | 11.7 |
| wdbc | AdaBoost:PFossil@10 | 95.25% | 168.3 |
| wdbc | AdaBoost:PFossil@25 | 96.48% | 385.5 |
| wdbc | AdaBoost:PFossil@5 | 95.96% | 79.7 |
| wdbc | AdaBoost:Pypper (defaults vote)@1 | 95.44% | 7.2 |
| wdbc | AdaBoost:Pypper (defaults vote)@10 | 96.84% | 63.0 |
| wdbc | AdaBoost:Pypper (defaults vote)@25 | 96.84% | 153.9 |
| wdbc | AdaBoost:Pypper (defaults vote)@5 | 95.43% | 32.6 |
| wdbc | AdaBoost:Pypper@1 | 95.44% | 7.2 |
| wdbc | AdaBoost:Pypper@10 | 95.08% | 63.0 |
| wdbc | AdaBoost:Pypper@25 | 95.95% | 153.9 |
| wdbc | AdaBoost:Pypper@5 | 95.25% | 32.6 |
| wdbc | Boomer@10 | 92.45% | 9.4 |
| wdbc | Boomer@100 | 96.30% | 65.8 |
| wdbc | Boomer@25 | 95.43% | 21.3 |
| wdbc | Boomer@250 | 96.48% | 108.0 |
| wdbc | Boomer@50 | 96.31% | 40.0 |
| wdbc | Boomer@500 | 96.83% | 134.5 |
| wdbc | ENDER@10 | 93.33% | 9.9 |
| wdbc | ENDER@100 | 95.43% | 96.6 |
| wdbc | ENDER@25 | 94.90% | 24.5 |
| wdbc | ENDER@250 | 96.31% | 239.8 |
| wdbc | ENDER@50 | 95.08% | 48.0 |
| wdbc | ENDER@500 | 96.66% | 463.4 |
| wdbc | Slipper@10 | 94.38% | 6.2 |
| wdbc | Slipper@100 | 96.48% | 52.9 |
| wdbc | Slipper@25 | 96.13% | 15.6 |
| wdbc | Slipper@5 | 93.50% | 3.0 |
| wdbc | Slipper@50 | 95.96% | 29.9 |
| wilt | AdaBoost:PFoil (defaults vote)@1 | 96.55% | 101.2 |
| wilt | AdaBoost:PFoil (defaults vote)@10 | 97.19% | 1044.1 |
| wilt | AdaBoost:PFoil (defaults vote)@25 | 97.21% | 2196.8 |
| wilt | AdaBoost:PFoil (defaults vote)@5 | 97.09% | 565.2 |
| wilt | AdaBoost:PFoil@1 | 96.55% | 101.2 |
| wilt | AdaBoost:PFoil@10 | 97.19% | 1044.1 |
| wilt | AdaBoost:PFoil@25 | 97.21% | 2196.8 |
| wilt | AdaBoost:PFoil@5 | 97.09% | 565.2 |
| wilt | AdaBoost:PFossil (defaults vote)@1 | 97.02% | 1.0 |
| wilt | AdaBoost:PFossil (defaults vote)@10 | 97.07% | 35.6 |
| wilt | AdaBoost:PFossil (defaults vote)@25 | 97.21% | 94.9 |
| wilt | AdaBoost:PFossil (defaults vote)@5 | 97.07% | 19.1 |
| wilt | AdaBoost:PFossil@1 | 97.02% | 1.0 |
| wilt | AdaBoost:PFossil@10 | 70.57% | 35.6 |
| wilt | AdaBoost:PFossil@25 | 71.75% | 94.9 |
| wilt | AdaBoost:PFossil@5 | 71.32% | 19.1 |
| wilt | AdaBoost:Pypper (defaults vote)@1 | 97.36% | 6.5 |
| wilt | AdaBoost:Pypper (defaults vote)@10 | 97.21% | 66.1 |
| wilt | AdaBoost:Pypper (defaults vote)@25 | 97.31% | 143.5 |
| wilt | AdaBoost:Pypper (defaults vote)@5 | 97.25% | 41.2 |
| wilt | AdaBoost:Pypper@1 | 97.36% | 6.5 |
| wilt | AdaBoost:Pypper@10 | 96.57% | 66.1 |
| wilt | AdaBoost:Pypper@25 | 96.59% | 143.5 |
| wilt | AdaBoost:Pypper@5 | 97.21% | 41.2 |
| wilt | Boomer@10 | 97.07% | 7.1 |
| wilt | Boomer@100 | 97.36% | 48.7 |
| wilt | Boomer@25 | 97.25% | 15.4 |
| wilt | Boomer@250 | 97.33% | 94.8 |
| wilt | Boomer@50 | 97.31% | 28.4 |
| wilt | Boomer@500 | 97.21% | 142.9 |
| wilt | ENDER@10 | 94.61% | 8.5 |
| wilt | ENDER@100 | 97.17% | 64.9 |
| wilt | ENDER@25 | 95.33% | 17.8 |
| wilt | ENDER@250 | 97.27% | 172.7 |
| wilt | ENDER@50 | 96.98% | 34.2 |
| wilt | ENDER@500 | 97.35% | 342.2 |
| wilt | Slipper@10 | 97.23% | 5.7 |
| wilt | Slipper@100 | 97.23% | 42.5 |
| wilt | Slipper@25 | 97.23% | 14.2 |
| wilt | Slipper@5 | 96.38% | 2.5 |
| wilt | Slipper@50 | 97.23% | 25.2 |
| wine | AdaBoost:PFoil (defaults vote)@1 | 90.98% | 8.6 |
| wine | AdaBoost:PFoil (defaults vote)@10 | 93.79% | 75.1 |
| wine | AdaBoost:PFoil (defaults vote)@25 | 96.60% | 187.6 |
| wine | AdaBoost:PFoil (defaults vote)@5 | 92.09% | 38.0 |
| wine | AdaBoost:PFoil@1 | 90.98% | 8.6 |
| wine | AdaBoost:PFoil@10 | 94.35% | 75.1 |
| wine | AdaBoost:PFoil@25 | 96.60% | 187.6 |
| wine | AdaBoost:PFoil@5 | 92.68% | 38.0 |
| wine | AdaBoost:PFossil (defaults vote)@1 | 92.75% | 9.4 |
| wine | AdaBoost:PFossil (defaults vote)@10 | 93.76% | 78.8 |
| wine | AdaBoost:PFossil (defaults vote)@25 | 96.05% | 199.0 |
| wine | AdaBoost:PFossil (defaults vote)@5 | 93.24% | 39.9 |
| wine | AdaBoost:PFossil@1 | 92.75% | 9.4 |
| wine | AdaBoost:PFossil@10 | 96.05% | 78.8 |
| wine | AdaBoost:PFossil@25 | 96.05% | 199.0 |
| wine | AdaBoost:PFossil@5 | 94.38% | 39.9 |
| wine | AdaBoost:Pypper (defaults vote)@1 | 92.09% | 5.3 |
| wine | AdaBoost:Pypper (defaults vote)@10 | 96.63% | 41.8 |
| wine | AdaBoost:Pypper (defaults vote)@25 | 96.08% | 90.4 |
| wine | AdaBoost:Pypper (defaults vote)@5 | 95.49% | 22.9 |
| wine | AdaBoost:Pypper@1 | 92.09% | 5.3 |
| wine | AdaBoost:Pypper@10 | 95.52% | 41.8 |
| wine | AdaBoost:Pypper@25 | 94.41% | 90.4 |
| wine | AdaBoost:Pypper@5 | 95.52% | 22.9 |
| wine | Boomer@10 | 95.49% | 7.8 |
| wine | Boomer@100 | 97.19% | 29.7 |
| wine | Boomer@25 | 96.11% | 13.7 |
| wine | Boomer@250 | 97.19% | 37.6 |
| wine | Boomer@50 | 97.22% | 21.7 |
| wine | Boomer@500 | 97.19% | 41.9 |
| wine | ENDER@10 | 92.09% | 8.8 |
| wine | ENDER@100 | 97.19% | 66.5 |
| wine | ENDER@25 | 94.38% | 20.1 |
| wine | ENDER@250 | 97.19% | 143.3 |
| wine | ENDER@50 | 97.22% | 35.5 |
| wine | ENDER@500 | 97.19% | 248.7 |
| wine | Slipper@10 | 97.22% | 15.6 |
| wine | Slipper@100 | 96.08% | 78.3 |
| wine | Slipper@25 | 96.67% | 32.2 |
| wine | Slipper@5 | 95.00% | 8.9 |
| wine | Slipper@50 | 97.19% | 51.7 |
| yeast | AdaBoost:PFoil (defaults vote)@1 | 57.41% | 216.0 |
| yeast | AdaBoost:PFoil (defaults vote)@10 | 52.96% | 1766.7 |
| yeast | AdaBoost:PFoil (defaults vote)@25 | 53.84% | 3064.0 |
| yeast | AdaBoost:PFoil (defaults vote)@5 | 53.97% | 1069.1 |
| yeast | AdaBoost:PFoil@1 | 57.41% | 216.0 |
| yeast | AdaBoost:PFoil@10 | 53.03% | 1766.7 |
| yeast | AdaBoost:PFoil@25 | 53.91% | 3064.0 |
| yeast | AdaBoost:PFoil@5 | 54.11% | 1069.1 |
| yeast | AdaBoost:PFossil (defaults vote)@1 | 57.48% | 31.2 |
| yeast | AdaBoost:PFossil (defaults vote)@10 | 54.51% | 350.2 |
| yeast | AdaBoost:PFossil (defaults vote)@25 | 52.22% | 882.8 |
| yeast | AdaBoost:PFossil (defaults vote)@5 | 52.36% | 158.4 |
| yeast | AdaBoost:PFossil@1 | 57.48% | 31.2 |
| yeast | AdaBoost:PFossil@10 | 57.34% | 350.2 |
| yeast | AdaBoost:PFossil@25 | 58.76% | 882.8 |
| yeast | AdaBoost:PFossil@5 | 56.40% | 158.4 |
| yeast | AdaBoost:Pypper (defaults vote)@1 | 59.43% | 18.5 |
| yeast | AdaBoost:Pypper (defaults vote)@10 | 43.34% | 195.3 |
| yeast | AdaBoost:Pypper (defaults vote)@25 | 41.51% | 479.8 |
| yeast | AdaBoost:Pypper (defaults vote)@5 | 44.49% | 94.2 |
| yeast | AdaBoost:Pypper@1 | 59.43% | 18.5 |
| yeast | AdaBoost:Pypper@10 | 53.50% | 195.3 |
| yeast | AdaBoost:Pypper@25 | 50.67% | 479.8 |
| yeast | AdaBoost:Pypper@5 | 57.75% | 94.2 |
| yeast | Boomer@10 | 55.93% | 9.9 |
| yeast | Boomer@100 | 59.24% | 91.4 |
| yeast | Boomer@25 | 58.23% | 24.7 |
| yeast | Boomer@250 | 60.24% | 216.9 |
| yeast | Boomer@50 | 58.50% | 48.1 |
| yeast | Boomer@500 | 59.84% | 420.4 |
| yeast | ENDER@10 | 34.31% | 10.0 |
| yeast | ENDER@100 | 54.72% | 98.4 |
| yeast | ENDER@25 | 44.75% | 24.9 |
| yeast | ENDER@250 | 57.56% | 246.0 |
| yeast | ENDER@50 | 54.31% | 49.5 |
| yeast | ENDER@500 | 59.44% | 491.2 |
| yeast | Slipper@10 | 59.03% | 53.6 |
| yeast | Slipper@100 | 60.24% | 421.8 |
| yeast | Slipper@25 | 60.04% | 132.9 |
| yeast | Slipper@5 | 58.02% | 24.1 |
| yeast | Slipper@50 | 59.50% | 242.7 |
| zoo | AdaBoost:PFoil (defaults vote)@1 | 96.00% | 9.5 |
| zoo | AdaBoost:PFoil (defaults vote)@10 | 94.00% | 86.1 |
| zoo | AdaBoost:PFoil (defaults vote)@25 | 95.00% | 215.5 |
| zoo | AdaBoost:PFoil (defaults vote)@5 | 94.00% | 43.9 |
| zoo | AdaBoost:PFoil@1 | 96.00% | 9.5 |
| zoo | AdaBoost:PFoil@10 | 95.00% | 86.1 |
| zoo | AdaBoost:PFoil@25 | 97.00% | 215.5 |
| zoo | AdaBoost:PFoil@5 | 96.00% | 43.9 |
| zoo | AdaBoost:PFossil (defaults vote)@1 | 95.00% | 8.9 |
| zoo | AdaBoost:PFossil (defaults vote)@10 | 94.00% | 85.4 |
| zoo | AdaBoost:PFossil (defaults vote)@25 | 95.00% | 215.1 |
| zoo | AdaBoost:PFossil (defaults vote)@5 | 94.00% | 43.0 |
| zoo | AdaBoost:PFossil@1 | 95.00% | 8.9 |
| zoo | AdaBoost:PFossil@10 | 96.00% | 85.4 |
| zoo | AdaBoost:PFossil@25 | 98.00% | 215.1 |
| zoo | AdaBoost:PFossil@5 | 96.00% | 43.0 |
| zoo | AdaBoost:Pypper (defaults vote)@1 | 90.09% | 6.1 |
| zoo | AdaBoost:Pypper (defaults vote)@10 | 91.00% | 44.4 |
| zoo | AdaBoost:Pypper (defaults vote)@25 | 91.00% | 105.8 |
| zoo | AdaBoost:Pypper (defaults vote)@5 | 91.09% | 22.5 |
| zoo | AdaBoost:Pypper@1 | 90.09% | 6.1 |
| zoo | AdaBoost:Pypper@10 | 94.00% | 44.4 |
| zoo | AdaBoost:Pypper@25 | 93.00% | 105.8 |
| zoo | AdaBoost:Pypper@5 | 94.00% | 22.5 |
| zoo | Boomer@10 | 73.27% | 5.0 |
| zoo | Boomer@100 | 97.00% | 11.3 |
| zoo | Boomer@25 | 91.09% | 6.3 |
| zoo | Boomer@250 | 97.00% | 11.9 |
| zoo | Boomer@50 | 96.00% | 9.6 |
| zoo | Boomer@500 | 97.00% | 12.1 |
| zoo | ENDER@10 | 60.36% | 5.0 |
| zoo | ENDER@100 | 93.00% | 30.0 |
| zoo | ENDER@25 | 75.27% | 10.1 |
| zoo | ENDER@250 | 95.00% | 61.1 |
| zoo | ENDER@50 | 87.09% | 17.1 |
| zoo | ENDER@500 | 96.00% | 89.0 |
| zoo | Slipper@10 | 95.00% | 20.9 |
| zoo | Slipper@100 | 95.00% | 81.3 |
| zoo | Slipper@25 | 96.00% | 38.3 |
| zoo | Slipper@5 | 94.00% | 12.6 |
| zoo | Slipper@50 | 95.00% | 56.9 |

# Part 2: Losses and criteria

`ENDER` with each loss and each impurity criterion (12 combinations: logistic / CS, logistic / GD, logistic / GB, logistic / NT, exponential / CS, exponential / GD, exponential / GB, exponential / NT, exponential / SM, sigmoid / CS, sigmoid / GD, sigmoid / GB), on the 44 two-class datasets, scored after 0, 10, 25, 50, 100, 250, 500 rules (stage 0: the default rule alone). CS: the loss change for a constant step of 0.2; GD: the gradient; GB: the gradient over the square root of the covered weight; NT (Newton): the gradient over the square root of the summed second derivative; SM: the exact reduction with the exact weight. Log-loss: the logistic loss at the model's scores, common to all; own loss: the configuration's loss relative to that of its default rule.

## Losses: summary

Per configuration, after 10, 100, 500 rules: accuracy, log-loss and own loss.

| loss | criterion | accuracy@10 | accuracy@100 | accuracy@500 | log-loss@10 | log-loss@100 | log-loss@500 | own loss@10 | own loss@100 | own loss@500 | conditions@500 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| logistic | CS | 80.74% | 85.32% | 86.62% | 0.4752 | 0.3297 | 0.2979 | 0.827 | 0.585 | 0.535 | 1635.5 |
| logistic | GD | 80.68% | 85.15% | 86.39% | 0.4765 | 0.3330 | 0.3025 | 0.830 | 0.591 | 0.544 | 1693.9 |
| logistic | GB | 81.28% | 86.10% | 87.01% | 0.4768 | 0.3342 | 0.2949 | 0.831 | 0.595 | 0.530 | 1343.1 |
| logistic | NT | 81.06% | 85.97% | 87.09% | 0.4760 | 0.3275 | 0.2921 | 0.828 | 0.580 | 0.524 | 1192.1 |
| exponential | CS | 80.97% | 85.62% | 86.77% | 0.5108 | 0.3638 | 0.3099 | 0.829 | 0.628 | 0.814 | 1533.1 |
| exponential | GD | 80.89% | 85.33% | 86.33% | 0.5142 | 0.3739 | 0.3176 | 0.835 | 0.639 | 0.782 | 1672.3 |
| exponential | GB | 81.77% | 86.32% | 87.06% | 0.5157 | 0.3732 | 0.3129 | 0.833 | 0.625 | 0.632 | 1338.3 |
| exponential | NT | 81.00% | 86.05% | 87.11% | 0.5061 | 0.3560 | 0.3013 | 0.822 | 0.621 | 0.884 | 1139.7 |
| exponential | SM | 80.25% | 85.83% | 86.89% | 0.5105 | 0.3623 | 0.3052 | 0.833 | 0.636 | 0.894 | 673.6 |
| sigmoid | CS | 68.21% | 79.81% | 84.32% | 0.6243 | 0.4777 | 0.5883 | 0.952 | 0.642 | 0.374 | 539.6 |
| sigmoid | GD | 68.21% | 79.18% | 84.35% | 0.6243 | 0.4788 | 0.5914 | 0.952 | 0.642 | 0.372 | 553.8 |
| sigmoid | GB | 68.70% | 79.68% | 84.21% | 0.6270 | 0.4609 | 0.4222 | 0.957 | 0.672 | 0.413 | 705.0 |

Conditions: shifted geometric mean.

![losses and criteria over the number of rules](rule_boosting_plots/rule_boosting_losses.png)

## Losses: ranks

Mean accuracy rank after 10 rules: exponential / GB 3.84, logistic / GB 4.51, logistic / NT 5.22, exponential / GD 5.77, exponential / CS 5.85, logistic / GD 5.91, exponential / NT 6.01, logistic / CS 6.30, exponential / SM 6.57, sigmoid / GB 9.27, sigmoid / CS 9.38, sigmoid / GD 9.38.

Mean accuracy rank after 100 rules: logistic / GB 4.05, exponential / GB 4.11, logistic / NT 4.50, exponential / NT 5.20, exponential / SM 5.67, logistic / GD 5.72, exponential / CS 5.83, logistic / CS 5.93, exponential / GD 6.35, sigmoid / CS 9.94, sigmoid / GD 10.31, sigmoid / GB 10.39.

Mean accuracy rank after 500 rules: logistic / NT 5.01, exponential / GB 5.10, exponential / NT 5.14, logistic / GB 5.43, exponential / SM 5.77, exponential / CS 5.93, logistic / CS 6.05, logistic / GD 6.75, exponential / GD 7.44, sigmoid / GD 8.31, sigmoid / CS 8.42, sigmoid / GB 8.65.

## Losses: per stage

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
| logistic | NT | 0 | 68.21% | 0.5746 | 1.000 | 0.0 | 0.0 |
| logistic | NT | 10 | 81.06% | 0.4760 | 0.828 | 8.7 | 25.3 |
| logistic | NT | 25 | 82.99% | 0.4112 | 0.720 | 20.3 | 60.4 |
| logistic | NT | 50 | 84.49% | 0.3639 | 0.641 | 38.7 | 116.8 |
| logistic | NT | 100 | 85.97% | 0.3275 | 0.580 | 74.1 | 232.7 |
| logistic | NT | 250 | 87.02% | 0.2988 | 0.533 | 174.9 | 590.0 |
| logistic | NT | 500 | 87.09% | 0.2921 | 0.524 | 332.9 | 1192.1 |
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
| exponential | NT | 0 | 68.21% | 0.5989 | 1.000 | 0.0 | 0.0 |
| exponential | NT | 10 | 81.00% | 0.5061 | 0.822 | 8.7 | 25.0 |
| exponential | NT | 25 | 83.11% | 0.4420 | 0.721 | 20.4 | 59.8 |
| exponential | NT | 50 | 84.88% | 0.3955 | 0.660 | 38.5 | 116.3 |
| exponential | NT | 100 | 86.05% | 0.3560 | 0.621 | 72.2 | 228.1 |
| exponential | NT | 250 | 86.87% | 0.3185 | 0.645 | 166.7 | 567.6 |
| exponential | NT | 500 | 87.11% | 0.3013 | 0.884 | 315.2 | 1139.7 |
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

## Losses: per dataset (mean across folds, after 500 rules)

| dataset | learner | accuracy | log-loss | conditions |
|---|---|--:|--:|--:|
| SPECT | exponential / CS | 84.62% | 0.3902 | 946.6 |
| SPECT | exponential / GB | 83.86% | 0.3990 | 1183.6 |
| SPECT | exponential / GD | 85.00% | 0.3988 | 1010.0 |
| SPECT | exponential / NT | 84.63% | 0.3882 | 633.9 |
| SPECT | exponential / SM | 84.25% | 0.3918 | 394.1 |
| SPECT | logistic / CS | 84.63% | 0.3806 | 1123.1 |
| SPECT | logistic / GB | 83.86% | 0.3811 | 1313.8 |
| SPECT | logistic / GD | 85.37% | 0.3757 | 1139.5 |
| SPECT | logistic / NT | 83.86% | 0.3927 | 916.1 |
| SPECT | sigmoid / CS | 79.42% | 1.3027 | 41.3 |
| SPECT | sigmoid / GB | 79.42% | 0.5518 | 588.2 |
| SPECT | sigmoid / GD | 79.42% | 1.2998 | 41.1 |
| Titanic | exponential / CS | 80.37% | 0.4892 | 1459.3 |
| Titanic | exponential / GB | 79.83% | 0.4922 | 1434.0 |
| Titanic | exponential / GD | 79.37% | 0.4985 | 1561.2 |
| Titanic | exponential / NT | 80.21% | 0.4864 | 1312.5 |
| Titanic | exponential / SM | 80.21% | 0.4877 | 834.1 |
| Titanic | logistic / CS | 80.14% | 0.4446 | 1552.2 |
| Titanic | logistic / GB | 79.45% | 0.4438 | 1480.6 |
| Titanic | logistic / GD | 79.60% | 0.4504 | 1532.4 |
| Titanic | logistic / NT | 79.45% | 0.4445 | 1376.9 |
| Titanic | sigmoid / CS | 79.30% | 0.7773 | 407.1 |
| Titanic | sigmoid / GB | 78.99% | 0.5754 | 652.0 |
| Titanic | sigmoid / GD | 79.30% | 0.7796 | 409.8 |
| banknote-authentication | exponential / CS | 98.76% | 0.0443 | 574.4 |
| banknote-authentication | exponential / GB | 99.13% | 0.0560 | 1045.4 |
| banknote-authentication | exponential / GD | 98.76% | 0.0547 | 568.7 |
| banknote-authentication | exponential / NT | 99.05% | 0.0360 | 419.7 |
| banknote-authentication | exponential / SM | 99.05% | 0.0358 | 336.6 |
| banknote-authentication | logistic / CS | 98.76% | 0.0360 | 578.0 |
| banknote-authentication | logistic / GB | 98.98% | 0.0444 | 974.0 |
| banknote-authentication | logistic / GD | 98.69% | 0.0414 | 574.1 |
| banknote-authentication | logistic / NT | 99.05% | 0.0322 | 461.4 |
| banknote-authentication | sigmoid / CS | 93.95% | 0.1624 | 103.2 |
| banknote-authentication | sigmoid / GB | 93.95% | 0.1938 | 122.4 |
| banknote-authentication | sigmoid / GD | 93.95% | 0.1595 | 123.3 |
| blood-transfusion-service-center | exponential / CS | 77.80% | 0.5197 | 647.6 |
| blood-transfusion-service-center | exponential / GB | 77.80% | 0.5196 | 716.7 |
| blood-transfusion-service-center | exponential / GD | 77.67% | 0.5239 | 575.5 |
| blood-transfusion-service-center | exponential / NT | 78.06% | 0.5176 | 576.6 |
| blood-transfusion-service-center | exponential / SM | 78.06% | 0.5181 | 376.3 |
| blood-transfusion-service-center | logistic / CS | 77.53% | 0.4899 | 688.7 |
| blood-transfusion-service-center | logistic / GB | 78.20% | 0.4913 | 652.8 |
| blood-transfusion-service-center | logistic / GD | 77.93% | 0.4909 | 592.1 |
| blood-transfusion-service-center | logistic / NT | 77.80% | 0.4932 | 689.7 |
| blood-transfusion-service-center | sigmoid / CS | 76.61% | 1.4788 | 87.1 |
| blood-transfusion-service-center | sigmoid / GB | 76.61% | 0.7986 | 143.7 |
| blood-transfusion-service-center | sigmoid / GD | 76.61% | 1.4993 | 82.5 |
| breast-cancer | exponential / CS | 73.09% | 0.5644 | 1880.7 |
| breast-cancer | exponential / GB | 73.74% | 0.5756 | 1023.3 |
| breast-cancer | exponential / GD | 72.03% | 0.5649 | 2288.5 |
| breast-cancer | exponential / NT | 72.02% | 0.5703 | 1097.6 |
| breast-cancer | exponential / SM | 72.02% | 0.5720 | 422.9 |
| breast-cancer | logistic / CS | 72.39% | 0.5619 | 2030.8 |
| breast-cancer | logistic / GB | 73.39% | 0.5739 | 1048.2 |
| breast-cancer | logistic / GD | 72.38% | 0.5620 | 2217.3 |
| breast-cancer | logistic / NT | 73.40% | 0.5758 | 1044.4 |
| breast-cancer | sigmoid / CS | 74.14% | 0.8201 | 1457.0 |
| breast-cancer | sigmoid / GB | 74.11% | 0.6466 | 1345.0 |
| breast-cancer | sigmoid / GD | 74.48% | 0.8275 | 1460.0 |
| breast-w | exponential / CS | 97.00% | 0.1055 | 1855.5 |
| breast-w | exponential / GB | 97.14% | 0.1238 | 1122.7 |
| breast-w | exponential / GD | 96.71% | 0.1061 | 2052.2 |
| breast-w | exponential / NT | 96.14% | 0.1085 | 1103.7 |
| breast-w | exponential / SM | 96.14% | 0.1088 | 512.2 |
| breast-w | logistic / CS | 96.85% | 0.1146 | 1957.3 |
| breast-w | logistic / GB | 97.28% | 0.1088 | 1339.2 |
| breast-w | logistic / GD | 97.00% | 0.1154 | 2115.0 |
| breast-w | logistic / NT | 96.28% | 0.1157 | 1006.6 |
| breast-w | sigmoid / CS | 97.14% | 0.1095 | 1280.6 |
| breast-w | sigmoid / GB | 97.28% | 0.1150 | 1405.4 |
| breast-w | sigmoid / GD | 97.14% | 0.1098 | 1342.1 |
| churn | exponential / CS | 92.62% | 0.2821 | 3604.6 |
| churn | exponential / GB | 93.56% | 0.2635 | 2303.9 |
| churn | exponential / GD | 90.46% | 0.3039 | 4609.7 |
| churn | exponential / NT | 93.46% | 0.2624 | 2950.9 |
| churn | exponential / SM | 93.56% | 0.2586 | 2112.8 |
| churn | logistic / CS | 93.04% | 0.2115 | 3644.7 |
| churn | logistic / GB | 93.88% | 0.1918 | 1923.7 |
| churn | logistic / GD | 91.96% | 0.2288 | 4313.5 |
| churn | logistic / NT | 93.68% | 0.1946 | 2372.1 |
| churn | sigmoid / CS | 88.08% | 0.5259 | 2083.2 |
| churn | sigmoid / GB | 87.82% | 0.3442 | 1882.9 |
| churn | sigmoid / GD | 88.10% | 0.5242 | 2154.9 |
| climate-model-simulation-crashes | exponential / CS | 93.15% | 0.1773 | 1854.4 |
| climate-model-simulation-crashes | exponential / GB | 93.70% | 0.1847 | 839.5 |
| climate-model-simulation-crashes | exponential / GD | 92.41% | 0.1821 | 2147.6 |
| climate-model-simulation-crashes | exponential / NT | 94.07% | 0.1681 | 1102.0 |
| climate-model-simulation-crashes | exponential / SM | 94.26% | 0.1677 | 612.9 |
| climate-model-simulation-crashes | logistic / CS | 92.96% | 0.1952 | 2033.2 |
| climate-model-simulation-crashes | logistic / GB | 93.15% | 0.1877 | 882.0 |
| climate-model-simulation-crashes | logistic / GD | 92.59% | 0.1993 | 2214.6 |
| climate-model-simulation-crashes | logistic / NT | 94.63% | 0.1778 | 1127.8 |
| climate-model-simulation-crashes | sigmoid / CS | 91.48% | 0.6590 | 850.7 |
| climate-model-simulation-crashes | sigmoid / GB | 91.30% | 0.3572 | 752.1 |
| climate-model-simulation-crashes | sigmoid / GD | 91.48% | 0.6712 | 836.3 |
| colic | exponential / CS | 84.80% | 0.4104 | 1396.0 |
| colic | exponential / GB | 84.79% | 0.4069 | 950.3 |
| colic | exponential / GD | 85.08% | 0.4139 | 1397.9 |
| colic | exponential / NT | 84.26% | 0.4106 | 1030.4 |
| colic | exponential / SM | 83.44% | 0.4153 | 451.5 |
| colic | logistic / CS | 84.80% | 0.3965 | 1432.1 |
| colic | logistic / GB | 84.52% | 0.3861 | 1022.6 |
| colic | logistic / GD | 85.35% | 0.3990 | 1395.4 |
| colic | logistic / NT | 84.51% | 0.4039 | 1011.6 |
| colic | sigmoid / CS | 85.08% | 0.4652 | 653.3 |
| colic | sigmoid / GB | 85.88% | 0.4018 | 804.6 |
| colic | sigmoid / GD | 85.62% | 0.4687 | 654.2 |
| compas-two-years | exponential / CS | 68.11% | 0.6234 | 1601.7 |
| compas-two-years | exponential / GB | 68.17% | 0.6229 | 1650.0 |
| compas-two-years | exponential / GD | 68.07% | 0.6260 | 2419.1 |
| compas-two-years | exponential / NT | 68.28% | 0.6219 | 1520.8 |
| compas-two-years | exponential / SM | 68.36% | 0.6238 | 955.7 |
| compas-two-years | logistic / CS | 67.96% | 0.6051 | 1975.6 |
| compas-two-years | logistic / GB | 68.07% | 0.6058 | 1769.7 |
| compas-two-years | logistic / GD | 68.07% | 0.6075 | 2426.9 |
| compas-two-years | logistic / NT | 68.11% | 0.6058 | 1635.5 |
| compas-two-years | sigmoid / CS | 67.11% | 0.9385 | 1496.5 |
| compas-two-years | sigmoid / GB | 67.24% | 0.7395 | 1536.0 |
| compas-two-years | sigmoid / GD | 67.28% | 0.9489 | 1522.7 |
| credit-approval | exponential / CS | 86.67% | 0.3451 | 2555.4 |
| credit-approval | exponential / GB | 86.09% | 0.3630 | 1573.3 |
| credit-approval | exponential / GD | 86.52% | 0.3531 | 2857.3 |
| credit-approval | exponential / NT | 86.67% | 0.3407 | 1699.8 |
| credit-approval | exponential / SM | 86.81% | 0.3430 | 878.5 |
| credit-approval | logistic / CS | 86.81% | 0.3201 | 2619.9 |
| credit-approval | logistic / GB | 85.65% | 0.3278 | 1613.6 |
| credit-approval | logistic / GD | 86.96% | 0.3200 | 2777.7 |
| credit-approval | logistic / NT | 86.38% | 0.3191 | 1572.0 |
| credit-approval | sigmoid / CS | 85.80% | 0.4131 | 1407.3 |
| credit-approval | sigmoid / GB | 85.94% | 0.3475 | 1450.6 |
| credit-approval | sigmoid / GD | 85.80% | 0.4166 | 1367.3 |
| credit-g | exponential / CS | 76.00% | 0.5020 | 3029.7 |
| credit-g | exponential / GB | 76.40% | 0.5075 | 2137.1 |
| credit-g | exponential / GD | 76.70% | 0.5018 | 3680.2 |
| credit-g | exponential / NT | 75.80% | 0.5003 | 1904.0 |
| credit-g | exponential / SM | 75.80% | 0.5132 | 952.3 |
| credit-g | logistic / CS | 76.00% | 0.4839 | 3348.2 |
| credit-g | logistic / GB | 75.10% | 0.4834 | 2186.0 |
| credit-g | logistic / GD | 76.50% | 0.4823 | 3651.6 |
| credit-g | logistic / NT | 75.90% | 0.4830 | 1969.0 |
| credit-g | sigmoid / CS | 74.50% | 0.6126 | 3025.7 |
| credit-g | sigmoid / GB | 71.60% | 0.5763 | 2325.1 |
| credit-g | sigmoid / GD | 74.70% | 0.6188 | 3060.4 |
| cylinder-bands | exponential / CS | 80.74% | 0.4363 | 3750.0 |
| cylinder-bands | exponential / GB | 81.48% | 0.4783 | 1872.7 |
| cylinder-bands | exponential / GD | 80.19% | 0.4298 | 5128.7 |
| cylinder-bands | exponential / NT | 79.07% | 0.4588 | 1672.5 |
| cylinder-bands | exponential / SM | 77.96% | 0.4921 | 527.9 |
| cylinder-bands | logistic / CS | 80.19% | 0.4014 | 4295.7 |
| cylinder-bands | logistic / GB | 81.67% | 0.4277 | 1983.1 |
| cylinder-bands | logistic / GD | 80.56% | 0.3986 | 5175.1 |
| cylinder-bands | logistic / NT | 80.00% | 0.4185 | 1613.4 |
| cylinder-bands | sigmoid / CS | 77.41% | 0.4643 | 4626.7 |
| cylinder-bands | sigmoid / GB | 74.07% | 0.5299 | 1548.9 |
| cylinder-bands | sigmoid / GD | 77.04% | 0.4638 | 4891.7 |
| diabetes | exponential / CS | 74.48% | 0.4952 | 1664.8 |
| diabetes | exponential / GB | 75.13% | 0.5000 | 1626.7 |
| diabetes | exponential / GD | 75.26% | 0.5019 | 1865.7 |
| diabetes | exponential / NT | 74.61% | 0.4918 | 1235.9 |
| diabetes | exponential / SM | 74.87% | 0.4941 | 772.0 |
| diabetes | logistic / CS | 74.74% | 0.4871 | 1826.5 |
| diabetes | logistic / GB | 73.96% | 0.4880 | 1669.9 |
| diabetes | logistic / GD | 75.13% | 0.4881 | 1878.3 |
| diabetes | logistic / NT | 74.87% | 0.4919 | 1404.6 |
| diabetes | sigmoid / CS | 75.65% | 0.6855 | 1169.8 |
| diabetes | sigmoid / GB | 74.88% | 0.5683 | 1202.9 |
| diabetes | sigmoid / GD | 76.04% | 0.6881 | 1160.7 |
| dresses-sales | exponential / CS | 63.20% | 0.6603 | 2828.7 |
| dresses-sales | exponential / GB | 62.80% | 0.6584 | 1238.4 |
| dresses-sales | exponential / GD | 61.00% | 0.6608 | 3762.0 |
| dresses-sales | exponential / NT | 63.20% | 0.6575 | 1339.8 |
| dresses-sales | exponential / SM | 62.40% | 0.6624 | 373.1 |
| dresses-sales | logistic / CS | 62.20% | 0.6791 | 3310.7 |
| dresses-sales | logistic / GB | 63.40% | 0.6705 | 1297.5 |
| dresses-sales | logistic / GD | 60.80% | 0.6770 | 3760.0 |
| dresses-sales | logistic / NT | 63.20% | 0.6717 | 1252.4 |
| dresses-sales | sigmoid / CS | 63.40% | 0.8340 | 3413.4 |
| dresses-sales | sigmoid / GB | 63.20% | 0.7228 | 1807.8 |
| dresses-sales | sigmoid / GD | 63.40% | 0.8366 | 3507.5 |
| heart-c | exponential / CS | 81.90% | 0.4126 | 1652.9 |
| heart-c | exponential / GB | 83.54% | 0.4238 | 1423.6 |
| heart-c | exponential / GD | 81.57% | 0.4191 | 1739.9 |
| heart-c | exponential / NT | 82.56% | 0.4117 | 1161.7 |
| heart-c | exponential / SM | 82.86% | 0.4134 | 591.2 |
| heart-c | logistic / CS | 82.87% | 0.4173 | 1714.3 |
| heart-c | logistic / GB | 82.54% | 0.4110 | 1476.3 |
| heart-c | logistic / GD | 83.19% | 0.4140 | 1747.0 |
| heart-c | logistic / NT | 81.89% | 0.4204 | 1173.1 |
| heart-c | sigmoid / CS | 83.53% | 0.4036 | 1151.7 |
| heart-c | sigmoid / GB | 84.49% | 0.3864 | 1276.9 |
| heart-c | sigmoid / GD | 82.87% | 0.4053 | 1154.8 |
| heart-h | exponential / CS | 80.60% | 0.4292 | 1448.9 |
| heart-h | exponential / GB | 80.95% | 0.4199 | 1003.9 |
| heart-h | exponential / GD | 80.93% | 0.4347 | 1606.9 |
| heart-h | exponential / NT | 81.59% | 0.4147 | 976.9 |
| heart-h | exponential / SM | 81.60% | 0.4003 | 504.7 |
| heart-h | logistic / CS | 81.28% | 0.4344 | 1541.0 |
| heart-h | logistic / GB | 80.95% | 0.4152 | 1046.4 |
| heart-h | logistic / GD | 79.59% | 0.4360 | 1626.1 |
| heart-h | logistic / NT | 81.62% | 0.4096 | 971.0 |
| heart-h | sigmoid / CS | 80.61% | 0.5354 | 934.9 |
| heart-h | sigmoid / GB | 80.95% | 0.4410 | 1067.1 |
| heart-h | sigmoid / GD | 80.61% | 0.5392 | 947.9 |
| heart-statlog | exponential / CS | 81.11% | 0.4212 | 1608.7 |
| heart-statlog | exponential / GB | 81.11% | 0.4359 | 1388.0 |
| heart-statlog | exponential / GD | 81.48% | 0.4265 | 1696.7 |
| heart-statlog | exponential / NT | 80.00% | 0.4101 | 1136.0 |
| heart-statlog | exponential / SM | 81.48% | 0.4160 | 563.4 |
| heart-statlog | logistic / CS | 81.48% | 0.4192 | 1652.2 |
| heart-statlog | logistic / GB | 82.22% | 0.4158 | 1431.4 |
| heart-statlog | logistic / GD | 81.48% | 0.4254 | 1700.5 |
| heart-statlog | logistic / NT | 81.48% | 0.4293 | 1148.9 |
| heart-statlog | sigmoid / CS | 84.07% | 0.4040 | 1186.3 |
| heart-statlog | sigmoid / GB | 84.44% | 0.3925 | 1227.4 |
| heart-statlog | sigmoid / GD | 84.81% | 0.4035 | 1199.7 |
| heloc | exponential / CS | 71.87% | 0.5746 | 3538.5 |
| heloc | exponential / GB | 72.12% | 0.5761 | 4184.5 |
| heloc | exponential / GD | 72.29% | 0.5772 | 4872.6 |
| heloc | exponential / NT | 72.07% | 0.5747 | 3796.3 |
| heloc | exponential / SM | 71.77% | 0.5786 | 2651.5 |
| heloc | logistic / CS | 72.35% | 0.5473 | 4288.6 |
| heloc | logistic / GB | 72.16% | 0.5493 | 4222.2 |
| heloc | logistic / GD | 72.23% | 0.5489 | 4796.7 |
| heloc | logistic / NT | 72.02% | 0.5493 | 4081.7 |
| heloc | sigmoid / CS | 70.81% | 0.9632 | 3416.5 |
| heloc | sigmoid / GB | 70.75% | 0.7247 | 4005.3 |
| heloc | sigmoid / GD | 70.81% | 0.9660 | 3469.6 |
| hepatitis | exponential / CS | 80.88% | 0.4130 | 934.6 |
| hepatitis | exponential / GB | 81.54% | 0.3971 | 613.2 |
| hepatitis | exponential / GD | 80.83% | 0.4096 | 1008.7 |
| hepatitis | exponential / NT | 82.79% | 0.4092 | 604.3 |
| hepatitis | exponential / SM | 82.79% | 0.3983 | 262.9 |
| hepatitis | logistic / CS | 79.54% | 0.4624 | 989.6 |
| hepatitis | logistic / GB | 81.50% | 0.4183 | 637.4 |
| hepatitis | logistic / GD | 79.54% | 0.4663 | 1020.7 |
| hepatitis | logistic / NT | 82.79% | 0.4562 | 588.6 |
| hepatitis | sigmoid / CS | 82.00% | 0.4526 | 667.6 |
| hepatitis | sigmoid / GB | 85.21% | 0.3796 | 466.8 |
| hepatitis | sigmoid / GD | 81.38% | 0.4588 | 680.5 |
| ilpd | exponential / CS | 71.02% | 0.5292 | 1868.8 |
| ilpd | exponential / GB | 71.70% | 0.5347 | 1474.6 |
| ilpd | exponential / GD | 70.32% | 0.5345 | 2266.9 |
| ilpd | exponential / NT | 70.85% | 0.5236 | 1167.5 |
| ilpd | exponential / SM | 71.71% | 0.5201 | 556.7 |
| ilpd | logistic / CS | 69.98% | 0.5375 | 2129.3 |
| ilpd | logistic / GB | 72.55% | 0.5301 | 1486.4 |
| ilpd | logistic / GD | 69.99% | 0.5347 | 2286.2 |
| ilpd | logistic / NT | 71.87% | 0.5280 | 1389.9 |
| ilpd | sigmoid / CS | 71.01% | 0.8226 | 1660.2 |
| ilpd | sigmoid / GB | 70.84% | 0.6720 | 1176.0 |
| ilpd | sigmoid / GD | 71.18% | 0.8357 | 1650.3 |
| ionosphere | exponential / CS | 93.73% | 0.1717 | 1503.6 |
| ionosphere | exponential / GB | 93.44% | 0.1834 | 1310.9 |
| ionosphere | exponential / GD | 94.87% | 0.1715 | 1563.5 |
| ionosphere | exponential / NT | 93.73% | 0.1661 | 1164.6 |
| ionosphere | exponential / SM | 94.29% | 0.1719 | 764.5 |
| ionosphere | logistic / CS | 94.29% | 0.1741 | 1518.9 |
| ionosphere | logistic / GB | 92.87% | 0.1751 | 1310.7 |
| ionosphere | logistic / GD | 94.30% | 0.1754 | 1573.1 |
| ionosphere | logistic / NT | 93.72% | 0.1704 | 1070.8 |
| ionosphere | sigmoid / CS | 92.87% | 0.2213 | 1020.6 |
| ionosphere | sigmoid / GB | 92.29% | 0.2321 | 886.5 |
| ionosphere | sigmoid / GD | 93.15% | 0.2178 | 1064.9 |
| kc1 | exponential / CS | 85.92% | 0.3922 | 1614.6 |
| kc1 | exponential / GB | 85.73% | 0.3888 | 1627.4 |
| kc1 | exponential / GD | 85.49% | 0.3967 | 1990.3 |
| kc1 | exponential / NT | 85.54% | 0.3911 | 1210.5 |
| kc1 | exponential / SM | 85.44% | 0.3928 | 783.6 |
| kc1 | logistic / CS | 85.92% | 0.3453 | 2098.9 |
| kc1 | logistic / GB | 85.87% | 0.3463 | 1645.5 |
| kc1 | logistic / GD | 85.73% | 0.3475 | 2164.9 |
| kc1 | logistic / NT | 85.73% | 0.3450 | 1553.7 |
| kc1 | sigmoid / CS | 85.63% | 0.8044 | 1260.9 |
| kc1 | sigmoid / GB | 85.54% | 0.4788 | 1132.0 |
| kc1 | sigmoid / GD | 85.49% | 0.8115 | 1270.6 |
| kc2 | exponential / CS | 84.84% | 0.4095 | 1238.2 |
| kc2 | exponential / GB | 84.45% | 0.4095 | 1003.7 |
| kc2 | exponential / GD | 84.45% | 0.4104 | 1424.1 |
| kc2 | exponential / NT | 84.07% | 0.4094 | 846.5 |
| kc2 | exponential / SM | 83.11% | 0.4129 | 481.5 |
| kc2 | logistic / CS | 84.26% | 0.3808 | 1495.5 |
| kc2 | logistic / GB | 84.26% | 0.3894 | 1097.3 |
| kc2 | logistic / GD | 84.26% | 0.3794 | 1560.8 |
| kc2 | logistic / NT | 83.68% | 0.3881 | 941.5 |
| kc2 | sigmoid / CS | 84.46% | 0.6077 | 1057.6 |
| kc2 | sigmoid / GB | 84.84% | 0.4201 | 957.2 |
| kc2 | sigmoid / GD | 84.46% | 0.6110 | 1053.2 |
| kr-vs-kp | exponential / CS | 99.09% | 0.0605 | 2034.6 |
| kr-vs-kp | exponential / GB | 99.56% | 0.0521 | 1803.7 |
| kr-vs-kp | exponential / GD | 98.69% | 0.0876 | 2305.2 |
| kr-vs-kp | exponential / NT | 99.47% | 0.0437 | 1324.2 |
| kr-vs-kp | exponential / SM | 99.53% | 0.0435 | 932.0 |
| kr-vs-kp | logistic / CS | 99.06% | 0.0500 | 1885.2 |
| kr-vs-kp | logistic / GB | 99.47% | 0.0444 | 1568.4 |
| kr-vs-kp | logistic / GD | 98.72% | 0.0659 | 2140.4 |
| kr-vs-kp | logistic / NT | 99.44% | 0.0384 | 1112.8 |
| kr-vs-kp | sigmoid / CS | 94.15% | 0.2119 | 154.1 |
| kr-vs-kp | sigmoid / GB | 94.09% | 0.2161 | 320.9 |
| kr-vs-kp | sigmoid / GD | 94.31% | 0.2057 | 186.4 |
| mofn-3-7-10 | exponential / CS | 100.00% | 0.1017 | 137.8 |
| mofn-3-7-10 | exponential / GB | 100.00% | 0.0901 | 616.0 |
| mofn-3-7-10 | exponential / GD | 100.00% | 0.1058 | 69.6 |
| mofn-3-7-10 | exponential / NT | 100.00% | 0.0679 | 313.9 |
| mofn-3-7-10 | exponential / SM | 100.00% | 0.0674 | 568.7 |
| mofn-3-7-10 | logistic / CS | 100.00% | 0.0691 | 122.3 |
| mofn-3-7-10 | logistic / GB | 100.00% | 0.0643 | 668.6 |
| mofn-3-7-10 | logistic / GD | 100.00% | 0.0712 | 73.0 |
| mofn-3-7-10 | logistic / NT | 100.00% | 0.0487 | 336.1 |
| mofn-3-7-10 | sigmoid / CS | 84.89% | 0.2032 | 74.7 |
| mofn-3-7-10 | sigmoid / GB | 83.31% | 0.2842 | 222.7 |
| mofn-3-7-10 | sigmoid / GD | 85.12% | 0.2035 | 67.2 |
| molecular-biology_promoters | exponential / CS | 93.55% | 0.1875 | 1013.3 |
| molecular-biology_promoters | exponential / GB | 93.45% | 0.2191 | 875.6 |
| molecular-biology_promoters | exponential / GD | 91.55% | 0.1953 | 1142.2 |
| molecular-biology_promoters | exponential / NT | 93.45% | 0.1885 | 630.3 |
| molecular-biology_promoters | exponential / SM | 93.45% | 0.2154 | 228.1 |
| molecular-biology_promoters | logistic / CS | 92.55% | 0.1820 | 1054.6 |
| molecular-biology_promoters | logistic / GB | 93.55% | 0.2117 | 901.6 |
| molecular-biology_promoters | logistic / GD | 91.55% | 0.1881 | 1156.2 |
| molecular-biology_promoters | logistic / NT | 94.36% | 0.1774 | 631.2 |
| molecular-biology_promoters | sigmoid / CS | 92.55% | 0.2584 | 842.8 |
| molecular-biology_promoters | sigmoid / GB | 91.64% | 0.2966 | 608.8 |
| molecular-biology_promoters | sigmoid / GD | 92.55% | 0.2597 | 906.0 |
| monks-problems-1 | exponential / CS | 100.00% | 0.0007 | 567.7 |
| monks-problems-1 | exponential / GB | 100.00% | 0.0003 | 916.2 |
| monks-problems-1 | exponential / GD | 100.00% | 0.0130 | 394.3 |
| monks-problems-1 | exponential / NT | 100.00% | 0.0001 | 695.1 |
| monks-problems-1 | exponential / SM | 100.00% | 0.0001 | 649.9 |
| monks-problems-1 | logistic / CS | 100.00% | 0.0265 | 594.1 |
| monks-problems-1 | logistic / GB | 100.00% | 0.0202 | 929.4 |
| monks-problems-1 | logistic / GD | 100.00% | 0.0571 | 431.6 |
| monks-problems-1 | logistic / NT | 100.00% | 0.0130 | 780.7 |
| monks-problems-1 | sigmoid / CS | 74.64% | 1.2570 | 23.3 |
| monks-problems-1 | sigmoid / GB | 74.64% | 0.4422 | 460.1 |
| monks-problems-1 | sigmoid / GD | 74.64% | 1.2588 | 22.2 |
| monks-problems-2 | exponential / CS | 65.73% | 0.5913 | 934.2 |
| monks-problems-2 | exponential / GB | 68.90% | 0.5673 | 1512.9 |
| monks-problems-2 | exponential / GD | 63.25% | 0.6129 | 642.0 |
| monks-problems-2 | exponential / NT | 70.23% | 0.5515 | 1405.9 |
| monks-problems-2 | exponential / SM | 68.56% | 0.5573 | 1408.4 |
| monks-problems-2 | logistic / CS | 65.40% | 0.5764 | 843.6 |
| monks-problems-2 | logistic / GB | 68.23% | 0.5494 | 1502.2 |
| monks-problems-2 | logistic / GD | 64.74% | 0.5903 | 641.7 |
| monks-problems-2 | logistic / NT | 68.72% | 0.5409 | 1486.7 |
| monks-problems-2 | sigmoid / CS | 65.72% | 2.3918 | 97.6 |
| monks-problems-2 | sigmoid / GB | 65.72% | 1.0012 | 1055.3 |
| monks-problems-2 | sigmoid / GD | 65.72% | 2.3966 | 95.7 |
| monks-problems-3 | exponential / CS | 98.74% | 0.1046 | 642.0 |
| monks-problems-3 | exponential / GB | 98.20% | 0.0810 | 734.8 |
| monks-problems-3 | exponential / GD | 98.56% | 0.1156 | 510.8 |
| monks-problems-3 | exponential / NT | 98.74% | 0.0959 | 717.1 |
| monks-problems-3 | exponential / SM | 98.56% | 0.0960 | 617.7 |
| monks-problems-3 | logistic / CS | 98.92% | 0.0738 | 653.3 |
| monks-problems-3 | logistic / GB | 97.84% | 0.0706 | 695.1 |
| monks-problems-3 | logistic / GD | 98.92% | 0.0734 | 530.7 |
| monks-problems-3 | logistic / NT | 97.84% | 0.0834 | 798.6 |
| monks-problems-3 | sigmoid / CS | 96.40% | 0.1549 | 8.2 |
| monks-problems-3 | sigmoid / GB | 96.40% | 0.1307 | 28.4 |
| monks-problems-3 | sigmoid / GD | 96.40% | 0.1538 | 11.5 |
| mushroom | exponential / CS | 100.00% | 0.0000 | 1036.8 |
| mushroom | exponential / GB | 99.98% | 0.0014 | 474.6 |
| mushroom | exponential / GD | 100.00% | 0.0000 | 1996.8 |
| mushroom | exponential / NT | 100.00% | 0.0000 | 350.7 |
| mushroom | exponential / SM | 100.00% | 0.0000 | 170.4 |
| mushroom | logistic / CS | 100.00% | 0.0001 | 816.3 |
| mushroom | logistic / GB | 100.00% | 0.0012 | 466.6 |
| mushroom | logistic / GD | 100.00% | 0.0000 | 1658.7 |
| mushroom | logistic / NT | 100.00% | 0.0004 | 440.1 |
| mushroom | sigmoid / CS | 99.38% | 0.0435 | 284.6 |
| mushroom | sigmoid / GB | 98.72% | 0.1015 | 204.3 |
| mushroom | sigmoid / GD | 99.73% | 0.0338 | 376.1 |
| ozone-level-8hr | exponential / CS | 94.08% | 0.1619 | 4309.7 |
| ozone-level-8hr | exponential / GB | 94.12% | 0.1781 | 1668.0 |
| ozone-level-8hr | exponential / GD | 93.41% | 0.1674 | 5511.0 |
| ozone-level-8hr | exponential / NT | 94.20% | 0.1616 | 2291.2 |
| ozone-level-8hr | exponential / SM | 94.04% | 0.1707 | 1174.8 |
| ozone-level-8hr | logistic / CS | 93.80% | 0.1780 | 5100.4 |
| ozone-level-8hr | logistic / GB | 94.12% | 0.1673 | 1717.1 |
| ozone-level-8hr | logistic / GD | 93.57% | 0.1845 | 5888.5 |
| ozone-level-8hr | logistic / NT | 94.28% | 0.1613 | 2308.5 |
| ozone-level-8hr | sigmoid / CS | 93.69% | 0.4457 | 1846.1 |
| ozone-level-8hr | sigmoid / GB | 93.84% | 0.2740 | 1227.6 |
| ozone-level-8hr | sigmoid / GD | 93.69% | 0.4535 | 1832.8 |
| pc1 | exponential / CS | 93.24% | 0.2208 | 1488.4 |
| pc1 | exponential / GB | 93.42% | 0.2204 | 1087.1 |
| pc1 | exponential / GD | 92.88% | 0.2311 | 1606.0 |
| pc1 | exponential / NT | 93.87% | 0.2133 | 1223.1 |
| pc1 | exponential / SM | 93.69% | 0.2148 | 873.3 |
| pc1 | logistic / CS | 93.06% | 0.1914 | 1678.2 |
| pc1 | logistic / GB | 93.24% | 0.1974 | 858.4 |
| pc1 | logistic / GD | 92.97% | 0.1977 | 1729.2 |
| pc1 | logistic / NT | 93.51% | 0.1865 | 1171.8 |
| pc1 | sigmoid / CS | 93.33% | 0.4160 | 509.3 |
| pc1 | sigmoid / GB | 93.15% | 0.2710 | 477.7 |
| pc1 | sigmoid / GD | 93.24% | 0.4233 | 507.3 |
| pc3 | exponential / CS | 89.00% | 0.2870 | 2491.0 |
| pc3 | exponential / GB | 89.63% | 0.2916 | 1665.6 |
| pc3 | exponential / GD | 89.25% | 0.2901 | 3022.6 |
| pc3 | exponential / NT | 89.89% | 0.2843 | 1475.4 |
| pc3 | exponential / SM | 89.31% | 0.2893 | 843.3 |
| pc3 | logistic / CS | 89.25% | 0.2618 | 2958.5 |
| pc3 | logistic / GB | 89.12% | 0.2662 | 1605.2 |
| pc3 | logistic / GD | 88.87% | 0.2635 | 3175.5 |
| pc3 | logistic / NT | 89.25% | 0.2596 | 1710.7 |
| pc3 | sigmoid / CS | 89.70% | 0.7513 | 1018.7 |
| pc3 | sigmoid / GB | 89.63% | 0.3922 | 865.5 |
| pc3 | sigmoid / GD | 89.70% | 0.7722 | 988.0 |
| pc4 | exponential / CS | 90.19% | 0.2037 | 2512.8 |
| pc4 | exponential / GB | 89.99% | 0.2286 | 1921.2 |
| pc4 | exponential / GD | 89.85% | 0.2127 | 3083.4 |
| pc4 | exponential / NT | 90.40% | 0.1998 | 1553.1 |
| pc4 | exponential / SM | 90.40% | 0.2073 | 844.3 |
| pc4 | logistic / CS | 89.85% | 0.1997 | 2859.9 |
| pc4 | logistic / GB | 89.85% | 0.2095 | 2127.9 |
| pc4 | logistic / GD | 89.64% | 0.2050 | 3198.0 |
| pc4 | logistic / NT | 90.33% | 0.1955 | 1777.2 |
| pc4 | sigmoid / CS | 90.05% | 0.5099 | 1025.7 |
| pc4 | sigmoid / GB | 90.05% | 0.3759 | 846.4 |
| pc4 | sigmoid / GD | 90.12% | 0.5146 | 1047.3 |
| phoneme | exponential / CS | 83.99% | 0.3841 | 1565.2 |
| phoneme | exponential / GB | 84.84% | 0.3820 | 2060.9 |
| phoneme | exponential / GD | 83.29% | 0.3999 | 1644.9 |
| phoneme | exponential / NT | 84.94% | 0.3724 | 1785.1 |
| phoneme | exponential / SM | 84.73% | 0.3698 | 1693.0 |
| phoneme | logistic / CS | 84.31% | 0.3449 | 1683.7 |
| phoneme | logistic / GB | 85.07% | 0.3407 | 2041.1 |
| phoneme | logistic / GD | 83.49% | 0.3536 | 1614.3 |
| phoneme | logistic / NT | 85.08% | 0.3336 | 1937.2 |
| phoneme | sigmoid / CS | 79.00% | 0.6392 | 833.2 |
| phoneme | sigmoid / GB | 80.92% | 0.4551 | 1124.2 |
| phoneme | sigmoid / GD | 78.96% | 0.6529 | 834.3 |
| qsar-biodeg | exponential / CS | 86.55% | 0.3260 | 3099.0 |
| qsar-biodeg | exponential / GB | 86.74% | 0.3695 | 2211.8 |
| qsar-biodeg | exponential / GD | 86.36% | 0.3289 | 3898.5 |
| qsar-biodeg | exponential / NT | 86.17% | 0.3308 | 1747.7 |
| qsar-biodeg | exponential / SM | 86.54% | 0.3518 | 701.2 |
| qsar-biodeg | logistic / CS | 86.55% | 0.3046 | 3491.5 |
| qsar-biodeg | logistic / GB | 86.92% | 0.3265 | 2363.0 |
| qsar-biodeg | logistic / GD | 86.55% | 0.3070 | 3991.4 |
| qsar-biodeg | logistic / NT | 86.17% | 0.3177 | 1748.6 |
| qsar-biodeg | sigmoid / CS | 83.70% | 0.3910 | 2763.6 |
| qsar-biodeg | sigmoid / GB | 81.52% | 0.4014 | 2037.9 |
| qsar-biodeg | sigmoid / GD | 84.08% | 0.3875 | 2860.6 |
| sick | exponential / CS | 97.85% | 0.0715 | 2795.2 |
| sick | exponential / GB | 98.25% | 0.0721 | 1912.6 |
| sick | exponential / GD | 97.85% | 0.0785 | 3100.8 |
| sick | exponential / NT | 98.04% | 0.0643 | 2062.7 |
| sick | exponential / SM | 98.04% | 0.0650 | 1262.2 |
| sick | logistic / CS | 98.06% | 0.0554 | 2773.6 |
| sick | logistic / GB | 98.33% | 0.0560 | 1658.6 |
| sick | logistic / GD | 98.04% | 0.0587 | 3088.3 |
| sick | logistic / NT | 98.25% | 0.0526 | 1716.3 |
| sick | sigmoid / CS | 93.88% | 0.6124 | 14.6 |
| sick | sigmoid / GB | 93.88% | 0.4904 | 39.2 |
| sick | sigmoid / GD | 93.88% | 0.6131 | 13.4 |
| sonar | exponential / CS | 82.69% | 0.3320 | 1786.1 |
| sonar | exponential / GB | 82.26% | 0.3865 | 1299.1 |
| sonar | exponential / GD | 84.12% | 0.3312 | 2103.2 |
| sonar | exponential / NT | 86.55% | 0.3407 | 990.4 |
| sonar | exponential / SM | 80.33% | 0.3939 | 411.8 |
| sonar | logistic / CS | 84.14% | 0.3294 | 1885.1 |
| sonar | logistic / GB | 83.69% | 0.3702 | 1355.4 |
| sonar | logistic / GD | 83.17% | 0.3427 | 2142.0 |
| sonar | logistic / NT | 84.62% | 0.3310 | 960.9 |
| sonar | sigmoid / CS | 78.90% | 0.4211 | 1718.3 |
| sonar | sigmoid / GB | 79.38% | 0.4441 | 1065.1 |
| sonar | sigmoid / GD | 78.43% | 0.4213 | 1820.3 |
| spambase | exponential / CS | 95.18% | 0.1663 | 5892.4 |
| spambase | exponential / GB | 94.78% | 0.2097 | 3755.4 |
| spambase | exponential / GD | 94.76% | 0.1726 | 8536.0 |
| spambase | exponential / NT | 95.02% | 0.1726 | 3154.2 |
| spambase | exponential / SM | 94.87% | 0.1877 | 1659.6 |
| spambase | logistic / CS | 95.31% | 0.1317 | 6721.1 |
| spambase | logistic / GB | 94.89% | 0.1596 | 4438.4 |
| spambase | logistic / GD | 95.24% | 0.1366 | 8709.7 |
| spambase | logistic / NT | 95.04% | 0.1571 | 2777.7 |
| spambase | sigmoid / CS | 93.72% | 0.1939 | 4449.6 |
| spambase | sigmoid / GB | 93.09% | 0.2240 | 3690.5 |
| spambase | sigmoid / GD | 93.85% | 0.1852 | 5221.5 |
| tic-tac-toe | exponential / CS | 95.29% | 0.3093 | 1285.0 |
| tic-tac-toe | exponential / GB | 98.96% | 0.1144 | 1841.9 |
| tic-tac-toe | exponential / GD | 87.89% | 0.3950 | 915.2 |
| tic-tac-toe | exponential / NT | 99.37% | 0.1104 | 1575.1 |
| tic-tac-toe | exponential / SM | 99.58% | 0.0764 | 1472.9 |
| tic-tac-toe | logistic / CS | 90.29% | 0.3143 | 1148.2 |
| tic-tac-toe | logistic / GB | 98.96% | 0.1390 | 1713.1 |
| tic-tac-toe | logistic / GD | 87.26% | 0.3577 | 896.3 |
| tic-tac-toe | logistic / NT | 98.96% | 0.1384 | 1502.4 |
| tic-tac-toe | sigmoid / CS | 77.04% | 0.7211 | 579.4 |
| tic-tac-toe | sigmoid / GB | 78.60% | 0.5033 | 937.3 |
| tic-tac-toe | sigmoid / GD | 76.52% | 0.7272 | 556.8 |
| vote | exponential / CS | 95.64% | 0.1053 | 417.3 |
| vote | exponential / GB | 96.09% | 0.1225 | 982.3 |
| vote | exponential / GD | 95.87% | 0.1061 | 366.9 |
| vote | exponential / NT | 95.64% | 0.1100 | 473.2 |
| vote | exponential / SM | 95.64% | 0.1145 | 423.3 |
| vote | logistic / CS | 95.87% | 0.0982 | 425.8 |
| vote | logistic / GB | 96.09% | 0.1128 | 939.2 |
| vote | logistic / GD | 95.41% | 0.0982 | 387.1 |
| vote | logistic / NT | 96.09% | 0.1087 | 682.2 |
| vote | sigmoid / CS | 95.65% | 0.1572 | 42.4 |
| vote | sigmoid / GB | 95.65% | 0.1407 | 271.4 |
| vote | sigmoid / GD | 95.65% | 0.1580 | 40.8 |
| wdbc | exponential / CS | 96.66% | 0.0929 | 1697.7 |
| wdbc | exponential / GB | 96.13% | 0.1215 | 1353.5 |
| wdbc | exponential / GD | 96.30% | 0.0947 | 1809.6 |
| wdbc | exponential / NT | 96.83% | 0.0907 | 1194.3 |
| wdbc | exponential / SM | 96.48% | 0.0940 | 630.1 |
| wdbc | logistic / CS | 96.66% | 0.0991 | 1762.2 |
| wdbc | logistic / GB | 96.13% | 0.1070 | 1380.3 |
| wdbc | logistic / GD | 96.48% | 0.0984 | 1837.4 |
| wdbc | logistic / NT | 96.66% | 0.0961 | 1172.5 |
| wdbc | sigmoid / CS | 95.25% | 0.1212 | 1115.4 |
| wdbc | sigmoid / GB | 94.91% | 0.1432 | 1005.4 |
| wdbc | sigmoid / GD | 95.08% | 0.1208 | 1155.1 |
| wilt | exponential / CS | 97.23% | 0.1299 | 1055.7 |
| wilt | exponential / GB | 97.21% | 0.1372 | 1435.6 |
| wilt | exponential / GD | 97.13% | 0.1350 | 1078.8 |
| wilt | exponential / NT | 97.29% | 0.1272 | 923.9 |
| wilt | exponential / SM | 97.23% | 0.1256 | 675.6 |
| wilt | logistic / CS | 97.35% | 0.0940 | 1197.7 |
| wilt | logistic / GB | 97.27% | 0.0982 | 1108.2 |
| wilt | logistic / GD | 97.27% | 0.0945 | 1119.0 |
| wilt | logistic / NT | 97.29% | 0.0960 | 1368.7 |
| wilt | sigmoid / CS | 94.61% | 0.5193 | 12.7 |
| wilt | sigmoid / GB | 94.61% | 0.3953 | 45.1 |
| wilt | sigmoid / GD | 94.61% | 0.5193 | 12.5 |

# Part 3: One heuristic, four strategies

On the 44 two-class datasets, each heuristic under four strategies: covering (removal), weighted covering (CN2-SD's multiplicative reweighting, gamma 0.5, until every positive is covered five times), boosting with the heuristic on gradient-weighted coverage, and boosting with the criteria of the logistic loss that equal the heuristic right after the default rule (WRA: GD; Klösgen: GB, NT; cost measure: CS; the fits of part 2). The cost measure is a p - b n with the loss changes of a constant step of 0.2 at the default rule's margin. All rule searches: hill climbing, no pruning.

## Strategies: summary

Per heuristic and strategy: accuracy (conditions) of covering and weighted covering, and of the boosted models after 10, 100, 500 rules.

| heuristic | strategy | rules | accuracy | conditions |
|---|---|--:|--:|--:|
| WRA | covering | 10.1 | 83.44% | 45.5 |
| WRA | weighted covering | 34.7 | 82.55% | 160.9 |
| WRA | boosting | 10 | 79.76% | 28.6 |
| WRA | boosting | 100 | 85.00% | 275.7 |
| WRA | boosting | 500 | 86.24% | 1209.4 |
| WRA | boosting, GD | 10 | 80.68% | 27.2 |
| WRA | boosting, GD | 100 | 85.15% | 307.0 |
| WRA | boosting, GD | 500 | 86.39% | 1693.9 |
| Klösgen | covering | 31.7 | 85.33% | 108.2 |
| Klösgen | weighted covering | 97.6 | 86.19% | 364.8 |
| Klösgen | boosting | 10 | 81.03% | 22.9 |
| Klösgen | boosting | 100 | 85.42% | 180.9 |
| Klösgen | boosting | 500 | 86.36% | 703.6 |
| Klösgen | boosting, GB | 10 | 81.28% | 25.3 |
| Klösgen | boosting, GB | 100 | 86.10% | 255.3 |
| Klösgen | boosting, GB | 500 | 87.01% | 1343.1 |
| Klösgen | boosting, NT | 10 | 81.06% | 25.3 |
| Klösgen | boosting, NT | 100 | 85.97% | 232.7 |
| Klösgen | boosting, NT | 500 | 87.09% | 1192.1 |
| cost measure | covering | 11.5 | 83.55% | 51.3 |
| cost measure | weighted covering | 42.7 | 83.89% | 192.4 |
| cost measure | boosting | 10 | 80.45% | 24.9 |
| cost measure | boosting | 100 | 84.67% | 224.9 |
| cost measure | boosting | 500 | 86.06% | 1070.1 |
| cost measure | boosting, CS | 10 | 80.74% | 27.0 |
| cost measure | boosting, CS | 100 | 85.32% | 290.4 |
| cost measure | boosting, CS | 500 | 86.62% | 1635.5 |

Rules: for covering, the number found (shifted geometric mean); for boosting, the number of rounds. Conditions: shifted geometric mean.

![accuracy against size per heuristic and strategy](rule_boosting_plots/rule_boosting_strategies.png)

## Strategies: per stage

| heuristic | strategy | stage | accuracy | rules (geo.) | conditions (geo.) |
|---|---|--:|--:|--:|--:|
| WRA | covering | - | 83.44% | 10.1 | 45.5 |
| WRA | weighted covering | - | 82.55% | 34.7 | 160.9 |
| WRA | boosting | 0 | 68.21% | 0.0 | 0.0 |
| WRA | boosting | 10 | 79.76% | 8.4 | 28.6 |
| WRA | boosting | 25 | 82.43% | 20.0 | 71.6 |
| WRA | boosting | 50 | 83.84% | 38.7 | 144.7 |
| WRA | boosting | 100 | 85.00% | 70.6 | 275.7 |
| WRA | boosting | 250 | 85.82% | 152.0 | 631.3 |
| WRA | boosting | 500 | 86.24% | 278.4 | 1209.4 |
| WRA | boosting, GD | 0 | 68.21% | 0.0 | 0.0 |
| WRA | boosting, GD | 10 | 80.68% | 8.5 | 27.2 |
| WRA | boosting, GD | 25 | 82.84% | 19.9 | 67.2 |
| WRA | boosting, GD | 50 | 84.33% | 39.7 | 142.3 |
| WRA | boosting, GD | 100 | 85.15% | 79.7 | 307.0 |
| WRA | boosting, GD | 250 | 86.23% | 195.6 | 833.1 |
| WRA | boosting, GD | 500 | 86.39% | 375.3 | 1693.9 |
| Klösgen | covering | - | 85.33% | 31.7 | 108.2 |
| Klösgen | weighted covering | - | 86.19% | 97.6 | 364.8 |
| Klösgen | boosting | 0 | 68.21% | 0.0 | 0.0 |
| Klösgen | boosting | 10 | 81.03% | 8.3 | 22.9 |
| Klösgen | boosting | 25 | 82.90% | 18.9 | 53.0 |
| Klösgen | boosting | 50 | 84.26% | 35.1 | 99.6 |
| Klösgen | boosting | 100 | 85.42% | 62.9 | 180.9 |
| Klösgen | boosting | 250 | 86.15% | 130.5 | 391.4 |
| Klösgen | boosting | 500 | 86.36% | 224.3 | 703.6 |
| Klösgen | boosting, GB | 0 | 68.21% | 0.0 | 0.0 |
| Klösgen | boosting, GB | 10 | 81.28% | 8.8 | 25.3 |
| Klösgen | boosting, GB | 25 | 83.27% | 20.8 | 61.9 |
| Klösgen | boosting, GB | 50 | 84.64% | 40.3 | 124.3 |
| Klösgen | boosting, GB | 100 | 86.10% | 77.3 | 255.3 |
| Klösgen | boosting, GB | 250 | 86.88% | 182.9 | 666.3 |
| Klösgen | boosting, GB | 500 | 87.01% | 344.4 | 1343.1 |
| Klösgen | boosting, NT | 0 | 68.21% | 0.0 | 0.0 |
| Klösgen | boosting, NT | 10 | 81.06% | 8.7 | 25.3 |
| Klösgen | boosting, NT | 25 | 82.99% | 20.3 | 60.4 |
| Klösgen | boosting, NT | 50 | 84.49% | 38.7 | 116.8 |
| Klösgen | boosting, NT | 100 | 85.97% | 74.1 | 232.7 |
| Klösgen | boosting, NT | 250 | 87.02% | 174.9 | 590.0 |
| Klösgen | boosting, NT | 500 | 87.09% | 332.9 | 1192.1 |
| cost measure | covering | - | 83.55% | 11.5 | 51.3 |
| cost measure | weighted covering | - | 83.89% | 42.7 | 192.4 |
| cost measure | boosting | 0 | 68.21% | 0.0 | 0.0 |
| cost measure | boosting | 10 | 80.45% | 8.1 | 24.9 |
| cost measure | boosting | 25 | 82.72% | 18.8 | 59.6 |
| cost measure | boosting | 50 | 83.79% | 36.1 | 118.0 |
| cost measure | boosting | 100 | 84.67% | 66.7 | 224.9 |
| cost measure | boosting | 250 | 85.59% | 148.7 | 535.9 |
| cost measure | boosting | 500 | 86.06% | 279.0 | 1070.1 |
| cost measure | boosting, CS | 0 | 68.21% | 0.0 | 0.0 |
| cost measure | boosting, CS | 10 | 80.74% | 8.5 | 27.0 |
| cost measure | boosting, CS | 25 | 82.89% | 20.1 | 66.0 |
| cost measure | boosting, CS | 50 | 84.25% | 39.6 | 137.0 |
| cost measure | boosting, CS | 100 | 85.32% | 79.1 | 290.4 |
| cost measure | boosting, CS | 250 | 86.38% | 195.1 | 789.1 |
| cost measure | boosting, CS | 500 | 86.62% | 379.7 | 1635.5 |

## Strategies: per dataset (mean across folds; boosting after 500 rules)

| dataset | learner | accuracy | conditions |
|---|---|--:|--:|
| SPECT | Klösgen / boosting | 79.42% | 158.6 |
| SPECT | Klösgen / boosting, GB | 83.86% | 1313.8 |
| SPECT | Klösgen / boosting, NT | 83.86% | 916.1 |
| SPECT | Klösgen / covering | 83.46% | 82.3 |
| SPECT | Klösgen / weighted covering | 84.25% | 450.0 |
| SPECT | WRA / boosting | 83.49% | 1350.7 |
| SPECT | WRA / boosting, GD | 85.37% | 1139.5 |
| SPECT | WRA / covering | 80.14% | 30.5 |
| SPECT | WRA / weighted covering | 79.42% | 158.4 |
| SPECT | cost measure / boosting | 79.42% | 124.0 |
| SPECT | cost measure / boosting, CS | 84.63% | 1123.1 |
| SPECT | cost measure / covering | 78.28% | 34.1 |
| SPECT | cost measure / weighted covering | 82.02% | 136.7 |
| Titanic | Klösgen / boosting | 80.29% | 558.8 |
| Titanic | Klösgen / boosting, GB | 79.45% | 1480.6 |
| Titanic | Klösgen / boosting, NT | 79.45% | 1376.9 |
| Titanic | Klösgen / covering | 79.37% | 122.1 |
| Titanic | Klösgen / weighted covering | 78.61% | 572.8 |
| Titanic | WRA / boosting | 79.37% | 1091.0 |
| Titanic | WRA / boosting, GD | 79.60% | 1532.4 |
| Titanic | WRA / covering | 78.23% | 41.8 |
| Titanic | WRA / weighted covering | 76.93% | 184.8 |
| Titanic | cost measure / boosting | 79.07% | 313.3 |
| Titanic | cost measure / boosting, CS | 80.14% | 1552.2 |
| Titanic | cost measure / covering | 77.92% | 60.9 |
| Titanic | cost measure / weighted covering | 78.46% | 224.2 |
| banknote-authentication | Klösgen / boosting | 99.05% | 274.7 |
| banknote-authentication | Klösgen / boosting, GB | 98.98% | 974.0 |
| banknote-authentication | Klösgen / boosting, NT | 99.05% | 461.4 |
| banknote-authentication | Klösgen / covering | 98.98% | 45.4 |
| banknote-authentication | Klösgen / weighted covering | 98.18% | 153.1 |
| banknote-authentication | WRA / boosting | 98.76% | 567.4 |
| banknote-authentication | WRA / boosting, GD | 98.69% | 574.1 |
| banknote-authentication | WRA / covering | 96.36% | 22.5 |
| banknote-authentication | WRA / weighted covering | 93.38% | 47.4 |
| banknote-authentication | cost measure / boosting | 98.91% | 305.8 |
| banknote-authentication | cost measure / boosting, CS | 98.76% | 578.0 |
| banknote-authentication | cost measure / covering | 96.14% | 23.0 |
| banknote-authentication | cost measure / weighted covering | 94.24% | 49.9 |
| blood-transfusion-service-center | Klösgen / boosting | 77.14% | 373.5 |
| blood-transfusion-service-center | Klösgen / boosting, GB | 78.20% | 652.8 |
| blood-transfusion-service-center | Klösgen / boosting, NT | 77.80% | 689.7 |
| blood-transfusion-service-center | Klösgen / covering | 76.47% | 71.3 |
| blood-transfusion-service-center | Klösgen / weighted covering | 76.47% | 362.6 |
| blood-transfusion-service-center | WRA / boosting | 77.66% | 613.9 |
| blood-transfusion-service-center | WRA / boosting, GD | 77.93% | 592.1 |
| blood-transfusion-service-center | WRA / covering | 76.34% | 26.4 |
| blood-transfusion-service-center | WRA / weighted covering | 76.21% | 75.2 |
| blood-transfusion-service-center | cost measure / boosting | 78.07% | 537.0 |
| blood-transfusion-service-center | cost measure / boosting, CS | 77.53% | 688.7 |
| blood-transfusion-service-center | cost measure / covering | 76.47% | 32.0 |
| blood-transfusion-service-center | cost measure / weighted covering | 77.41% | 80.0 |
| breast-cancer | Klösgen / boosting | 72.01% | 607.4 |
| breast-cancer | Klösgen / boosting, GB | 73.39% | 1048.2 |
| breast-cancer | Klösgen / boosting, NT | 73.40% | 1044.4 |
| breast-cancer | Klösgen / covering | 69.61% | 161.3 |
| breast-cancer | Klösgen / weighted covering | 73.81% | 597.2 |
| breast-cancer | WRA / boosting | 73.05% | 2027.3 |
| breast-cancer | WRA / boosting, GD | 72.38% | 2217.3 |
| breast-cancer | WRA / covering | 72.78% | 57.2 |
| breast-cancer | WRA / weighted covering | 71.70% | 281.7 |
| breast-cancer | cost measure / boosting | 72.35% | 1513.3 |
| breast-cancer | cost measure / boosting, CS | 72.39% | 2030.8 |
| breast-cancer | cost measure / covering | 70.30% | 70.5 |
| breast-cancer | cost measure / weighted covering | 73.44% | 396.8 |
| breast-w | Klösgen / boosting | 97.00% | 417.7 |
| breast-w | Klösgen / boosting, GB | 97.28% | 1339.2 |
| breast-w | Klösgen / boosting, NT | 96.28% | 1006.6 |
| breast-w | Klösgen / covering | 94.99% | 45.4 |
| breast-w | Klösgen / weighted covering | 95.13% | 208.5 |
| breast-w | WRA / boosting | 96.57% | 1573.0 |
| breast-w | WRA / boosting, GD | 97.00% | 2115.0 |
| breast-w | WRA / covering | 95.85% | 30.8 |
| breast-w | WRA / weighted covering | 91.56% | 150.8 |
| breast-w | cost measure / boosting | 96.85% | 698.5 |
| breast-w | cost measure / boosting, CS | 96.85% | 1957.3 |
| breast-w | cost measure / covering | 95.42% | 32.1 |
| breast-w | cost measure / weighted covering | 91.84% | 155.4 |
| churn | Klösgen / boosting | 93.90% | 1433.8 |
| churn | Klösgen / boosting, GB | 93.88% | 1923.7 |
| churn | Klösgen / boosting, NT | 93.68% | 2372.1 |
| churn | Klösgen / covering | 93.46% | 660.1 |
| churn | Klösgen / weighted covering | 92.68% | 949.2 |
| churn | WRA / boosting | 92.04% | 1981.2 |
| churn | WRA / boosting, GD | 91.96% | 4313.5 |
| churn | WRA / covering | 89.42% | 158.5 |
| churn | WRA / weighted covering | 88.90% | 602.9 |
| churn | cost measure / boosting | 93.12% | 1847.4 |
| churn | cost measure / boosting, CS | 93.04% | 3644.7 |
| churn | cost measure / covering | 90.36% | 191.8 |
| churn | cost measure / weighted covering | 90.34% | 1182.0 |
| climate-model-simulation-crashes | Klösgen / boosting | 92.78% | 569.6 |
| climate-model-simulation-crashes | Klösgen / boosting, GB | 93.15% | 882.0 |
| climate-model-simulation-crashes | Klösgen / boosting, NT | 94.63% | 1127.8 |
| climate-model-simulation-crashes | Klösgen / covering | 92.04% | 65.3 |
| climate-model-simulation-crashes | Klösgen / weighted covering | 92.41% | 231.1 |
| climate-model-simulation-crashes | WRA / boosting | 93.33% | 2036.1 |
| climate-model-simulation-crashes | WRA / boosting, GD | 92.59% | 2214.6 |
| climate-model-simulation-crashes | WRA / covering | 93.52% | 39.2 |
| climate-model-simulation-crashes | WRA / weighted covering | 91.85% | 170.8 |
| climate-model-simulation-crashes | cost measure / boosting | 95.37% | 1670.6 |
| climate-model-simulation-crashes | cost measure / boosting, CS | 92.96% | 2033.2 |
| climate-model-simulation-crashes | cost measure / covering | 93.70% | 38.2 |
| climate-model-simulation-crashes | cost measure / weighted covering | 92.41% | 171.1 |
| colic | Klösgen / boosting | 83.99% | 842.7 |
| colic | Klösgen / boosting, GB | 84.52% | 1022.6 |
| colic | Klösgen / boosting, NT | 84.51% | 1011.6 |
| colic | Klösgen / covering | 85.37% | 76.1 |
| colic | Klösgen / weighted covering | 85.08% | 296.9 |
| colic | WRA / boosting | 85.07% | 1536.5 |
| colic | WRA / boosting, GD | 85.35% | 1395.4 |
| colic | WRA / covering | 85.87% | 33.2 |
| colic | WRA / weighted covering | 83.44% | 163.9 |
| colic | cost measure / boosting | 85.62% | 1434.2 |
| colic | cost measure / boosting, CS | 84.80% | 1432.1 |
| colic | cost measure / covering | 85.07% | 38.5 |
| colic | cost measure / weighted covering | 83.16% | 187.9 |
| compas-two-years | Klösgen / boosting | 68.17% | 1317.4 |
| compas-two-years | Klösgen / boosting, GB | 68.07% | 1769.7 |
| compas-two-years | Klösgen / boosting, NT | 68.11% | 1635.5 |
| compas-two-years | Klösgen / covering | 67.49% | 316.6 |
| compas-two-years | Klösgen / weighted covering | 67.37% | 798.0 |
| compas-two-years | WRA / boosting | 67.68% | 1720.6 |
| compas-two-years | WRA / boosting, GD | 68.07% | 2426.9 |
| compas-two-years | WRA / covering | 65.86% | 85.6 |
| compas-two-years | WRA / weighted covering | 66.56% | 162.2 |
| compas-two-years | cost measure / boosting | 68.25% | 1780.2 |
| compas-two-years | cost measure / boosting, CS | 67.96% | 1975.6 |
| compas-two-years | cost measure / covering | 65.78% | 141.2 |
| compas-two-years | cost measure / weighted covering | 67.26% | 126.7 |
| credit-approval | Klösgen / boosting | 86.96% | 1177.6 |
| credit-approval | Klösgen / boosting, GB | 85.65% | 1613.6 |
| credit-approval | Klösgen / boosting, NT | 86.38% | 1572.0 |
| credit-approval | Klösgen / covering | 85.36% | 135.6 |
| credit-approval | Klösgen / weighted covering | 86.23% | 689.9 |
| credit-approval | WRA / boosting | 86.52% | 2652.1 |
| credit-approval | WRA / boosting, GD | 86.96% | 2777.7 |
| credit-approval | WRA / covering | 82.46% | 55.5 |
| credit-approval | WRA / weighted covering | 85.80% | 277.7 |
| credit-approval | cost measure / boosting | 86.38% | 2117.2 |
| credit-approval | cost measure / boosting, CS | 86.81% | 2619.9 |
| credit-approval | cost measure / covering | 81.45% | 57.7 |
| credit-approval | cost measure / weighted covering | 84.64% | 320.3 |
| credit-g | Klösgen / boosting | 76.80% | 1536.4 |
| credit-g | Klösgen / boosting, GB | 75.10% | 2186.0 |
| credit-g | Klösgen / boosting, NT | 75.90% | 1969.0 |
| credit-g | Klösgen / covering | 73.80% | 381.2 |
| credit-g | Klösgen / weighted covering | 74.20% | 1019.5 |
| credit-g | WRA / boosting | 75.80% | 3565.8 |
| credit-g | WRA / boosting, GD | 76.50% | 3651.6 |
| credit-g | WRA / covering | 71.60% | 105.7 |
| credit-g | WRA / weighted covering | 70.70% | 468.3 |
| credit-g | cost measure / boosting | 75.50% | 2934.3 |
| credit-g | cost measure / boosting, CS | 76.00% | 3348.2 |
| credit-g | cost measure / covering | 72.60% | 138.7 |
| credit-g | cost measure / weighted covering | 71.40% | 854.7 |
| cylinder-bands | Klösgen / boosting | 80.19% | 1142.5 |
| cylinder-bands | Klösgen / boosting, GB | 81.67% | 1983.1 |
| cylinder-bands | Klösgen / boosting, NT | 80.00% | 1613.4 |
| cylinder-bands | Klösgen / covering | 77.22% | 198.4 |
| cylinder-bands | Klösgen / weighted covering | 79.07% | 414.3 |
| cylinder-bands | WRA / boosting | 76.67% | 2623.0 |
| cylinder-bands | WRA / boosting, GD | 80.56% | 5175.1 |
| cylinder-bands | WRA / covering | 71.85% | 139.5 |
| cylinder-bands | WRA / weighted covering | 74.07% | 637.6 |
| cylinder-bands | cost measure / boosting | 75.93% | 2323.6 |
| cylinder-bands | cost measure / boosting, CS | 80.19% | 4295.7 |
| cylinder-bands | cost measure / covering | 74.44% | 147.2 |
| cylinder-bands | cost measure / weighted covering | 77.04% | 674.7 |
| diabetes | Klösgen / boosting | 75.40% | 996.9 |
| diabetes | Klösgen / boosting, GB | 73.96% | 1669.9 |
| diabetes | Klösgen / boosting, NT | 74.87% | 1404.6 |
| diabetes | Klösgen / covering | 74.99% | 225.8 |
| diabetes | Klösgen / weighted covering | 76.44% | 714.4 |
| diabetes | WRA / boosting | 75.00% | 1921.4 |
| diabetes | WRA / boosting, GD | 75.13% | 1878.3 |
| diabetes | WRA / covering | 72.52% | 46.9 |
| diabetes | WRA / weighted covering | 68.88% | 191.7 |
| diabetes | cost measure / boosting | 75.39% | 1533.4 |
| diabetes | cost measure / boosting, CS | 74.74% | 1826.5 |
| diabetes | cost measure / covering | 73.06% | 53.3 |
| diabetes | cost measure / weighted covering | 72.14% | 335.2 |
| dresses-sales | Klösgen / boosting | 61.80% | 864.6 |
| dresses-sales | Klösgen / boosting, GB | 63.40% | 1297.5 |
| dresses-sales | Klösgen / boosting, NT | 63.20% | 1252.4 |
| dresses-sales | Klösgen / covering | 57.20% | 357.5 |
| dresses-sales | Klösgen / weighted covering | 58.80% | 425.2 |
| dresses-sales | WRA / boosting | 61.60% | 3316.2 |
| dresses-sales | WRA / boosting, GD | 60.80% | 3760.0 |
| dresses-sales | WRA / covering | 58.60% | 125.7 |
| dresses-sales | WRA / weighted covering | 60.80% | 589.7 |
| dresses-sales | cost measure / boosting | 62.20% | 2704.0 |
| dresses-sales | cost measure / boosting, CS | 62.20% | 3310.7 |
| dresses-sales | cost measure / covering | 59.00% | 160.3 |
| dresses-sales | cost measure / weighted covering | 60.80% | 892.6 |
| heart-c | Klösgen / boosting | 82.56% | 849.9 |
| heart-c | Klösgen / boosting, GB | 82.54% | 1476.3 |
| heart-c | Klösgen / boosting, NT | 81.89% | 1173.1 |
| heart-c | Klösgen / covering | 80.57% | 91.5 |
| heart-c | Klösgen / weighted covering | 81.20% | 495.1 |
| heart-c | WRA / boosting | 83.54% | 1710.4 |
| heart-c | WRA / boosting, GD | 83.19% | 1747.0 |
| heart-c | WRA / covering | 77.26% | 38.1 |
| heart-c | WRA / weighted covering | 80.56% | 141.9 |
| heart-c | cost measure / boosting | 82.58% | 1397.5 |
| heart-c | cost measure / boosting, CS | 82.87% | 1714.3 |
| heart-c | cost measure / covering | 78.24% | 39.5 |
| heart-c | cost measure / weighted covering | 79.60% | 165.4 |
| heart-h | Klösgen / boosting | 80.59% | 559.3 |
| heart-h | Klösgen / boosting, GB | 80.95% | 1046.4 |
| heart-h | Klösgen / boosting, NT | 81.62% | 971.0 |
| heart-h | Klösgen / covering | 81.29% | 84.2 |
| heart-h | Klösgen / weighted covering | 79.25% | 458.8 |
| heart-h | WRA / boosting | 80.25% | 1464.5 |
| heart-h | WRA / boosting, GD | 79.59% | 1626.1 |
| heart-h | WRA / covering | 78.55% | 39.4 |
| heart-h | WRA / weighted covering | 76.18% | 174.5 |
| heart-h | cost measure / boosting | 80.59% | 1031.1 |
| heart-h | cost measure / boosting, CS | 81.28% | 1541.0 |
| heart-h | cost measure / covering | 79.92% | 42.1 |
| heart-h | cost measure / weighted covering | 76.15% | 194.3 |
| heart-statlog | Klösgen / boosting | 80.74% | 778.7 |
| heart-statlog | Klösgen / boosting, GB | 82.22% | 1431.4 |
| heart-statlog | Klösgen / boosting, NT | 81.48% | 1148.9 |
| heart-statlog | Klösgen / covering | 79.63% | 82.5 |
| heart-statlog | Klösgen / weighted covering | 79.26% | 437.5 |
| heart-statlog | WRA / boosting | 82.96% | 1652.7 |
| heart-statlog | WRA / boosting, GD | 81.48% | 1700.5 |
| heart-statlog | WRA / covering | 77.04% | 37.1 |
| heart-statlog | WRA / weighted covering | 78.15% | 142.9 |
| heart-statlog | cost measure / boosting | 82.59% | 1343.3 |
| heart-statlog | cost measure / boosting, CS | 81.48% | 1652.2 |
| heart-statlog | cost measure / covering | 77.78% | 39.1 |
| heart-statlog | cost measure / weighted covering | 78.89% | 170.2 |
| heloc | Klösgen / boosting | 72.11% | 3371.4 |
| heloc | Klösgen / boosting, GB | 72.16% | 4222.2 |
| heloc | Klösgen / boosting, NT | 72.02% | 4081.7 |
| heloc | Klösgen / covering | 69.94% | 1481.1 |
| heloc | Klösgen / weighted covering | 69.20% | 1671.8 |
| heloc | WRA / boosting | 71.60% | 2818.7 |
| heloc | WRA / boosting, GD | 72.23% | 4796.7 |
| heloc | WRA / covering | 70.31% | 226.8 |
| heloc | WRA / weighted covering | 70.36% | 488.5 |
| heloc | cost measure / boosting | 72.15% | 4061.7 |
| heloc | cost measure / boosting, CS | 72.35% | 4288.6 |
| heloc | cost measure / covering | 70.72% | 342.3 |
| heloc | cost measure / weighted covering | 69.95% | 532.7 |
| hepatitis | Klösgen / boosting | 82.75% | 287.1 |
| hepatitis | Klösgen / boosting, GB | 81.50% | 637.4 |
| hepatitis | Klösgen / boosting, NT | 82.79% | 588.6 |
| hepatitis | Klösgen / covering | 81.29% | 42.5 |
| hepatitis | Klösgen / weighted covering | 83.17% | 167.0 |
| hepatitis | WRA / boosting | 78.96% | 1014.9 |
| hepatitis | WRA / boosting, GD | 79.54% | 1020.7 |
| hepatitis | WRA / covering | 82.04% | 28.9 |
| hepatitis | WRA / weighted covering | 80.67% | 103.0 |
| hepatitis | cost measure / boosting | 80.25% | 962.4 |
| hepatitis | cost measure / boosting, CS | 79.54% | 989.6 |
| hepatitis | cost measure / covering | 79.38% | 30.6 |
| hepatitis | cost measure / weighted covering | 81.29% | 114.6 |
| ilpd | Klösgen / boosting | 73.24% | 903.6 |
| ilpd | Klösgen / boosting, GB | 72.55% | 1486.4 |
| ilpd | Klösgen / boosting, NT | 71.87% | 1389.9 |
| ilpd | Klösgen / covering | 69.11% | 208.0 |
| ilpd | Klösgen / weighted covering | 69.64% | 702.6 |
| ilpd | WRA / boosting | 69.98% | 2172.9 |
| ilpd | WRA / boosting, GD | 69.99% | 2286.2 |
| ilpd | WRA / covering | 70.33% | 59.7 |
| ilpd | WRA / weighted covering | 71.53% | 245.2 |
| ilpd | cost measure / boosting | 69.99% | 1703.8 |
| ilpd | cost measure / boosting, CS | 69.98% | 2129.3 |
| ilpd | cost measure / covering | 69.46% | 72.6 |
| ilpd | cost measure / weighted covering | 71.53% | 386.0 |
| ionosphere | Klösgen / boosting | 92.87% | 338.4 |
| ionosphere | Klösgen / boosting, GB | 92.87% | 1310.7 |
| ionosphere | Klösgen / boosting, NT | 93.72% | 1070.8 |
| ionosphere | Klösgen / covering | 90.32% | 41.9 |
| ionosphere | Klösgen / weighted covering | 89.18% | 197.6 |
| ionosphere | WRA / boosting | 93.73% | 1483.2 |
| ionosphere | WRA / boosting, GD | 94.30% | 1573.1 |
| ionosphere | WRA / covering | 91.44% | 30.4 |
| ionosphere | WRA / weighted covering | 91.72% | 93.7 |
| ionosphere | cost measure / boosting | 94.29% | 848.3 |
| ionosphere | cost measure / boosting, CS | 94.29% | 1518.9 |
| ionosphere | cost measure / covering | 91.16% | 30.2 |
| ionosphere | cost measure / weighted covering | 91.72% | 94.7 |
| kc1 | Klösgen / boosting | 85.59% | 824.6 |
| kc1 | Klösgen / boosting, GB | 85.87% | 1645.5 |
| kc1 | Klösgen / boosting, NT | 85.73% | 1553.7 |
| kc1 | Klösgen / covering | 85.49% | 220.9 |
| kc1 | Klösgen / weighted covering | 85.35% | 740.2 |
| kc1 | WRA / boosting | 84.87% | 375.7 |
| kc1 | WRA / boosting, GD | 85.73% | 2164.9 |
| kc1 | WRA / covering | 85.40% | 70.4 |
| kc1 | WRA / weighted covering | 84.97% | 239.2 |
| kc1 | cost measure / boosting | 85.68% | 1883.7 |
| kc1 | cost measure / boosting, CS | 85.92% | 2098.9 |
| kc1 | cost measure / covering | 85.11% | 81.3 |
| kc1 | cost measure / weighted covering | 85.25% | 260.3 |
| kc2 | Klösgen / boosting | 83.11% | 474.2 |
| kc2 | Klösgen / boosting, GB | 84.26% | 1097.3 |
| kc2 | Klösgen / boosting, NT | 83.68% | 941.5 |
| kc2 | Klösgen / covering | 82.36% | 110.2 |
| kc2 | Klösgen / weighted covering | 83.50% | 449.8 |
| kc2 | WRA / boosting | 83.88% | 1487.9 |
| kc2 | WRA / boosting, GD | 84.26% | 1560.8 |
| kc2 | WRA / covering | 81.79% | 42.3 |
| kc2 | WRA / weighted covering | 82.75% | 141.2 |
| kc2 | cost measure / boosting | 82.92% | 1165.4 |
| kc2 | cost measure / boosting, CS | 84.26% | 1495.5 |
| kc2 | cost measure / covering | 80.64% | 49.3 |
| kc2 | cost measure / weighted covering | 84.09% | 224.4 |
| kr-vs-kp | Klösgen / boosting | 96.59% | 272.8 |
| kr-vs-kp | Klösgen / boosting, GB | 99.47% | 1568.4 |
| kr-vs-kp | Klösgen / boosting, NT | 99.44% | 1112.8 |
| kr-vs-kp | Klösgen / covering | 99.34% | 68.4 |
| kr-vs-kp | Klösgen / weighted covering | 99.31% | 351.6 |
| kr-vs-kp | WRA / boosting | 96.06% | 377.3 |
| kr-vs-kp | WRA / boosting, GD | 98.72% | 2140.4 |
| kr-vs-kp | WRA / covering | 95.56% | 41.1 |
| kr-vs-kp | WRA / weighted covering | 92.18% | 77.7 |
| kr-vs-kp | cost measure / boosting | 96.65% | 309.9 |
| kr-vs-kp | cost measure / boosting, CS | 99.06% | 1885.2 |
| kr-vs-kp | cost measure / covering | 96.06% | 42.1 |
| kr-vs-kp | cost measure / weighted covering | 92.46% | 104.0 |
| mofn-3-7-10 | Klösgen / boosting | 84.21% | 123.5 |
| mofn-3-7-10 | Klösgen / boosting, GB | 100.00% | 668.6 |
| mofn-3-7-10 | Klösgen / boosting, NT | 100.00% | 336.1 |
| mofn-3-7-10 | Klösgen / covering | 91.39% | 44.5 |
| mofn-3-7-10 | Klösgen / weighted covering | 96.98% | 303.1 |
| mofn-3-7-10 | WRA / boosting | 100.00% | 100.9 |
| mofn-3-7-10 | WRA / boosting, GD | 100.00% | 73.0 |
| mofn-3-7-10 | WRA / covering | 84.29% | 14.0 |
| mofn-3-7-10 | WRA / weighted covering | 78.62% | 30.0 |
| mofn-3-7-10 | cost measure / boosting | 83.91% | 42.7 |
| mofn-3-7-10 | cost measure / boosting, CS | 100.00% | 122.3 |
| mofn-3-7-10 | cost measure / covering | 84.97% | 14.0 |
| mofn-3-7-10 | cost measure / weighted covering | 78.62% | 29.8 |
| molecular-biology_promoters | Klösgen / boosting | 91.64% | 539.0 |
| molecular-biology_promoters | Klösgen / boosting, GB | 93.55% | 901.6 |
| molecular-biology_promoters | Klösgen / boosting, NT | 94.36% | 631.2 |
| molecular-biology_promoters | Klösgen / covering | 80.27% | 21.2 |
| molecular-biology_promoters | Klösgen / weighted covering | 87.73% | 64.0 |
| molecular-biology_promoters | WRA / boosting | 95.27% | 909.8 |
| molecular-biology_promoters | WRA / boosting, GD | 91.55% | 1156.2 |
| molecular-biology_promoters | WRA / covering | 79.36% | 17.5 |
| molecular-biology_promoters | WRA / weighted covering | 85.00% | 77.1 |
| molecular-biology_promoters | cost measure / boosting | 94.36% | 722.6 |
| molecular-biology_promoters | cost measure / boosting, CS | 92.55% | 1054.6 |
| molecular-biology_promoters | cost measure / covering | 77.45% | 17.9 |
| molecular-biology_promoters | cost measure / weighted covering | 86.09% | 83.3 |
| monks-problems-1 | Klösgen / boosting | 100.00% | 624.5 |
| monks-problems-1 | Klösgen / boosting, GB | 100.00% | 929.4 |
| monks-problems-1 | Klösgen / boosting, NT | 100.00% | 780.7 |
| monks-problems-1 | Klösgen / covering | 81.13% | 8.5 |
| monks-problems-1 | Klösgen / weighted covering | 88.48% | 8.8 |
| monks-problems-1 | WRA / boosting | 100.00% | 554.7 |
| monks-problems-1 | WRA / boosting, GD | 100.00% | 431.6 |
| monks-problems-1 | WRA / covering | 80.95% | 6.8 |
| monks-problems-1 | WRA / weighted covering | 81.85% | 7.3 |
| monks-problems-1 | cost measure / boosting | 100.00% | 478.4 |
| monks-problems-1 | cost measure / boosting, CS | 100.00% | 594.1 |
| monks-problems-1 | cost measure / covering | 80.23% | 7.8 |
| monks-problems-1 | cost measure / weighted covering | 92.44% | 9.1 |
| monks-problems-2 | Klösgen / boosting | 68.23% | 1386.5 |
| monks-problems-2 | Klösgen / boosting, GB | 68.23% | 1502.2 |
| monks-problems-2 | Klösgen / boosting, NT | 68.72% | 1486.7 |
| monks-problems-2 | Klösgen / covering | 90.01% | 95.7 |
| monks-problems-2 | Klösgen / weighted covering | 95.69% | 284.5 |
| monks-problems-2 | WRA / boosting | 65.73% | 909.5 |
| monks-problems-2 | WRA / boosting, GD | 64.74% | 641.7 |
| monks-problems-2 | WRA / covering | 75.05% | 31.0 |
| monks-problems-2 | WRA / weighted covering | 66.06% | 136.9 |
| monks-problems-2 | cost measure / boosting | 65.73% | 871.9 |
| monks-problems-2 | cost measure / boosting, CS | 65.40% | 843.6 |
| monks-problems-2 | cost measure / covering | 75.22% | 44.0 |
| monks-problems-2 | cost measure / weighted covering | 69.22% | 229.2 |
| monks-problems-3 | Klösgen / boosting | 98.74% | 359.7 |
| monks-problems-3 | Klösgen / boosting, GB | 97.84% | 695.1 |
| monks-problems-3 | Klösgen / boosting, NT | 97.84% | 798.6 |
| monks-problems-3 | Klösgen / covering | 98.92% | 22.5 |
| monks-problems-3 | Klösgen / weighted covering | 98.92% | 118.0 |
| monks-problems-3 | WRA / boosting | 98.56% | 631.6 |
| monks-problems-3 | WRA / boosting, GD | 98.92% | 530.7 |
| monks-problems-3 | WRA / covering | 98.92% | 15.1 |
| monks-problems-3 | WRA / weighted covering | 98.92% | 31.0 |
| monks-problems-3 | cost measure / boosting | 98.92% | 359.4 |
| monks-problems-3 | cost measure / boosting, CS | 98.92% | 653.3 |
| monks-problems-3 | cost measure / covering | 98.92% | 16.3 |
| monks-problems-3 | cost measure / weighted covering | 98.92% | 25.7 |
| mushroom | Klösgen / boosting | 99.96% | 236.0 |
| mushroom | Klösgen / boosting, GB | 100.00% | 466.6 |
| mushroom | Klösgen / boosting, NT | 100.00% | 440.1 |
| mushroom | Klösgen / covering | 99.95% | 26.6 |
| mushroom | Klösgen / weighted covering | 99.95% | 52.6 |
| mushroom | WRA / boosting | 99.68% | 429.7 |
| mushroom | WRA / boosting, GD | 100.00% | 1658.7 |
| mushroom | WRA / covering | 99.94% | 21.7 |
| mushroom | WRA / weighted covering | 99.83% | 79.9 |
| mushroom | cost measure / boosting | 100.00% | 671.5 |
| mushroom | cost measure / boosting, CS | 100.00% | 816.3 |
| mushroom | cost measure / covering | 99.95% | 20.2 |
| mushroom | cost measure / weighted covering | 99.90% | 69.2 |
| ozone-level-8hr | Klösgen / boosting | 94.44% | 1042.6 |
| ozone-level-8hr | Klösgen / boosting, GB | 94.12% | 1717.1 |
| ozone-level-8hr | Klösgen / boosting, NT | 94.28% | 2308.5 |
| ozone-level-8hr | Klösgen / covering | 93.49% | 247.5 |
| ozone-level-8hr | Klösgen / weighted covering | 93.92% | 684.2 |
| ozone-level-8hr | WRA / boosting | 93.49% | 4143.0 |
| ozone-level-8hr | WRA / boosting, GD | 93.57% | 5888.5 |
| ozone-level-8hr | WRA / covering | 93.61% | 125.8 |
| ozone-level-8hr | WRA / weighted covering | 93.76% | 535.0 |
| ozone-level-8hr | cost measure / boosting | 94.00% | 4823.9 |
| ozone-level-8hr | cost measure / boosting, CS | 93.80% | 5100.4 |
| ozone-level-8hr | cost measure / covering | 92.94% | 137.1 |
| ozone-level-8hr | cost measure / weighted covering | 93.73% | 646.1 |
| pc1 | Klösgen / boosting | 93.42% | 564.3 |
| pc1 | Klösgen / boosting, GB | 93.24% | 858.4 |
| pc1 | Klösgen / boosting, NT | 93.51% | 1171.8 |
| pc1 | Klösgen / covering | 92.97% | 154.7 |
| pc1 | Klösgen / weighted covering | 93.15% | 580.4 |
| pc1 | WRA / boosting | 92.97% | 1713.7 |
| pc1 | WRA / boosting, GD | 92.97% | 1729.2 |
| pc1 | WRA / covering | 92.70% | 47.2 |
| pc1 | WRA / weighted covering | 93.15% | 179.8 |
| pc1 | cost measure / boosting | 93.42% | 1483.9 |
| pc1 | cost measure / boosting, CS | 93.06% | 1678.2 |
| pc1 | cost measure / covering | 92.52% | 51.7 |
| pc1 | cost measure / weighted covering | 93.33% | 241.6 |
| pc3 | Klösgen / boosting | 89.31% | 839.5 |
| pc3 | Klösgen / boosting, GB | 89.12% | 1605.2 |
| pc3 | Klösgen / boosting, NT | 89.25% | 1710.7 |
| pc3 | Klösgen / covering | 88.93% | 262.6 |
| pc3 | Klösgen / weighted covering | 88.99% | 798.9 |
| pc3 | WRA / boosting | 88.87% | 1456.0 |
| pc3 | WRA / boosting, GD | 88.87% | 3175.5 |
| pc3 | WRA / covering | 89.63% | 83.8 |
| pc3 | WRA / weighted covering | 89.63% | 386.4 |
| pc3 | cost measure / boosting | 88.61% | 2725.8 |
| pc3 | cost measure / boosting, CS | 89.25% | 2958.5 |
| pc3 | cost measure / covering | 89.19% | 97.0 |
| pc3 | cost measure / weighted covering | 90.08% | 554.4 |
| pc4 | Klösgen / boosting | 89.57% | 1088.6 |
| pc4 | Klösgen / boosting, GB | 89.85% | 2127.9 |
| pc4 | Klösgen / boosting, NT | 90.33% | 1777.2 |
| pc4 | Klösgen / covering | 89.10% | 166.2 |
| pc4 | Klösgen / weighted covering | 89.23% | 859.9 |
| pc4 | WRA / boosting | 89.71% | 1517.6 |
| pc4 | WRA / boosting, GD | 89.64% | 3198.0 |
| pc4 | WRA / covering | 88.75% | 57.1 |
| pc4 | WRA / weighted covering | 88.20% | 277.3 |
| pc4 | cost measure / boosting | 90.60% | 2525.5 |
| pc4 | cost measure / boosting, CS | 89.85% | 2859.9 |
| pc4 | cost measure / covering | 88.75% | 63.1 |
| pc4 | cost measure / weighted covering | 88.41% | 344.4 |
| phoneme | Klösgen / boosting | 84.71% | 1762.4 |
| phoneme | Klösgen / boosting, GB | 85.07% | 2041.1 |
| phoneme | Klösgen / boosting, NT | 85.08% | 1937.2 |
| phoneme | Klösgen / covering | 82.99% | 376.7 |
| phoneme | Klösgen / weighted covering | 81.75% | 897.9 |
| phoneme | WRA / boosting | 80.50% | 312.2 |
| phoneme | WRA / boosting, GD | 83.49% | 1614.3 |
| phoneme | WRA / covering | 75.24% | 58.6 |
| phoneme | WRA / weighted covering | 71.35% | 217.6 |
| phoneme | cost measure / boosting | 83.75% | 1531.0 |
| phoneme | cost measure / boosting, CS | 84.31% | 1683.7 |
| phoneme | cost measure / covering | 76.00% | 67.4 |
| phoneme | cost measure / weighted covering | 75.81% | 282.6 |
| qsar-biodeg | Klösgen / boosting | 86.07% | 1334.9 |
| qsar-biodeg | Klösgen / boosting, GB | 86.92% | 2363.0 |
| qsar-biodeg | Klösgen / boosting, NT | 86.17% | 1748.6 |
| qsar-biodeg | Klösgen / covering | 84.94% | 231.1 |
| qsar-biodeg | Klösgen / weighted covering | 85.03% | 737.3 |
| qsar-biodeg | WRA / boosting | 86.93% | 3622.5 |
| qsar-biodeg | WRA / boosting, GD | 86.55% | 3991.4 |
| qsar-biodeg | WRA / covering | 82.00% | 91.0 |
| qsar-biodeg | WRA / weighted covering | 74.87% | 442.5 |
| qsar-biodeg | cost measure / boosting | 87.21% | 2877.9 |
| qsar-biodeg | cost measure / boosting, CS | 86.55% | 3491.5 |
| qsar-biodeg | cost measure / covering | 81.43% | 97.4 |
| qsar-biodeg | cost measure / weighted covering | 76.21% | 526.9 |
| sick | Klösgen / boosting | 98.17% | 960.1 |
| sick | Klösgen / boosting, GB | 98.33% | 1658.6 |
| sick | Klösgen / boosting, NT | 98.25% | 1716.3 |
| sick | Klösgen / covering | 98.06% | 112.6 |
| sick | Klösgen / weighted covering | 97.83% | 470.2 |
| sick | WRA / boosting | 97.72% | 567.0 |
| sick | WRA / boosting, GD | 98.04% | 3088.3 |
| sick | WRA / covering | 97.43% | 55.4 |
| sick | WRA / weighted covering | 96.18% | 234.8 |
| sick | cost measure / boosting | 97.69% | 329.5 |
| sick | cost measure / boosting, CS | 98.06% | 2773.6 |
| sick | cost measure / covering | 97.43% | 56.4 |
| sick | cost measure / weighted covering | 96.29% | 241.1 |
| sonar | Klösgen / boosting | 84.17% | 776.8 |
| sonar | Klösgen / boosting, GB | 83.69% | 1355.4 |
| sonar | Klösgen / boosting, NT | 84.62% | 960.9 |
| sonar | Klösgen / covering | 74.50% | 45.9 |
| sonar | Klösgen / weighted covering | 76.02% | 168.1 |
| sonar | WRA / boosting | 86.14% | 1770.2 |
| sonar | WRA / boosting, GD | 83.17% | 2142.0 |
| sonar | WRA / covering | 74.05% | 46.0 |
| sonar | WRA / weighted covering | 70.71% | 231.0 |
| sonar | cost measure / boosting | 84.67% | 1333.0 |
| sonar | cost measure / boosting, CS | 84.14% | 1885.1 |
| sonar | cost measure / covering | 74.05% | 43.4 |
| sonar | cost measure / weighted covering | 75.57% | 229.4 |
| spambase | Klösgen / boosting | 94.70% | 2569.8 |
| spambase | Klösgen / boosting, GB | 94.89% | 4438.4 |
| spambase | Klösgen / boosting, NT | 95.04% | 2777.7 |
| spambase | Klösgen / covering | 94.11% | 524.6 |
| spambase | Klösgen / weighted covering | 94.50% | 1100.7 |
| spambase | WRA / boosting | 91.44% | 1409.3 |
| spambase | WRA / boosting, GD | 95.24% | 8709.7 |
| spambase | WRA / covering | 92.02% | 224.2 |
| spambase | WRA / weighted covering | 92.72% | 707.4 |
| spambase | cost measure / boosting | 94.83% | 4178.3 |
| spambase | cost measure / boosting, CS | 95.31% | 6721.1 |
| spambase | cost measure / covering | 92.18% | 246.6 |
| spambase | cost measure / weighted covering | 92.83% | 849.9 |
| tic-tac-toe | Klösgen / boosting | 98.54% | 1165.3 |
| tic-tac-toe | Klösgen / boosting, GB | 98.96% | 1713.1 |
| tic-tac-toe | Klösgen / boosting, NT | 98.96% | 1502.4 |
| tic-tac-toe | Klösgen / covering | 99.17% | 76.6 |
| tic-tac-toe | Klösgen / weighted covering | 99.16% | 248.4 |
| tic-tac-toe | WRA / boosting | 89.98% | 1104.8 |
| tic-tac-toe | WRA / boosting, GD | 87.26% | 896.3 |
| tic-tac-toe | WRA / covering | 83.41% | 28.5 |
| tic-tac-toe | WRA / weighted covering | 79.74% | 117.5 |
| tic-tac-toe | cost measure / boosting | 89.87% | 1138.3 |
| tic-tac-toe | cost measure / boosting, CS | 90.29% | 1148.2 |
| tic-tac-toe | cost measure / covering | 93.12% | 40.9 |
| tic-tac-toe | cost measure / weighted covering | 93.12% | 128.2 |
| vote | Klösgen / boosting | 95.86% | 496.1 |
| vote | Klösgen / boosting, GB | 96.09% | 939.2 |
| vote | Klösgen / boosting, NT | 96.09% | 682.2 |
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
| wdbc | Klösgen / boosting, NT | 96.66% | 1172.5 |
| wdbc | Klösgen / covering | 94.38% | 41.7 |
| wdbc | Klösgen / weighted covering | 95.78% | 177.2 |
| wdbc | WRA / boosting | 96.31% | 1526.2 |
| wdbc | WRA / boosting, GD | 96.48% | 1837.4 |
| wdbc | WRA / covering | 92.26% | 27.4 |
| wdbc | WRA / weighted covering | 92.09% | 106.2 |
| wdbc | cost measure / boosting | 96.13% | 1133.3 |
| wdbc | cost measure / boosting, CS | 96.66% | 1762.2 |
| wdbc | cost measure / covering | 92.43% | 27.9 |
| wdbc | cost measure / weighted covering | 92.44% | 112.2 |
| wilt | Klösgen / boosting | 97.23% | 926.2 |
| wilt | Klösgen / boosting, GB | 97.27% | 1108.2 |
| wilt | Klösgen / boosting, NT | 97.29% | 1368.7 |
| wilt | Klösgen / covering | 96.92% | 98.1 |
| wilt | Klösgen / weighted covering | 96.78% | 354.4 |
| wilt | WRA / boosting | 97.31% | 725.4 |
| wilt | WRA / boosting, GD | 97.27% | 1119.0 |
| wilt | WRA / covering | 96.32% | 35.4 |
| wilt | WRA / weighted covering | 95.14% | 70.9 |
| wilt | cost measure / boosting | 97.40% | 1012.9 |
| wilt | cost measure / boosting, CS | 97.35% | 1197.7 |
| wilt | cost measure / covering | 96.28% | 36.1 |
| wilt | cost measure / weighted covering | 95.52% | 94.6 |

