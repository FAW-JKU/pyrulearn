# Loss criteria as coverage-space heuristics

## Setup

Loss criteria as coverage-space heuristics: in its first round after the
default rule, every example of a class has the same score, so every
per-example quantity of a loss depends only on the class, and each of
`ENDER`'s impurity criteria becomes a function of ``p`` and ``n`` -- a
heuristic. Derived for two classes (the default rule's score ``f =
ln(P/N)`` for the logistic loss, ``f = ln(P/N) / 2`` for the exponential
loss):

- logistic loss, `Gradient` (GD): ``(pN - nP) / (P + N)`` -- weighted
  relative accuracy (WRA);
- logistic loss, `Newton` without L2 penalty and `GradientBoosting` (GB):
  ``sqrt(p + n) (p / (p + n) - P / (P + N))`` -- Klösgen's quality
  function, the precision gain weighted by ``sqrt(p + n)``; with the
  penalty ``lambda``, ``sqrt(p + n)`` becomes ``sqrt(p + n + lambda /
  (pi (1 - pi)))``, ``pi = P / (P + N)``;
- logistic loss, `ConstantStep` (CS) with step ``beta``: ``a p - b n``,
  the loss's decrease ``a`` on a covered positive and increase ``b`` on a
  covered negative -- a linear cost measure, which moves from WRA's slope
  (``beta -> 0``) towards precision as ``beta`` grows;
- exponential loss, GD: WRA again; GB: Klösgen's function again;
  `Newton`: ``(p/P - n/N) / sqrt(p/P + n/N)``, Klösgen's function on the
  rates (in ROC space); `Simultaneous` (SM): ``sqrt(pN) - sqrt(nP)``.

The check, on the two-class datasets of `demos/seco_learners_comparison.py`
(whole data, discretized as in the other demos):

- **(A) every single condition.** After ENDER's default rule, each
  criterion's value for every single condition and class against the
  heuristic: the criterion should be the heuristic times a positive
  factor, reported as the largest residual of that fit, relative to the
  largest criterion value.
- **(B) the whole first rule.** ENDER's first rule (one round, no
  subsample) against the rule a `HillClimbing` with the heuristic finds,
  the class chosen at every node as ENDER does (`HeadObjective`).

Two things keep (B) from being exact everywhere, and the report counts
them: an exact tie of the best condition (with negated features, WRA of a
condition for one class equals WRA of its negation for the other), which
ENDER breaks by rounding and the hill climbing by feature order, so that
the two continue from different conditions; and the exponential loss's
default rule, whose weight ENDER smooths as Slipper does (``eps``: half an
example's average weight), so that the scores after it are not exactly
``ln(P/N) / 2``. ENDER also compares a first condition with 0 rather than
with the empty rule's score, which matters for CS, the one heuristic here
whose empty rule doesn't score 0.

Datasets (44): `SPECT`, `Titanic`, `banknote-authentication`, `blood-transfusion-service-center`, `breast-cancer`, `breast-w`, `churn`, `climate-model-simulation-crashes`, `colic`, `compas-two-years`, `credit-approval`, `credit-g`, `cylinder-bands`, `diabetes`, `dresses-sales`, `heart-c`, `heart-h`, `heart-statlog`, `heloc`, `hepatitis`, `ilpd`, `ionosphere`, `kc1`, `kc2`, `kr-vs-kp`, `mofn-3-7-10`, `molecular-biology_promoters`, `monks-problems-1`, `monks-problems-2`, `monks-problems-3`, `mushroom`, `ozone-level-8hr`, `pc1`, `pc3`, `pc4`, `phoneme`, `qsar-biodeg`, `sick`, `sonar`, `spambase`, `tic-tac-toe`, `vote`, `wdbc`, `wilt`.

## Results

| loss | criterion | heuristic | (A) largest deviation | (A) median | (B) same first rule | (B) a tie | (B) other |
|---|---|---|--:|--:|--:|--:|--:|
| logistic | GD | WRA | 1.3e-14 | 2.0e-15 | 30 | 14 | 0 |
| logistic | GB | Klösgen | 1.1e-14 | 1.5e-15 | 43 | 1 | 0 |
| logistic | Newton | Klösgen | 1.1e-14 | 1.5e-15 | 43 | 1 | 0 |
| logistic | CS (beta 0.2) | linear cost | 5.8e-14 | 6.0e-15 | 44 | 0 | 0 |
| logistic | CS (beta 1) | linear cost | 9.0e-15 | 2.1e-15 | 43 | 0 | 1 |
| exponential | GD | WRA | 2.0e-02 | 2.0e-03 | 25 | 19 | 0 |
| exponential | GB | Klösgen | 9.8e-03 | 1.1e-03 | 43 | 1 | 0 |
| exponential | Newton | Klösgen on rates | 1.2e-02 | 1.3e-03 | 43 | 0 | 1 |
| exponential | SM | sqrt(pN) - sqrt(nP) | 1.1e-02 | 1.1e-03 | 44 | 0 | 0 |

(A): how far each criterion is from a positive multiple of the heuristic over every single condition and class: the largest residual of the least-squares fit, relative to the largest criterion value (0: exactly proportional); largest and median over the datasets. (B): ENDER's first rule against hill climbing with the heuristic: the same rule; a different one after a tie (the best first condition is not unique, or both rules score alike); otherwise.

Other differences:

- logistic / CS (beta 1): `monks-problems-2` (ENDER: None; hill climbing: ('0', (12, 20, 28)))
- exponential / Newton: `kc2` (ENDER: ('no', (119, 150)); hill climbing: ('yes', (283,)))

These have the other two causes of the setup: ENDER compares a first condition with 0, not with the empty rule's score (CS), and it smooths the exponential loss's default weight.

## Generality of the rules

How general are the rules of an additive model, compared with covering? Pypper (covering with pruning) and ENDER with the logistic loss and the gradient-boosting criterion after 10 and 100 rounds, each fit on the whole data: the number of rules (the default rule not counted), the share of the examples a rule covers, and the number of rules that cover an example; means over the datasets.

| learner | rules | examples per rule | rules per example |
|---|--:|--:|--:|
| Pypper | 4.2 | 11.89% | 0.43 |
| ENDER GB, 10 rounds | 8.9 | 23.09% | 1.95 |
| ENDER GB, 100 rounds | 80.4 | 17.28% | 13.74 |

Pypper learns rules for one class (the smaller) and leaves the other to its default rule, so an example of the other class is often covered by no rule.

