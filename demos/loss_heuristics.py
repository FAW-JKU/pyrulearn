"""
demos/loss_heuristics.py
========================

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

Run: `python demos/loss_heuristics.py` checks a few datasets (quick);
`--full` all two-class datasets and writes ``loss_heuristics_report.md``.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np

from seco_learners_comparison import BINARY_DATASETS
from pyrulearn.data.discretization import TreeDiscretizer
from pyrulearn.data.io import build_dataspec, encode
from pyrulearn.evaluation import RuleStats
from pyrulearn.experiments.catalog import Catalog
from pyrulearn.heuristics import RuleHeuristic
from pyrulearn.learners.boosting import (
    ENDER, ConstantStep, ExponentialLoss, Gradient, GradientBoosting, LogisticLoss, Newton, Simultaneous,
)
from pyrulearn.learners.seco import EmptyRuleAllFeatures, HillClimbing, Pypper
from pyrulearn.objectives import HeadObjective
from pyrulearn.rule import Rule

MAX_INTERVALS = 8
QUICK_DATASETS = ["SPECT", "breast-cancer", "diabetes", "tic-tac-toe"]
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "loss_heuristics"


# -- the heuristics, as functions of p, n, P, N ---------------------------------

def wra(p, n, P, N):
    return (p * N - n * P) / (P + N) ** 2


def kloesgen(p, n, P, N):
    c = p + n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, (p - c * P / (P + N)) / np.sqrt(np.maximum(c, 1e-300)), 0.0)


def rate_kloesgen(p, n, P, N):
    a, b = p / P, n / N
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a + b > 0, (a - b) / np.sqrt(np.maximum(a + b, 1e-300)), 0.0)


def sqrt_wra(p, n, P, N):
    return np.sqrt(p * N) - np.sqrt(n * P)


def linear_cost(beta):
    def h(p, n, P, N):
        f = np.log(P / N)                                     # the class's score after the default rule
        a = np.log1p(np.exp(-f)) - np.log1p(np.exp(-(f + beta)))   # a covered positive's loss decrease
        b = np.log1p(np.exp(f + beta)) - np.log1p(np.exp(f))      # a covered negative's loss increase
        return a * p - b * n
    return h


class Heuristic(RuleHeuristic):
    """One of the functions above as a `RuleHeuristic`."""

    def __init__(self, fn):
        self.fn = fn

    def score(self, s):
        p, n = np.asarray(s.tp, float), np.asarray(s.fp, float)
        return self.fn(p, n, p + np.asarray(s.fn, float), n + np.asarray(s.tn, float))

    def batch_score(self, s):
        return self.score(s)


#: (name, loss, criterion, heuristic name, heuristic)
CHECKS = [
    ("logistic", "GD", LogisticLoss, Gradient, "WRA", wra),
    ("logistic", "GB", LogisticLoss, GradientBoosting, "Klösgen", kloesgen),
    ("logistic", "Newton", LogisticLoss, Newton, "Klösgen", kloesgen),
    ("logistic", "CS (beta 0.2)", LogisticLoss, lambda: ConstantStep(0.2), "linear cost", linear_cost(0.2)),
    ("logistic", "CS (beta 1)", LogisticLoss, lambda: ConstantStep(1.0), "linear cost", linear_cost(1.0)),
    ("exponential", "GD", ExponentialLoss, Gradient, "WRA", wra),
    ("exponential", "GB", ExponentialLoss, GradientBoosting, "Klösgen", kloesgen),
    ("exponential", "Newton", ExponentialLoss, Newton, "Klösgen on rates", rate_kloesgen),
    ("exponential", "SM", ExponentialLoss, Simultaneous, "sqrt(pN) - sqrt(nP)", sqrt_wra),
]


def load(entry):
    df, target = entry.load()
    spec = build_dataspec(df, target=target, discretizer=TreeDiscretizer(max_intervals=MAX_INTERVALS),
                          skip_unusable=True).build()
    return encode(spec, df, df[target].to_numpy())


def single_conditions(data, loss, criterion):
    """(A): per class and single condition, ``-impurity`` after ENDER's
    default rule, and the condition's ``p`` and ``n`` for that class."""
    y = np.asarray(data.y)
    labels = np.unique(y)
    n = len(y)
    Y = np.zeros((n, 2))
    for k, label in enumerate(labels):
        Y[y == label, k] = 1.0
    d = np.ones(n)
    ender = ENDER(loss=loss, method=criterion)
    F = np.zeros((n, 2))
    k0, alpha0 = ender._default_rule(F, Y, d)
    F[:, k0] += alpha0
    G, H = loss.derivatives(F, Y, d)
    terms = criterion.terms(F, Y, d, G, H, loss, np.ones(n, dtype=bool))
    feats = list(range(data.spec.n_features))
    values = np.column_stack(list(terms) + [Y])            # terms (K columns each), then the class indicators
    sums = np.asarray(data.batch_cover_sums(data.initial_cover(None), np.concatenate(
        [np.concatenate(terms, axis=1), Y], axis=1), feats), dtype=float)
    T = len(terms)
    impurity = np.asarray(criterion.impurity(tuple(sums[t * 2:(t + 1) * 2] for t in range(T)), 0.0), dtype=float)
    counts = sums[T * 2:]                                   # covered examples of each class
    totals = Y.sum(axis=0)
    out = []
    for k in range(2):
        out.append((-impurity[k], counts[k], counts[1 - k], totals[k], totals[1 - k]))
    return out


def deviation(data, loss, criterion, fn) -> float:
    """How far the criterion is from a positive multiple of the heuristic,
    over every single condition and class: the largest residual of the
    least-squares fit ``criterion = c * heuristic``, relative to the
    largest criterion value (0: exactly proportional)."""
    values, hs = [], []
    for value, p, n, P, N in single_conditions(data, loss, criterion):
        values.append(value)
        hs.append(fn(p, n, P, N))
    v, h = np.concatenate(values), np.concatenate(hs)
    c = float(v @ h / (h @ h)) if h @ h > 0 else 0.0
    scale = float(np.max(np.abs(v))) or 1.0
    return float(np.max(np.abs(v - c * h)) / scale) if c > 0 else float("inf")


def first_rule_ender(data, loss, criterion):
    model = ENDER(n_rules=1, subsample=1.0, shrinkage=1.0, loss=loss, method=criterion, random_state=0).fit(data)
    stage = model.stages[1]
    if not stage:
        return None
    target, body, _ = stage[0]
    return target, tuple(sorted(body))


def score_of(data, found, fn):
    if found is None:
        return None
    c, body = found
    y = np.asarray(data.y)
    cov = np.asarray(data.coverage(Rule(list(body), dataspec=data.spec)), dtype=bool)
    pos = y == c
    p, n = float((cov & pos).sum()), float((cov & ~pos).sum())
    return float(fn(p, n, float(pos.sum()), float((~pos).sum())))


def first_rule_seco(data, fn):
    rule = HillClimbing(optimistic_pruning=False).search(
        data, None, HeadObjective(Heuristic(fn)), EmptyRuleAllFeatures().initial_candidates(data, None))
    if rule is None or rule.length() == 0:
        return None
    body = tuple(sorted(lit.feature for lit in rule.conditions))
    y = np.asarray(data.y)
    best = max(((score_of(data, (c.item() if isinstance(c, np.generic) else c, body), fn),
                 c.item() if isinstance(c, np.generic) else c) for c in np.unique(y)), key=lambda t: t[0])
    return best[1], body


def best_first_condition_ties(data, fn) -> int:
    """How many single conditions (with their best class) attain the best heuristic value."""
    best = []
    for value, p, n, P, N in single_conditions(data, LogisticLoss(), Gradient()):
        best.append(fn(p, n, P, N))
    h = np.max(np.vstack(best), axis=0)
    return int(np.sum(np.isclose(h, h.max(), rtol=1e-12, atol=0)))


#: the generality check: name -> the learner
GENERALITY = {
    "Pypper": lambda: Pypper(),
    "ENDER GB, 10 rounds": lambda: ENDER(n_rules=10, method=GradientBoosting()),
    "ENDER GB, 100 rounds": lambda: ENDER(n_rules=100, method=GradientBoosting()),
}


def generality(data) -> dict:
    """Per learner of `GENERALITY`, fit on the whole data: the number of
    rules (the default rule not counted), the mean share of the examples
    a rule covers, and the mean number of rules covering an example."""
    out = {}
    for name, make in GENERALITY.items():
        rules = [r for r in make().fit(data).rules if r.length() > 0]
        if not rules:
            out[name] = (0, np.nan, 0.0)
            continue
        cov = np.array([np.asarray(data.coverage(r), dtype=bool) for r in rules])
        out[name] = (len(rules), float(cov.mean()), float(cov.sum(axis=0).mean()))
    return out


def main(full: bool) -> None:
    datasets = Catalog.default().select(names=BINARY_DATASETS if full else QUICK_DATASETS)
    rows = {(c[0], c[1]): {"spreads": [], "same": 0, "tie": 0, "other": []} for c in CHECKS}
    general = {name: [] for name in GENERALITY}
    for entry in datasets:
        data = load(entry)
        for name, values in generality(data).items():
            general[name].append(values)
        for loss_name, crit_name, loss, criterion, _, fn in CHECKS:
            row = rows[(loss_name, crit_name)]
            row["spreads"].append(deviation(data, loss(), criterion(), fn))
            a, b = first_rule_ender(data, loss(), criterion()), first_rule_seco(data, fn)
            if a == b:
                row["same"] += 1
            elif best_first_condition_ties(data, fn) > 1 or (
                    a is not None and b is not None and np.isclose(score_of(data, a, fn), score_of(data, b, fn))):
                row["tie"] += 1
            else:
                row["other"].append(f"`{entry.name}` (ENDER: {a}; hill climbing: {b})")
        print(entry.name, flush=True)

    L = ["# Loss criteria as coverage-space heuristics\n\n## Setup\n\n",
         (__doc__.split("\n\n", 1)[1].split("\nRun:")[0]).strip() + "\n\n",
         f"Datasets ({len(datasets)}): " + ", ".join(f"`{d.name}`" for d in datasets) + ".\n\n",
         "## Results\n\n| loss | criterion | heuristic | (A) largest deviation | (A) median | "
         "(B) same first rule | (B) a tie | (B) other |\n|---|---|---|--:|--:|--:|--:|--:|\n"]
    for loss_name, crit_name, _, _, hname, _ in CHECKS:
        row = rows[(loss_name, crit_name)]
        s = np.array(row["spreads"])
        L.append(f"| {loss_name} | {crit_name} | {hname} | {s.max():.1e} | {np.median(s):.1e} | {row['same']} | "
                 f"{row['tie']} | {len(row['other'])} |\n")
    L.append("\n(A): how far each criterion is from a positive multiple of the heuristic over every single "
             "condition and class: the largest residual of the least-squares fit, relative to the largest "
             "criterion value (0: exactly proportional); largest and median over the datasets. (B): ENDER's first rule against hill climbing with the heuristic: the same rule; "
             "a different one after a tie (the best first condition is not unique, or both rules score alike); "
             "otherwise.\n\n")
    others = [(k, r["other"]) for k, r in rows.items() if r["other"]]
    if others:
        L.append("Other differences:\n\n")
        for (loss_name, crit_name), lst in others:
            L.append(f"- {loss_name} / {crit_name}: " + "; ".join(lst) + "\n")
        L.append("\nThese have the other two causes of the setup: ENDER compares a first condition with 0, not "
                 "with the empty rule's score (CS), and it smooths the exponential loss's default weight.\n\n")
    L.append("## Generality of the rules\n\nHow general are the rules of an additive model, compared with "
             "covering? Pypper (covering with pruning) and ENDER with the logistic loss and the gradient-boosting "
             "criterion after 10 and 100 rounds, each fit on the whole data: the number of rules (the default "
             "rule not counted), the share of the examples a rule covers, and the number of rules that cover an "
             "example; means over the datasets.\n\n| learner | rules | examples per rule | rules per example |\n"
             "|---|--:|--:|--:|\n")
    for name, values in general.items():
        v = np.array(values, dtype=float)
        L.append(f"| {name} | {np.nanmean(v[:, 0]):.1f} | {100 * np.nanmean(v[:, 1]):.2f}% | "
                 f"{np.nanmean(v[:, 2]):.2f} |\n")
    L.append("\nPypper learns rules for one class (the smaller) and leaves the other to its default rule, so an "
             "example of the other class is often covered by no rule.\n\n")
    text = "".join(L)
    if full:
        path = os.path.join(HERE, f"{NAME}_report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Report -> {path}")
    else:
        print(text)


if __name__ == "__main__":
    import argparse

    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--full", action="store_true", help=f"all {len(BINARY_DATASETS)} two-class datasets")
    main(parser.parse_args().full)
