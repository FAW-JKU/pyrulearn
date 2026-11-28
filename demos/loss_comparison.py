"""
demos/loss_comparison.py
========================

Losses and their minimization in rule boosting: `ENDER` with each loss
(`BoostingLoss`) and each impurity criterion (`ImpurityCriterion`), on the
two-class datasets of `demos/seco_learners_comparison.py`, cross-validated
through `pyrulearn.experiments.runner.run_cv`.

The two are separate components of the same boosting algorithm:

- the **loss** is what the model minimizes, and it fixes the weight of a
  rule once it is found -- `LogisticLoss` (MLRules, Boomer; the default),
  `ExponentialLoss` (AdaBoost's, as in Slipper) and `SigmoidLoss` (bounded,
  but not convex);
- the **criterion** is how a candidate rule's reduction of that loss is
  estimated while the rule is grown -- `ConstantStep` (the change of the
  loss for a fixed step, ENDER's default), `Gradient` (the first
  derivative: an infinitesimal step), `GradientBoosting` (the gradient
  normalized by the covered weight), `Newton` (the second-order estimate
  with the optimal step, as in MLRules and Boomer) and `Simultaneous` (the
  exact reduction with the exact weight, for the exponential loss only).

`Newton` needs a convex loss (not `SigmoidLoss`), `Simultaneous` the
exponential loss: `CONFIGS` holds the 12 combinations that exist. All
share ENDER's other defaults (shrinkage 0.1, subsample 0.25, no L2
penalty), so that only the loss and the criterion differ.

Each configuration is fit once per fold with `MAX_RULES` rules and scored
after each number of rules of `STAGES` (`LinearRuleModel.staged`: boosting
never changes earlier rules, so these are the models a fit with fewer
rules builds; stage 0 is the default rule alone). Per stage, on the test
fold: the accuracy, the number of rules and of conditions, and the mean
value of each of the three losses at the model's scores -- its own loss,
relative to the default rule's, is the loss-minimization curve; the
logistic loss (the log-loss of the predicted probabilities) is a yardstick
common to all.

Averages over the datasets: accuracies and losses as arithmetic means,
the numbers of rules and conditions as shifted geometric means,
``exp(mean(log(x + 1))) - 1``, as in the heuristic demos.

Run: `python demos/loss_comparison.py` with no arguments is the **quick**
default (`QUICK_DATASETS`, `QUICK_FOLDS`-fold); its report goes to
``loss_comparison_quick_report.md`` and is not checked in. `--full` runs
the 44 two-class datasets, `N_FOLDS`-fold, and writes
``loss_comparison_report.md``. Needs the `experiments` extra.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from seco_learners_comparison import BINARY_DATASETS
from pyrulearn.data.discretization import TreeDiscretizer
from pyrulearn.experiments.catalog import Catalog
from pyrulearn.experiments.report import format_accuracy, render_setup_section
from pyrulearn.experiments.runner import run_cv
from pyrulearn.experiments.stats import mean_rank
from pyrulearn.learners.base import NativeRuleLearner
from pyrulearn.learners.boosting import (
    ENDER, ConstantStep, ExponentialLoss, Gradient, GradientBoosting, LogisticLoss, Newton, SigmoidLoss,
    Simultaneous,
)

RANDOM_STATE = 0
N_FOLDS = 10
MAX_INTERVALS = 8
FIT_TIMEOUT = 1800.0
QUICK_DATASETS = ["breast-cancer", "diabetes", "tic-tac-toe", "credit-approval", "SPECT"]
QUICK_FOLDS = 3

#: the losses, by the name used in the report
LOSSES = {"logistic": LogisticLoss, "exponential": ExponentialLoss, "sigmoid": SigmoidLoss}
#: the criteria, by the name used in the report
CRITERIA = {"CS": ConstantStep, "GD": Gradient, "GB": GradientBoosting, "Newton": Newton, "SM": Simultaneous}
#: the combinations that exist: Newton needs a convex loss, SM the exponential loss
CONFIGS = [(loss, criterion) for loss in LOSSES for criterion in CRITERIA
           if not (criterion == "Newton" and loss == "sigmoid") and not (criterion == "SM" and loss != "exponential")]
MAX_RULES = 500
STAGES = [0, 10, 25, 50, 100, 250, 500]
#: the stages of the summary table
TABLE_STAGES = [10, 100, 500]
GEO_SHIFT = 1.0

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "loss_comparison"
CACHE_DIR = os.path.join(HERE, f"_{NAME}_cache")
PLOTS_DIR = os.path.join(HERE, f"{NAME}_plots")

# fits run at the same time (`run_cv`'s `n_jobs`; "N!" forces N past the available cores); set by --n-jobs
N_JOBS = "1"


def _n_jobs():
    return N_JOBS if N_JOBS.endswith("!") else int(N_JOBS)


def config_name(loss: str, criterion: str) -> str:
    return f"{loss} / {criterion}"


class StagedENDER(NativeRuleLearner):
    """`ENDER` with one loss and one criterion, fit with `MAX_RULES` rules;
    `measure` scores it after each number of rules of `STAGES`."""

    def __init__(self, loss: str, criterion: str):
        self.loss = loss
        self.criterion = criterion

    @property
    def display_name(self) -> str:
        return config_name(self.loss, self.criterion)

    def _provenance_params(self):
        # its cached results hold the measures of every stage: other stages mean fitting it again
        return {"loss": self.loss, "criterion": self.criterion, "max_rules": MAX_RULES, "stages": STAGES,
                "random_state": RANDOM_STATE}

    def fit(self, data):
        return ENDER(n_rules=MAX_RULES, loss=LOSSES[self.loss](), method=CRITERIA[self.criterion](),
                     random_state=RANDOM_STATE).fit(data)


def build_learners():
    return [StagedENDER(loss, criterion) for loss, criterion in CONFIGS]


def measure(model, test_rep) -> dict:
    """Per stage: accuracy, rules and conditions (the default rule not
    counted), and the mean test value of each loss at the model's scores."""
    labels = list(model.labels)
    y = np.asarray(test_rep.y)
    Y = np.zeros((len(y), len(labels)))
    for k, label in enumerate(labels):
        Y[y == label, k] = 1.0
    d = np.ones(len(y))
    out = {}
    for n in STAGES:
        prefix = model.staged(n)
        F = np.asarray(prefix.scores(test_rep), dtype=float)
        out[f"accuracy@{n}"] = float(np.mean(np.asarray(prefix.predict(test_rep)) == y))
        rules = [r for r in prefix.rules if r.length() > 0]
        out[f"rules@{n}"] = len(rules)
        out[f"conditions@{n}"] = int(sum(r.length() for r in rules))
        for name, loss in LOSSES.items():
            out[f"{name}_loss@{n}"] = float(loss().values(F, Y, d).mean())
    return out


def stages_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, fold, configuration, stage)."""
    rows = []
    for _, r in results.iterrows():
        if isinstance(r.get("error"), str):
            continue
        loss, criterion = r["learner"].split(" / ")
        for n in STAGES:
            own, base = r.get(f"{loss}_loss@{n}"), r.get(f"{loss}_loss@0")
            rows.append({"dataset": r["dataset"], "fold": r["fold"], "learner": r["learner"], "loss": loss,
                         "criterion": criterion, "stage": n, "accuracy": r.get(f"accuracy@{n}"),
                         "n_rules": r.get(f"rules@{n}"), "n_conditions": r.get(f"conditions@{n}"),
                         "log_loss": r.get(f"logistic_loss@{n}"),
                         "relative_loss": own / base if base and base > 0 else np.nan})
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and stage: accuracy and losses as arithmetic means
    over the datasets (of the means over the folds), rules and conditions
    as shifted geometric means."""
    per_dataset = table.groupby(["learner", "stage", "dataset"])[
        ["accuracy", "log_loss", "relative_loss", "n_rules", "n_conditions"]].mean()
    out = per_dataset[["accuracy", "log_loss", "relative_loss"]].groupby(["learner", "stage"]).mean()
    sizes = np.exp(np.log(per_dataset[["n_rules", "n_conditions"]] + GEO_SHIFT)
                   .groupby(["learner", "stage"]).mean()) - GEO_SHIFT
    return out.join(sizes)


def _description(datasets, quick: bool, n_folds: int) -> str:
    mode = ("**Quick run** -- a fast sanity check, the default with no arguments. Full run: "
            f"`python demos/{NAME}.py --full`.\n\n" if quick else
            f"**Full run.** Quick sanity check instead: `python demos/{NAME}.py`.\n\n")
    configs = ", ".join(config_name(*c) for c in CONFIGS)
    return f"""\
{mode}`ENDER` with each loss and each impurity criterion ({len(CONFIGS)} combinations: {configs}).
The loss is what the model minimizes, and it gives a rule its weight; the criterion is how a
candidate rule's reduction of the loss is estimated while it is grown (CS: the loss change for a
constant step of 0.2; GD: the gradient; GB: the gradient over the square root of the covered
weight; Newton: the gradient over the square root of the summed second derivative; SM: the exact
reduction with the exact weight, exponential loss only). Otherwise ENDER's defaults: shrinkage
0.1, subsample 0.25, no L2 penalty.

Each configuration is fit once per fold with {MAX_RULES} rules and scored after
{', '.join(map(str, STAGES))} rules (stage 0: the default rule alone). Measures on the test fold:
accuracy; the log-loss (the logistic loss at the model's scores, common to all); the
configuration's own loss relative to that of its default rule (the loss-minimization curve);
the numbers of rules and of conditions (the default rule not counted).

Averages over the datasets: accuracies and losses as arithmetic means of the means over the folds;
rules and conditions as shifted geometric means, exp(mean(log(x + 1))) - 1, so that the large
datasets don't dominate.

{len(datasets)} two-class datasets: {', '.join(f'`{d.name}`' for d in datasets)}. Protocol: {n_folds}-fold
stratified cross-validation, one `DataSpec` per training fold
(`TreeDiscretizer(max_intervals={MAX_INTERVALS})`). Each fit is capped at {FIT_TIMEOUT:.0f}s.
"""


def _table(summ: pd.DataFrame) -> list:
    L = ["## Summary\n\nPer configuration, after "
         + ", ".join(map(str, TABLE_STAGES)) + " rules: accuracy, log-loss and the configuration's own loss "
         "relative to its default rule's.\n\n"]
    head = "| loss | criterion | " + " | ".join(f"accuracy@{n}" for n in TABLE_STAGES) + " | " \
        + " | ".join(f"log-loss@{n}" for n in TABLE_STAGES) + " | " \
        + " | ".join(f"own loss@{n}" for n in TABLE_STAGES) + " | conditions@" + str(TABLE_STAGES[-1]) + " |\n"
    L.append(head)
    L.append("|---|---|" + "--:|" * (3 * len(TABLE_STAGES) + 1) + "\n")
    for loss, criterion in CONFIGS:
        name = config_name(loss, criterion)
        if name not in summ.index.get_level_values(0):
            continue
        m = summ.loc[name]
        cells = [format_accuracy(m.loc[n, "accuracy"]) for n in TABLE_STAGES]
        cells += [f"{m.loc[n, 'log_loss']:.4f}" for n in TABLE_STAGES]
        cells += [f"{m.loc[n, 'relative_loss']:.3f}" for n in TABLE_STAGES]
        cells.append(f"{m.loc[TABLE_STAGES[-1], 'n_conditions']:.1f}")
        L.append(f"| {loss} | {criterion} | " + " | ".join(cells) + " |\n")
    L.append("\nOwn loss: the configuration's loss on the test fold, relative to that of its default rule "
             "(1: no better than the default rule). Conditions: shifted geometric mean.\n\n")
    return L


def _ranks(table: pd.DataFrame) -> list:
    L = []
    for n in TABLE_STAGES:
        top = table[table["stage"] == n]
        ranks = mean_rank(top, "accuracy")
        L.append(f"Mean accuracy rank after {n} rules: "
                 + ", ".join(f"{name} {rank:.2f}" for name, rank in ranks.items()) + ".\n\n")
    return ["## Ranks\n\n"] + L


def _plots(summ: pd.DataFrame, quick: bool) -> list:
    """Per loss, one panel each: accuracy, log-loss and own relative loss
    against the number of rules."""
    path = os.path.join(PLOTS_DIR, f"{NAME}{'_quick' if quick else ''}_curves.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        os.makedirs(PLOTS_DIR, exist_ok=True)
        measures = [("accuracy", "accuracy"), ("log_loss", "log-loss"), ("relative_loss", "own loss / default rule's")]
        fig, axes = plt.subplots(len(measures), len(LOSSES), figsize=(4.2 * len(LOSSES), 3.2 * len(measures)),
                                 squeeze=False, sharex=True)
        colors = dict(zip(CRITERIA, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
        for j, loss in enumerate(LOSSES):
            for i, (col, label) in enumerate(measures):
                ax = axes[i][j]
                for l, criterion in CONFIGS:
                    name = config_name(l, criterion)
                    if l != loss or name not in summ.index.get_level_values(0):
                        continue
                    m = summ.loc[name]
                    stages = [n for n in STAGES if n > 0]
                    ax.plot(stages, m.loc[stages, col], "-o", markersize=3, color=colors[criterion], label=criterion)
                ax.set_xscale("log")
                if i == 0:
                    ax.set_title(f"{loss} loss")
                    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(measures) - 1:
                    ax.set_xlabel("boosting rounds (at most one rule each)")
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"Plot   -> {path}")
        return [f"![curves]({os.path.basename(PLOTS_DIR)}/{os.path.basename(path)})\n\n"]
    except Exception as e:  # noqa: BLE001 -- a plot failure shouldn't sink the rest of the report
        print(f"Plot skipped: {type(e).__name__}: {e}")
        return []


def write_report(results: pd.DataFrame, datasets, quick: bool, n_folds: int, report_path: str) -> None:
    L = ["# Losses and criteria in rule boosting\n\n"]
    L.append(render_setup_section(_description(datasets, quick, n_folds)))
    failed = results[results["error"].notna()].drop_duplicates(["dataset", "learner"])
    if len(failed):
        L.append("Failed (a failed fold fails the whole cross-validation of that configuration on that "
                 "dataset): " + ", ".join(f"`{r.dataset}` ({r.learner})" for r in failed.itertuples()) + ".\n\n")
    table = stages_table(results)
    table = table[~table["dataset"].isin(failed["dataset"])]
    if len(failed):
        L.append(f"The summaries are on the {table['dataset'].nunique()} datasets on which every configuration "
                 "completed.\n\n")
    summ = summary(table)
    L += _table(summ)
    L += _plots(summ, quick)
    L += _ranks(table)
    L.append("## Per stage\n\n| loss | criterion | rules | accuracy | log-loss | own loss | rules (geo.) | "
             "conditions (geo.) |\n|---|---|--:|--:|--:|--:|--:|--:|\n")
    for loss, criterion in CONFIGS:
        name = config_name(loss, criterion)
        if name not in summ.index.get_level_values(0):
            continue
        for n in STAGES:
            m = summ.loc[(name, n)]
            L.append(f"| {loss} | {criterion} | {n} | {format_accuracy(m['accuracy'])} | {m['log_loss']:.4f} | "
                     f"{m['relative_loss']:.3f} | {m['n_rules']:.1f} | {m['n_conditions']:.1f} |\n")
    L.append("\n## Per dataset (mean across folds, after " + str(MAX_RULES) + " rules)\n\n"
             "| dataset | learner | accuracy | log-loss | conditions |\n|---|---|--:|--:|--:|\n")
    last = table[table["stage"] == MAX_RULES].groupby(["dataset", "learner"])[
        ["accuracy", "log_loss", "n_conditions"]].mean()
    for (dataset, learner), m in last.iterrows():
        L.append(f"| {dataset} | {learner} | {format_accuracy(m['accuracy'])} | {m['log_loss']:.4f} | "
                 f"{m['n_conditions']:.1f} |\n")
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(L)
    print(f"Report -> {report_path}")


def main(quick: bool = True) -> None:
    catalog = Catalog.default()
    datasets = catalog.select(names=QUICK_DATASETS if quick else BINARY_DATASETS)
    n_folds = QUICK_FOLDS if quick else N_FOLDS
    results = run_cv(build_learners(), datasets, n_folds=n_folds, fit_timeout=FIT_TIMEOUT,
                     discretizer=TreeDiscretizer(max_intervals=MAX_INTERVALS), random_state=RANDOM_STATE,
                     cache_dir=CACHE_DIR, measure_fn=measure, n_jobs=_n_jobs())
    report = os.path.join(HERE, f"{NAME}_{'quick_' if quick else ''}report.md")
    write_report(results, datasets, quick, n_folds, report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help=f"the {len(BINARY_DATASETS)} two-class datasets, {N_FOLDS}-fold")
    parser.add_argument("--n-jobs", default="1",
                        help="fits to run at the same time (default 1); capped at the available cores "
                             "unless given as 'N!'")
    args = parser.parse_args()
    N_JOBS = args.n_jobs
    main(quick=not args.full)
