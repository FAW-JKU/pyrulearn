"""
demos/criteria_vs_heuristics.py
===============================

The same heuristic under different strategies of learning a model rule by
rule. Right after its default rule, `ENDER`'s criteria for growing a rule
*are* classical heuristics (`demos/loss_heuristics.py`): for the logistic
loss, the gradient (GD) ranks rules as weighted relative accuracy, the
gradient-boosting (GB) and Newton criteria as Klösgen's quality function
``sqrt(p + n) * (p / (p + n) - P / (P + N))``, and the constant step (CS)
as a cost measure ``a p - b n``, with ``a`` the decrease of the loss on a
covered positive and ``b`` its increase on a covered negative. This demo
holds such a heuristic fixed and varies only the strategy:

- **covering** -- `SeCo`, removing every covered example
  (`RemovalCovering`), the heuristic as the objective of a hill-climbing
  rule search, no pruning;
- **weighted covering** -- `SeCo` with CN2-SD's multiplicative
  reweighting (`WeightedCovering(MultiplicativeReweighting(0.5),
  CoveredAtLeast(5))`);
- **boosting with the heuristic** -- `ENDER` (logistic loss) whose rules
  are grown with the heuristic on gradient-weighted coverage
  (`HeuristicCriterion`): every example weighs the magnitude of its
  gradient, rescaled so that each class keeps its number of examples, so
  that the first round scores the plain counts;
- **boosting with the criterion** -- `ENDER` with the loss's own criterion
  that equals the heuristic in the first round (WRA: GD; Klösgen: GB and
  Newton; cost measure: CS).

Covering and weighted covering find their own number of rules; the two
boosting strategies are fit once per fold with `MAX_RULES` rules and
scored after each number of rules of `STAGES` (`LinearRuleModel.staged`).
All `ENDER` configurations share its defaults otherwise (shrinkage 0.1,
subsample 0.25, no L2 penalty), all searches are `ENDER`'s own greedy hill
climbing.

The comparisons: covering vs. boosting with the heuristic shows what the
strategy contributes with the objective held fixed; boosting with the
heuristic vs. with the criterion whether the equivalence of the first
round carries over to the later ones, where the criteria score weighted
coverage in their own way.

Averages over the datasets: accuracies as arithmetic means, the numbers
of rules and conditions as shifted geometric means, ``exp(mean(log(x +
1))) - 1``, as in the other demos.

Run: `python demos/criteria_vs_heuristics.py` with no arguments is the
**quick** default (`QUICK_DATASETS`, `QUICK_FOLDS`-fold); its report goes to
``criteria_vs_heuristics_quick_report.md`` and is not checked in.
`--full` runs the 44 two-class datasets of
`demos/seco_learners_comparison.py`, `N_FOLDS`-fold, and writes
``criteria_vs_heuristics_report.md``. Needs the `experiments` extra.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from seco_learners_comparison import BINARY_DATASETS
from pyrulearn.data.discretization import TreeDiscretizer
from pyrulearn.evaluation import RuleStats
from pyrulearn.experiments.catalog import Catalog
from pyrulearn.experiments.report import format_accuracy, render_setup_section
from pyrulearn.experiments.runner import run_cv
from pyrulearn.heuristics import Precision, RuleHeuristic, Support, WeightedGain, WRAcc
from pyrulearn.learners.base import NativeRuleLearner
from pyrulearn.learners.boosting import (
    ENDER, ConstantStep, Gradient, GradientBoosting, HeuristicCriterion, LogisticLoss, Newton,
)
from pyrulearn.learners.seco import (
    CoveredAtLeast, HillClimbing, MultiplicativeReweighting, RemovalCovering, SeCo, SingleRuleLearner,
    WeightedCovering,
)

RANDOM_STATE = 0
N_FOLDS = 10
MAX_INTERVALS = 8
FIT_TIMEOUT = 1800.0
QUICK_DATASETS = ["breast-cancer", "diabetes", "tic-tac-toe", "credit-approval", "SPECT"]
QUICK_FOLDS = 3
BETA = 0.2                      # ENDER's default constant step
MAX_RULES = 500
STAGES = [0, 10, 25, 50, 100, 250, 500]
TABLE_STAGES = [10, 100, 500]
GEO_SHIFT = 1.0

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "criteria_vs_heuristics"
CACHE_DIR = os.path.join(HERE, f"_{NAME}_cache")
PLOTS_DIR = os.path.join(HERE, f"{NAME}_plots")

# fits run at the same time (`run_cv`'s `n_jobs`; "N!" forces N past the available cores); set by --n-jobs
N_JOBS = "1"


def _n_jobs():
    return N_JOBS if N_JOBS.endswith("!") else int(N_JOBS)


# -- heuristics ------------------------------------------------------------------

class Power(RuleHeuristic):
    """``base ** exponent`` -- the square root of `Support` is the weight of
    Klösgen's quality function (as in `demos/refinement_heuristics.py`)."""

    def __init__(self, base: RuleHeuristic, exponent: float):
        self.base = base
        self.exponent = exponent

    def score(self, stats: RuleStats) -> float:
        return float(self.base.score(stats)) ** self.exponent

    def batch_score(self, stats: RuleStats) -> np.ndarray:
        return np.asarray(self.base.batch_score(stats), dtype=float) ** self.exponent

    def __repr__(self) -> str:
        return f"Power({self.base!r}, {self.exponent!r})"


def _step_costs(prior, beta: float):
    """For the logistic loss at the default rule's margin ``ln(pi / (1 -
    pi))``: the decrease ``a`` of the loss on a positive and its increase
    ``b`` on a negative when the margin rises by `beta`."""
    prior = np.clip(np.asarray(prior, dtype=float), 1e-12, 1 - 1e-12)
    f0 = np.log(prior / (1.0 - prior))
    a = np.logaddexp(0.0, -f0) - np.logaddexp(0.0, -f0 - beta)
    b = np.logaddexp(0.0, f0 + beta) - np.logaddexp(0.0, f0)
    return a, b


class StepCost(RuleHeuristic):
    """The cost measure ``a p - b n`` that `ConstantStep(beta)` of the
    logistic loss equals right after the default rule, with ``a`` and ``b``
    from the class prior of the rule's frame (`_step_costs`)."""

    def __init__(self, beta: float = BETA):
        self.beta = beta

    def score(self, stats: RuleStats) -> float:
        total = stats.tp + stats.fn + stats.fp + stats.tn
        a, b = _step_costs((stats.tp + stats.fn) / total if total > 0 else 0.5, self.beta)
        return float(a * stats.tp - b * stats.fp)

    def batch_score(self, stats: RuleStats) -> np.ndarray:
        tp, fp, fn, tn = (np.asarray(v, dtype=float) for v in (stats.tp, stats.fp, stats.fn, stats.tn))
        total = tp + fn + fp + tn
        with np.errstate(divide="ignore", invalid="ignore"):
            prior = np.where(total > 0, (tp + fn) / total, 0.5)
        a, b = _step_costs(prior, self.beta)
        return a * tp - b * fp

    def __repr__(self) -> str:
        return f"StepCost(beta={self.beta!r})"


#: the heuristics, by the name used in the report, and the criteria that equal them in the first round
HEURISTICS = {
    "WRA": (lambda: WRAcc(), {"GD": Gradient}),
    "Klösgen": (lambda: WeightedGain(Power(Support(), 0.5), Precision()),
                {"GB": GradientBoosting, "Newton": Newton}),
    "cost measure": (lambda: StepCost(BETA), {"CS": lambda: ConstantStep(BETA)}),
}
#: the strategies that use the heuristic itself
STRATEGIES = ["covering", "weighted covering", "boosting"]


def config_name(heuristic: str, strategy: str) -> str:
    return f"{heuristic} / {strategy}"


CONFIGS = ([config_name(h, s) for h in HEURISTICS for s in STRATEGIES]
           + [config_name(h, f"boosting, {c}") for h, (_, criteria) in HEURISTICS.items() for c in criteria])


# -- learners ------------------------------------------------------------------------

class StagedBoosting(NativeRuleLearner):
    """`ENDER` (logistic loss) with `MAX_RULES` rules, its rules grown with a
    heuristic on weighted coverage or with a criterion of the loss;
    `measure` scores it after each number of rules of `STAGES`."""

    def __init__(self, heuristic: str, criterion: str = ""):
        self.heuristic = heuristic
        self.criterion = criterion

    @property
    def display_name(self) -> str:
        return config_name(self.heuristic, f"boosting, {self.criterion}" if self.criterion else "boosting")

    def _method(self):
        make, criteria = HEURISTICS[self.heuristic]
        if self.criterion:
            return criteria[self.criterion]()
        # the cost measure estimates the loss reduction itself (0 for a rule that changes nothing),
        # the others are compared with the universal rule
        heuristic = make()
        return HeuristicCriterion(heuristic, relative=not isinstance(heuristic, StepCost))

    def _provenance_params(self):
        # its cached results hold the measures of every stage: other stages mean fitting it again
        return {"heuristic": self.heuristic, "criterion": self.criterion, "method": repr(self._method()),
                "max_rules": MAX_RULES, "stages": STAGES, "random_state": RANDOM_STATE}

    def fit(self, data):
        return ENDER(n_rules=MAX_RULES, loss=LogisticLoss(), method=self._method(),
                     random_state=RANDOM_STATE).fit(data)


class Covering(NativeRuleLearner):
    """`SeCo` with the heuristic as the objective of a hill-climbing search,
    covering by removal or by CN2-SD's multiplicative reweighting."""

    def __init__(self, heuristic: str, strategy: str):
        self.heuristic = heuristic
        self.strategy = strategy

    @property
    def display_name(self) -> str:
        return config_name(self.heuristic, self.strategy)

    def _provenance_params(self):
        return {"heuristic": self.heuristic, "strategy": self.strategy, "objective": repr(self._objective()),
                "random_state": RANDOM_STATE}

    def _objective(self):
        return HEURISTICS[self.heuristic][0]()

    def fit(self, data):
        covering = (RemovalCovering() if self.strategy == "covering"
                    else WeightedCovering(MultiplicativeReweighting(0.5), CoveredAtLeast(5)))
        srl = SingleRuleLearner(heuristic=self._objective(), search=HillClimbing())
        return SeCo(single_rule_learner=srl, covering=covering, random_state=RANDOM_STATE).fit(data)


def build_learners():
    learners = []
    for h, (_, criteria) in HEURISTICS.items():
        learners += [Covering(h, "covering"), Covering(h, "weighted covering"), StagedBoosting(h)]
        learners += [StagedBoosting(h, c) for c in criteria]
    return learners


# -- measures ------------------------------------------------------------------------

def _sizes(rules):
    rules = [r for r in rules if r.length() > 0]
    return len(rules), int(sum(r.length() for r in rules))


def measure(model, test_rep) -> dict:
    """Per stage of a boosted model, or once for a covering one (stage
    -1): accuracy and the numbers of rules and conditions (the default
    rule not counted)."""
    y = np.asarray(test_rep.y)
    out = {}
    if hasattr(model, "staged") and getattr(model, "stages", None) is not None:
        for n in STAGES:
            prefix = model.staged(n)
            out[f"accuracy@{n}"] = float(np.mean(np.asarray(prefix.predict(test_rep)) == y))
            out[f"rules@{n}"], out[f"conditions@{n}"] = _sizes(prefix.rules)
    else:
        out["accuracy@-1"] = float(np.mean(np.asarray(model.predict(test_rep)) == y))
        out["rules@-1"], out["conditions@-1"] = _sizes(model.rules)
    return out


def stages_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, fold, configuration, stage); stage -1 for the
    covering strategies."""
    rows = []
    for _, r in results.iterrows():
        if isinstance(r.get("error"), str):
            continue
        heuristic, strategy = r["learner"].split(" / ")
        for n in ([-1] if not math.isnan(r.get("accuracy@-1", float("nan"))) else STAGES):
            rows.append({"dataset": r["dataset"], "fold": r["fold"], "learner": r["learner"],
                         "heuristic": heuristic, "strategy": strategy, "stage": n,
                         "accuracy": r.get(f"accuracy@{n}"), "n_rules": r.get(f"rules@{n}"),
                         "n_conditions": r.get(f"conditions@{n}")})
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and stage: accuracy as the arithmetic mean over the
    datasets (of the means over the folds), rules and conditions as shifted
    geometric means."""
    per_dataset = table.groupby(["learner", "stage", "dataset"])[["accuracy", "n_rules", "n_conditions"]].mean()
    out = per_dataset[["accuracy"]].groupby(["learner", "stage"]).mean()
    sizes = np.exp(np.log(per_dataset[["n_rules", "n_conditions"]] + GEO_SHIFT)
                   .groupby(["learner", "stage"]).mean()) - GEO_SHIFT
    return out.join(sizes)


# -- report ----------------------------------------------------------------------------

def _description(datasets, quick: bool, n_folds: int) -> str:
    mode = ("**Quick run** -- a fast sanity check, the default with no arguments. Full run: "
            f"`python demos/{NAME}.py --full`.\n\n" if quick else
            f"**Full run.** Quick sanity check instead: `python demos/{NAME}.py`.\n\n")
    pairs = "; ".join(f"{h}: {', '.join(c)}" for h, (_, c) in HEURISTICS.items())
    return f"""\
{mode}Each heuristic under four strategies: covering (removal), weighted covering (CN2-SD's
multiplicative reweighting, gamma 0.5, until every positive is covered five times), boosting with
the heuristic on gradient-weighted coverage, and boosting with the criteria of the logistic loss
that equal the heuristic right after the default rule ({pairs}). The cost measure is
a p - b n with the loss changes of a constant step of {BETA} at the default rule's margin.

Boosting: `ENDER` with the logistic loss, fit once per fold with {MAX_RULES} rules and scored after
{', '.join(map(str, STAGES))} rules (stage 0: the default rule alone); otherwise ENDER's defaults
(shrinkage 0.1, subsample 0.25, no L2 penalty). All rule searches: hill climbing, no pruning.

Averages over the datasets: accuracies as arithmetic means of the means over the folds; rules and
conditions as shifted geometric means, exp(mean(log(x + 1))) - 1.

{len(datasets)} two-class datasets: {', '.join(f'`{d.name}`' for d in datasets)}. Protocol: {n_folds}-fold
stratified cross-validation, one `DataSpec` per training fold
(`TreeDiscretizer(max_intervals={MAX_INTERVALS})`). Each fit is capped at {FIT_TIMEOUT:.0f}s.
"""


def _summary_table(summ: pd.DataFrame) -> list:
    L = ["## Summary\n\nPer heuristic and strategy: accuracy (conditions) of covering and weighted "
         "covering, and of the boosted models after " + ", ".join(map(str, TABLE_STAGES)) + " rules.\n\n"]
    L.append("| heuristic | strategy | rules | accuracy | conditions |\n|---|---|--:|--:|--:|\n")
    names = summ.index.get_level_values(0)
    for name in CONFIGS:
        if name not in names:
            continue
        heuristic, strategy = name.split(" / ")
        m = summ.loc[name]
        for n in ([-1] if -1 in m.index else TABLE_STAGES):
            rules = f"{m.loc[n, 'n_rules']:.1f}" if n == -1 else str(n)
            L.append(f"| {heuristic} | {strategy} | {rules} | {format_accuracy(m.loc[n, 'accuracy'])} | "
                     f"{m.loc[n, 'n_conditions']:.1f} |\n")
    L.append("\nRules: for covering, the number found (shifted geometric mean); for boosting, the number of "
             "rounds. Conditions: shifted geometric mean.\n\n")
    return L


def _plots(summ: pd.DataFrame, quick: bool) -> list:
    """One panel per heuristic: accuracy against the number of conditions."""
    path = os.path.join(PLOTS_DIR, f"{NAME}{'_quick' if quick else ''}.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig, axes = plt.subplots(1, len(HEURISTICS), figsize=(4.4 * len(HEURISTICS), 3.6), squeeze=False)
        names = summ.index.get_level_values(0)
        for ax, (h, (_, criteria)) in zip(axes[0], HEURISTICS.items()):
            for strategy, marker in (("covering", "s"), ("weighted covering", "D")):
                name = config_name(h, strategy)
                if name in names:
                    m = summ.loc[(name, -1)]
                    ax.plot([m["n_conditions"]], [m["accuracy"]], marker, markersize=7, label=strategy)
            for strategy in ["boosting"] + [f"boosting, {c}" for c in criteria]:
                name = config_name(h, strategy)
                if name in names:
                    m = summ.loc[name]
                    stages = [n for n in STAGES if n > 0]
                    ax.plot(m.loc[stages, "n_conditions"], m.loc[stages, "accuracy"], "-o", markersize=3,
                            label="boosting, heuristic" if strategy == "boosting" else strategy)
            ax.set_xscale("log")
            ax.set_title(h)
            ax.set_xlabel("conditions (geometric mean)")
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7)
        axes[0][0].set_ylabel("mean test accuracy")
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"Plot   -> {path}")
        return [f"![accuracy vs. size]({os.path.basename(PLOTS_DIR)}/{os.path.basename(path)})\n\n"]
    except Exception as e:  # noqa: BLE001 -- a plot failure shouldn't sink the rest of the report
        print(f"Plot skipped: {type(e).__name__}: {e}")
        return []


def write_report(results: pd.DataFrame, datasets, quick: bool, n_folds: int, report_path: str) -> None:
    L = ["# Criteria vs. heuristics: one objective, four strategies\n\n"]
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
    L += _summary_table(summ)
    L += _plots(summ, quick)
    L.append("## Per stage\n\n| heuristic | strategy | stage | accuracy | rules (geo.) | conditions (geo.) |\n"
             "|---|---|--:|--:|--:|--:|\n")
    for name in CONFIGS:
        if name not in summ.index.get_level_values(0):
            continue
        heuristic, strategy = name.split(" / ")
        for n, m in summ.loc[name].iterrows():
            L.append(f"| {heuristic} | {strategy} | {'-' if n == -1 else n} | {format_accuracy(m['accuracy'])} | "
                     f"{m['n_rules']:.1f} | {m['n_conditions']:.1f} |\n")
    L.append("\n## Per dataset (mean across folds; boosting after " + str(MAX_RULES) + " rules)\n\n"
             "| dataset | learner | accuracy | conditions |\n|---|---|--:|--:|\n")
    last = table[table["stage"].isin([-1, MAX_RULES])].groupby(["dataset", "learner"])[
        ["accuracy", "n_conditions"]].mean()
    for (dataset, learner), m in last.iterrows():
        L.append(f"| {dataset} | {learner} | {format_accuracy(m['accuracy'])} | {m['n_conditions']:.1f} |\n")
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
