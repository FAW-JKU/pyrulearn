"""
demos/rule_boosting.py
======================

Rule boosting from three angles, computed in one run: the three parts
share their fits, so that a configuration that appears in several of them
(ENDER with the logistic loss and a criterion of its own) is fit only once
per fold and reported with the same numbers everywhere. Cross-validated
through `pyrulearn.experiments.runner.run_cv`.

- **Part 1 -- model vs. rule weighting.** Two ways to learn a weighted
  ensemble of rules, compared by accuracy against the number of rules, on
  the multi-class and two-class datasets of `demos/base_vs_composite.py`.
  *Model weighting*: `AdaBoost` (SAMME) over concept sets learned
  one-vs-rest (`OneVsRest`) by `Pypper`, `PFossil` or `PFoil` -- every
  member a whole rule set, the members voting with weights; each fit is
  scored with two votes: a member whose rules don't cover an example
  abstains (as in `demos/base_vs_composite.py`; examples no member covers
  go to the majority class), or it votes for its default class too.
  *Rule weighting*: `Slipper`, `ENDER` (its defaults: logistic loss,
  constant step) and `Boomer` (logistic loss, Newton steps, L2 penalty) --
  every round adds one rule with a weight, and a prediction sums the
  weights of the covering rules, which is unique to rule learning, as a
  rule abstains where it doesn't cover an example. AdaBoost doesn't stop
  early: where SAMME would stop, the example weights are reset to those of
  a bootstrap sample, and boosting goes on until it has all its members.
- **Part 2 -- losses and criteria.** `ENDER` with each loss
  (`BoostingLoss`: logistic, exponential, sigmoid) and each impurity
  criterion that applies (`ConstantStep` CS, `Gradient` GD,
  `GradientBoosting` GB, `Newton` NT, `Simultaneous` SM), on the two-class
  datasets. NT needs a convex loss, SM the exponential loss: 12
  combinations. The loss is what the model minimizes and gives a rule its
  weight; the criterion is how a candidate rule's reduction of the loss is
  estimated while it is grown. Measured per stage: accuracy, the log-loss
  (common to all), and the configuration's own loss relative to its
  default rule's.
- **Part 3 -- one heuristic, four strategies.** Right after the default
  rule, ENDER's criteria of the logistic loss *are* classical heuristics
  (`demos/loss_heuristics.py`): GD ranks rules as weighted relative
  accuracy, GB and NT as Klösgen's quality function, CS as a cost measure
  ``a p - b n``. Each such heuristic under covering (`SeCo`, removal),
  weighted covering (CN2-SD's multiplicative reweighting, gamma 0.5, until
  every positive is covered five times), boosting with the heuristic on
  gradient-weighted coverage (`HeuristicCriterion`), and boosting with the
  criterion that equals it in the first round -- the last taken from
  part 2.

All `ENDER` configurations share its defaults otherwise (shrinkage 0.1,
subsample 0.25, no L2 penalty, its own greedy hill climbing); all covering
searches are hill climbing without pruning. Every boosting learner is fit
once per fold at its largest size and scored after each number of rounds
of its stages (`LinearRuleModel.staged`, `EnsembleModel.staged`):
boosting never changes earlier rounds, so these are the models a fit with
fewer rounds builds. A round is a member for AdaBoost, a rule for `ENDER`
and `Boomer`, and a rule per class for `Slipper`.

Sizes count the rules with at least one condition (a default rule is not
counted) and their conditions. Averages over the datasets: accuracies and
losses as arithmetic means of the means over the folds, the numbers of
rules and conditions as shifted geometric means,
``exp(mean(log(x + 1))) - 1``.

Run: `python demos/rule_boosting.py` with no arguments is the **quick**
default (a few datasets, `QUICK_FOLDS`-fold); its report goes to
``rule_boosting_quick_report.md`` and is not checked in. `--full` runs the
25 multi-class and 44 two-class datasets, `N_FOLDS`-fold, and writes
``rule_boosting_report.md``. Needs the `experiments` extra.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from base_vs_composite import BINARY_DATASETS, FULL_DATASETS
from pyrulearn.data.discretization import TreeDiscretizer
from pyrulearn.evaluation import RuleStats
from pyrulearn.experiments.catalog import Catalog
from pyrulearn.experiments.report import (
    format_accuracy, format_mean_count, render_results_table, render_setup_section,
)
from pyrulearn.experiments.runner import run_cv
from pyrulearn.experiments.stats import mean_rank
from pyrulearn.heuristics import Precision, RuleHeuristic, Support, WeightedGain, WRAcc
from pyrulearn.learners.base import NativeRuleLearner
from pyrulearn.learners.boosting import (
    ENDER, AdaBoost, Boomer, ConstantStep, ExponentialLoss, Gradient, GradientBoosting, HeuristicCriterion,
    LogisticLoss, Newton, SigmoidLoss, Simultaneous, Slipper,
)
from pyrulearn.learners.multiclass import OneVsRest
from pyrulearn.learners.seco import (
    CoveredAtLeast, HillClimbing, MultiplicativeReweighting, PFoil, PFossil, Pypper, RemovalCovering, SeCo,
    SingleRuleLearner, WeightedCovering,
)

RANDOM_STATE = 0
N_FOLDS = 10
MAX_INTERVALS = 8
FIT_TIMEOUT = 1800.0
#: the largest dataset, with a longer cap per fit
LONG_DATASETS = ["letter"]
LONG_FIT_TIMEOUT = 3600.0
QUICK_MULTICLASS = ["car", "zoo", "primary-tumor"]
QUICK_BINARY = ["breast-cancer", "diabetes", "tic-tac-toe", "credit-approval", "SPECT"]
QUICK_FOLDS = 3

MAX_RULES = 500
BETA = 0.2                      # ENDER's default constant step
BOOSTING_STAGES = [0, 10, 25, 50, 100, 250, 500]
TABLE_STAGES = [10, 100, 500]
GEO_SHIFT = 1.0

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "rule_boosting"
CACHE_DIR = os.path.join(HERE, f"_{NAME}_cache")
PLOTS_DIR = os.path.join(HERE, f"{NAME}_plots")

# fits run at the same time (`run_cv`'s `n_jobs`; "N!" forces N past the available cores); set by --n-jobs
N_JOBS = "1"


def _n_jobs():
    return N_JOBS if N_JOBS.endswith("!") else int(N_JOBS)


# -- heuristics (part 3) ----------------------------------------------------------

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


# -- configurations ------------------------------------------------------------------

#: the losses and criteria of ENDER, by the names used in the report
LOSSES = {"logistic": LogisticLoss, "exponential": ExponentialLoss, "sigmoid": SigmoidLoss}
CRITERIA = {"CS": lambda: ConstantStep(BETA), "GD": Gradient, "GB": GradientBoosting, "NT": Newton,
            "SM": Simultaneous}
#: part 2: the combinations that exist -- NT needs a convex loss, SM the exponential loss
LOSS_CONFIGS = [(loss, criterion) for loss in LOSSES for criterion in CRITERIA
                if not (criterion == "NT" and loss == "sigmoid")
                and not (criterion == "SM" and loss != "exponential")]
#: part 3: the heuristics, and the criteria of the logistic loss that equal them after the default rule
HEURISTICS = {
    "WRA": (lambda: WRAcc(), ["GD"]),
    "Klösgen": (lambda: WeightedGain(Power(Support(), 0.5), Precision()), ["GB", "NT"]),
    "cost measure": (lambda: StepCost(BETA), ["CS"]),
}
COVERING_STRATEGIES = ["covering", "weighted covering"]


def _boosted(base, n):
    return AdaBoost(OneVsRest(base()), n_estimators=n, early_stopping=False)


#: part 1: the learners of their own, by name -> (strategy, the learner at `n` rounds, its stages)
WEIGHTING = {
    "AdaBoost:Pypper": ("model weighting", lambda n: _boosted(Pypper, n), [1, 5, 10, 25]),
    "AdaBoost:PFossil": ("model weighting", lambda n: _boosted(PFossil, n), [1, 5, 10, 25]),
    "AdaBoost:PFoil": ("model weighting", lambda n: _boosted(PFoil, n), [1, 5, 10, 25]),
    "Slipper": ("rule weighting", lambda n: Slipper(n_rounds=n, random_state=RANDOM_STATE),
                [5, 10, 25, 50, 100]),
    "Boomer": ("rule weighting", lambda n: Boomer(n_rules=n, random_state=RANDOM_STATE), BOOSTING_STAGES),
}
def ender_name(loss: str, method: str) -> str:
    """The name of ENDER with a loss and a criterion (or "heuristic <h>")."""
    return f"ENDER {loss} / {method}"


#: part 1's ENDER: its defaults, the logistic loss with CS -- the same fit as in part 2
ENDER_DEFAULT = ender_name("logistic", "CS")
#: marks the curve of an AdaBoost fit scored with the members' defaults voting
DEFAULTS = " (defaults vote)"
#: part 1: curve -> (the fit it is scored from, strategy, the accuracy it reads, its stages)
CURVES = {}
for _name, (_strategy, _, _stages) in WEIGHTING.items():
    CURVES[_name] = (_name, _strategy, "accuracy", [s for s in _stages if s > 0])
    if _strategy == "model weighting":
        CURVES[_name + DEFAULTS] = (_name, _strategy, "accuracy_defaults", _stages)
    if _name == "Slipper":
        CURVES["ENDER"] = (ENDER_DEFAULT, "rule weighting", "accuracy", [s for s in BOOSTING_STAGES if s > 0])


# -- learners ------------------------------------------------------------------------

class Staged(NativeRuleLearner):
    """A part-1 learner (`WEIGHTING`), fit at the largest of its stages."""

    def __init__(self, name: str):
        self.name = name

    @property
    def display_name(self) -> str:
        return self.name

    def _provenance_params(self):
        # its cached results hold the measures of every stage: other stages mean fitting it again
        stages = WEIGHTING[self.name][2]
        return {"name": self.name, "stages": stages, "random_state": RANDOM_STATE, "early_stopping": False}

    def fit(self, data):
        _, make, stages = WEIGHTING[self.name]
        model = make(max(stages)).fit(data)
        model.stages_scored = stages
        model.losses_measured = False
        return model


class StagedENDER(NativeRuleLearner):
    """`ENDER` with `MAX_RULES` rules, one loss, and a criterion of the loss
    or (`heuristic`) a heuristic on gradient-weighted coverage."""

    def __init__(self, loss: str, criterion: str = "", heuristic: str = ""):
        self.loss = loss
        self.criterion = criterion
        self.heuristic = heuristic

    @property
    def display_name(self) -> str:
        return ender_name(self.loss, self.criterion or f"heuristic {self.heuristic}")

    def _method(self):
        if self.criterion:
            return CRITERIA[self.criterion]()
        # the cost measure estimates the loss reduction itself (0 for a rule that changes nothing),
        # the others are compared with the universal rule
        heuristic = HEURISTICS[self.heuristic][0]()
        return HeuristicCriterion(heuristic, relative=not isinstance(heuristic, StepCost))

    def _provenance_params(self):
        # its cached results hold the measures of every stage: other stages mean fitting it again
        return {"loss": self.loss, "method": repr(self._method()), "max_rules": MAX_RULES,
                "stages": BOOSTING_STAGES, "random_state": RANDOM_STATE}

    def fit(self, data):
        model = ENDER(n_rules=MAX_RULES, loss=LOSSES[self.loss](), method=self._method(),
                      random_state=RANDOM_STATE).fit(data)
        model.stages_scored = BOOSTING_STAGES
        model.losses_measured = True
        return model


class Covering(NativeRuleLearner):
    """`SeCo` with a heuristic as the objective of a hill-climbing search,
    covering by removal or by CN2-SD's multiplicative reweighting."""

    def __init__(self, heuristic: str, strategy: str):
        self.heuristic = heuristic
        self.strategy = strategy

    @property
    def display_name(self) -> str:
        return f"{self.strategy} / {self.heuristic}"

    def _objective(self):
        return HEURISTICS[self.heuristic][0]()

    def _provenance_params(self):
        return {"heuristic": self.heuristic, "strategy": self.strategy, "objective": repr(self._objective()),
                "random_state": RANDOM_STATE}

    def fit(self, data):
        covering = (RemovalCovering() if self.strategy == "covering"
                    else WeightedCovering(MultiplicativeReweighting(0.5), CoveredAtLeast(5)))
        srl = SingleRuleLearner(heuristic=self._objective(), search=HillClimbing())
        return SeCo(single_rule_learner=srl, covering=covering, random_state=RANDOM_STATE).fit(data)


def weighting_learners():
    """Part 1, on every dataset: its own learners and ENDER's defaults."""
    return [Staged(name) for name in WEIGHTING] + [StagedENDER("logistic", "CS")]


def binary_learners():
    """Parts 2 and 3, on the two-class datasets only."""
    learners = [StagedENDER(loss, criterion) for loss, criterion in LOSS_CONFIGS
                if (loss, criterion) != ("logistic", "CS")]
    for h in HEURISTICS:
        learners += [Covering(h, s) for s in COVERING_STRATEGIES] + [StagedENDER("logistic", heuristic=h)]
    return learners


# -- measures ------------------------------------------------------------------------

def _sizes(rules):
    rules = [r for r in rules if r.length() > 0]
    return len(rules), int(sum(r.length() for r in rules))


def _prefix(model, n):
    """The model after `n` rounds -- for AdaBoost, which may have stopped
    early, at most its whole ensemble."""
    if hasattr(model, "members"):
        return model.staged(min(n, len(model.members)))
    return model.staged(n)


def measure(model, test_rep) -> dict:
    """Per stage of a boosted model, or once for a covering one (stage
    -1): accuracy and the numbers of rules and conditions; for an
    ensemble, the members and the accuracy with their defaults voting; for
    `ENDER` on two classes, the mean test value of each loss."""
    y = np.asarray(test_rep.y)
    out = {}
    stages = getattr(model, "stages_scored", None)
    if stages is None:
        out["accuracy@-1"] = float(np.mean(np.asarray(model.predict(test_rep)) == y))
        out["rules@-1"], out["conditions@-1"] = _sizes(model.rules)
        return out
    labels = list(getattr(model, "labels", []))
    losses = model.losses_measured and len(labels) == 2
    if losses:
        Y = np.zeros((len(y), 2))
        for k, label in enumerate(labels):
            Y[y == label, k] = 1.0
        d = np.ones(len(y))
    for n in stages:
        prefix = _prefix(model, n)
        out[f"accuracy@{n}"] = float(np.mean(np.asarray(prefix.predict(test_rep)) == y))
        out[f"rules@{n}"], out[f"conditions@{n}"] = _sizes(prefix.rules)
        if hasattr(prefix, "members"):
            out[f"members@{n}"] = len(prefix.members)
            prefix.abstain = False
            out[f"accuracy_defaults@{n}"] = float(np.mean(np.asarray(prefix.predict(test_rep)) == y))
        if losses:
            F = np.asarray(prefix.scores(test_rep), dtype=float)
            for name, loss in LOSSES.items():
                out[f"{name}_loss@{n}"] = float(loss().values(F, Y, d).mean())
    return out


def _failed(results: pd.DataFrame, learners) -> pd.DataFrame:
    part = results[results["learner"].isin(learners)]
    return part[part["error"].notna()].drop_duplicates(["dataset", "learner"])


def _summary(table: pd.DataFrame, means=("accuracy",)) -> pd.DataFrame:
    """Per learner and stage: `means` as arithmetic means over the datasets
    (of the means over the folds), rules and conditions as shifted
    geometric means."""
    per_dataset = table.groupby(["learner", "stage", "dataset"])[list(means) + ["n_rules", "n_conditions"]].mean()
    out = per_dataset[list(means)].groupby(["learner", "stage"]).mean()
    sizes = np.exp(np.log(per_dataset[["n_rules", "n_conditions"]] + GEO_SHIFT)
                   .groupby(["learner", "stage"]).mean()) - GEO_SHIFT
    return out.join(sizes)


def _failures(failed: pd.DataFrame, table: pd.DataFrame, what: str) -> list:
    if not len(failed):
        return []
    return ["Failed (a failed fold fails the whole cross-validation of that configuration on that dataset): "
            + ", ".join(f"`{r.dataset}` ({r.learner}: {r.error})" for r in failed.itertuples()) + ". "
            f"The summaries are on the {table['dataset'].nunique()} datasets on which every {what} completed.\n\n"]


def _save(fig, name: str, quick: bool, alt: str) -> list:
    import matplotlib.pyplot as plt
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, f"{NAME}{'_quick' if quick else ''}_{name}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Plot   -> {path}")
    return [f"![{alt}]({os.path.basename(PLOTS_DIR)}/{os.path.basename(path)})\n\n"]


def _plot(draw, name: str, quick: bool, alt: str) -> list:
    """`draw(plt)` returns a figure; a plot failure shouldn't sink the rest of the report."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return _save(draw(plt), name, quick, alt)
    except Exception as e:  # noqa: BLE001
        print(f"Plot skipped: {type(e).__name__}: {e}")
        return []


# -- part 1: model vs. rule weighting ------------------------------------------------

def weighting_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, fold, curve, number of rounds)."""
    rows = []
    for _, r in results.iterrows():
        for name, (fitted, strategy, key, stages) in CURVES.items():
            if fitted != r["learner"]:
                continue
            for n in stages:
                rows.append({"dataset": r["dataset"], "fold": r["fold"], "name": name, "strategy": strategy,
                             "rounds": n, "learner": f"{name}@{n}", "accuracy": r.get(f"{key}@{n}"),
                             "n_rules": r.get(f"rules@{n}"), "n_conditions": r.get(f"conditions@{n}"),
                             "members": r.get(f"members@{n}", np.nan), "error": r["error"]})
    return pd.DataFrame(rows)


def part_weighting(results, multiclass, binary, quick) -> list:
    learners = {fitted for fitted, *_ in CURVES.values()}
    var = weighting_table(results[results["learner"].isin(learners)])
    failed = var[var["error"].notna()].drop_duplicates(["dataset", "name"])
    done = var[~var["dataset"].isin(failed["dataset"])]
    names = ", ".join(f"`{d.name}` ({d.n_classes})" for d in sorted(multiclass, key=lambda d: d.n_classes))
    stages = "; ".join(f"{name}: {', '.join(map(str, s))}" for name, (_, _, _, s) in CURVES.items()
                       if not name.endswith(DEFAULTS))
    L = ["# Part 1: Weighting models against weighting rules\n\n",
         f"On the {len(multiclass)} multi-class datasets ({names}) and the {len(binary)} two-class datasets. "
         f"Each learner is scored after each number of rounds: {stages}. **AdaBoost:...**: the members "
         f"vote without their defaults (a member whose rules don't cover an example abstains); "
         f"**AdaBoost:...{DEFAULTS}**: such a member votes for its default class, with its full weight. "
         f"ENDER: its defaults (logistic loss, CS), the fit `{ENDER_DEFAULT}` of part 2.\n\n"]
    if len(failed):
        L.append("Left out, as a fold failed: " + ", ".join(f"`{r.dataset}` ({r.name}: {r.error})"
                                                          for r in failed.itertuples())
                 + f". The summaries are on the {done['dataset'].nunique()} datasets on which every learner "
                 "completed.\n\n")
    means = done.groupby(["name", "rounds"])[["members", "n_rules", "accuracy"]].mean()
    L.append("## Weighting: accuracy against the number of rules\n\n"
             "| strategy | learner | rounds | members | rules | accuracy |\n|---|---|--:|--:|--:|--:|\n")
    for name, (_, strategy, _, stages) in CURVES.items():
        for n in stages:
            if (name, n) in means.index:
                m = means.loc[(name, n)]
                members = format_mean_count(m["members"]) if m["members"] == m["members"] else ""
                L.append(f"| {strategy} | {name} | {n} | {members} | {format_mean_count(m['n_rules'])} | "
                         f"{format_accuracy(m['accuracy'])} |\n")
    L.append("\nMembers: the AdaBoost members, on average -- fewer than the rounds only where even twice as "
             "many rounds didn't give members better than random guessing. Rules: arithmetic means here; "
             "the paper's figure takes shifted geometric means of the per-dataset table.\n\n")

    def draw(plt):
        from matplotlib.ticker import PercentFormatter
        fig, ax = plt.subplots(figsize=(8, 5))
        fits = list(dict.fromkeys(fitted for fitted, *_ in CURVES.values()))
        colors = dict(zip(fits, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
        for name, (fitted, strategy, _, _) in CURVES.items():
            if name not in means.index.get_level_values(0):
                continue
            m = means.loc[name]
            ax.plot(m["n_rules"], m["accuracy"], ":^" if name.endswith(DEFAULTS) else
                    "--o" if strategy == "model weighting" else "-s",
                    color=colors[fitted], markersize=4, label=f"{name} ({strategy})")
        ax.set_xscale("log")
        ax.set_xlabel("rules (log scale)")
        ax.set_ylabel("accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        return fig

    L += _plot(draw, "weighting", quick, "accuracy against the number of rules")
    top = done[done["rounds"] == done["name"].map(lambda n: max(CURVES[n][3]))]
    ranks = mean_rank(top.assign(learner=top["name"]), "accuracy")
    top_means = top.groupby("name")[["n_rules", "accuracy"]].mean()
    L.append("## Weighting: at the largest size\n\nEvery learner after its last round, sorted by mean rank "
             "(accuracy rank across datasets).\n\n| learner | strategy | rules | accuracy | mean rank |\n"
             "|---|---|--:|--:|--:|\n")
    for name in ranks.index:
        L.append(f"| {name} | {CURVES[name][1]} | {format_mean_count(top_means.loc[name, 'n_rules'])} | "
                 f"{format_accuracy(top_means.loc[name, 'accuracy'])} | {ranks[name]:.2f} |\n")
    L.append("\n## Weighting: per dataset (mean across folds)\n\n")
    L.append(render_results_table(var, ["accuracy", "n_rules"], group_by=["dataset", "learner"],
                                  include_overall=False))
    L.append("\n")
    return L


# -- part 2: losses and criteria ------------------------------------------------------

def loss_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, fold, configuration, stage)."""
    names = {ender_name(loss, c): (loss, c) for loss, c in LOSS_CONFIGS}
    rows = []
    for _, r in results[results["learner"].isin(names)].iterrows():
        if isinstance(r.get("error"), str):
            continue
        loss, criterion = names[r["learner"]]
        for n in BOOSTING_STAGES:
            own, base = r.get(f"{loss}_loss@{n}"), r.get(f"{loss}_loss@0")
            rows.append({"dataset": r["dataset"], "fold": r["fold"], "learner": f"{loss} / {criterion}",
                         "loss": loss, "criterion": criterion, "stage": n, "accuracy": r.get(f"accuracy@{n}"),
                         "n_rules": r.get(f"rules@{n}"), "n_conditions": r.get(f"conditions@{n}"),
                         "log_loss": r.get(f"logistic_loss@{n}"),
                         "relative_loss": own / base if base and base > 0 else np.nan})
    return pd.DataFrame(rows)


def part_losses(results, binary, quick) -> list:
    failed = _failed(results[results["dataset"].isin([d.name for d in binary])],
                     [ender_name(*c) for c in LOSS_CONFIGS])
    table = loss_table(results)
    table = table[table["dataset"].isin([d.name for d in binary]) & ~table["dataset"].isin(failed["dataset"])]
    configs = ", ".join(f"{loss} / {c}" for loss, c in LOSS_CONFIGS)
    L = ["# Part 2: Losses and criteria\n\n",
         f"`ENDER` with each loss and each impurity criterion ({len(LOSS_CONFIGS)} combinations: {configs}), "
         f"on the {len(binary)} two-class datasets, scored after {', '.join(map(str, BOOSTING_STAGES))} rules "
         "(stage 0: the default rule alone). CS: the loss change for a constant step of "
         f"{BETA}; GD: the gradient; GB: the gradient over the square root of the covered weight; NT "
         "(Newton): the gradient over the square root of the summed second derivative; SM: the exact "
         "reduction with the exact weight. Log-loss: the logistic loss at the model's scores, common to "
         "all; own loss: the configuration's loss relative to that of its default rule.\n\n"]
    L += _failures(failed, table, "configuration")
    summ = _summary(table, ("accuracy", "log_loss", "relative_loss"))
    L.append("## Losses: summary\n\nPer configuration, after " + ", ".join(map(str, TABLE_STAGES))
             + " rules: accuracy, log-loss and own loss.\n\n")
    L.append("| loss | criterion | " + " | ".join(f"accuracy@{n}" for n in TABLE_STAGES) + " | "
             + " | ".join(f"log-loss@{n}" for n in TABLE_STAGES) + " | "
             + " | ".join(f"own loss@{n}" for n in TABLE_STAGES) + f" | conditions@{TABLE_STAGES[-1]} |\n")
    L.append("|---|---|" + "--:|" * (3 * len(TABLE_STAGES) + 1) + "\n")
    present = summ.index.get_level_values(0)
    for loss, criterion in LOSS_CONFIGS:
        name = f"{loss} / {criterion}"
        if name not in present:
            continue
        m = summ.loc[name]
        cells = [format_accuracy(m.loc[n, "accuracy"]) for n in TABLE_STAGES]
        cells += [f"{m.loc[n, 'log_loss']:.4f}" for n in TABLE_STAGES]
        cells += [f"{m.loc[n, 'relative_loss']:.3f}" for n in TABLE_STAGES]
        cells.append(f"{m.loc[TABLE_STAGES[-1], 'n_conditions']:.1f}")
        L.append(f"| {loss} | {criterion} | " + " | ".join(cells) + " |\n")
    L.append("\nConditions: shifted geometric mean.\n\n")

    def draw(plt):
        from matplotlib.ticker import PercentFormatter
        measures = [("accuracy", "accuracy"), ("log_loss", "log-loss"), ("relative_loss", "own loss / default rule's")]
        fig, axes = plt.subplots(len(measures), len(LOSSES), figsize=(4.2 * len(LOSSES), 3.2 * len(measures)),
                                 squeeze=False, sharex=True)
        colors = dict(zip(CRITERIA, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
        stages = [n for n in BOOSTING_STAGES if n > 0]
        for j, loss in enumerate(LOSSES):
            for i, (col, label) in enumerate(measures):
                ax = axes[i][j]
                for l, criterion in LOSS_CONFIGS:
                    if l == loss and f"{l} / {criterion}" in present:
                        m = summ.loc[f"{l} / {criterion}"]
                        ax.plot(stages, m.loc[stages, col], "-o", markersize=3, color=colors[criterion],
                                label=criterion)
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
        return fig

    L += _plot(draw, "losses", quick, "losses and criteria over the number of rules")
    L.append("## Losses: ranks\n\n")
    for n in TABLE_STAGES:
        ranks = mean_rank(table[table["stage"] == n], "accuracy")
        L.append(f"Mean accuracy rank after {n} rules: "
                 + ", ".join(f"{name} {rank:.2f}" for name, rank in ranks.items()) + ".\n\n")
    L.append("## Losses: per stage\n\n| loss | criterion | rules | accuracy | log-loss | own loss | rules (geo.) | "
             "conditions (geo.) |\n|---|---|--:|--:|--:|--:|--:|--:|\n")
    for loss, criterion in LOSS_CONFIGS:
        name = f"{loss} / {criterion}"
        if name in present:
            for n in BOOSTING_STAGES:
                m = summ.loc[(name, n)]
                L.append(f"| {loss} | {criterion} | {n} | {format_accuracy(m['accuracy'])} | {m['log_loss']:.4f} | "
                         f"{m['relative_loss']:.3f} | {m['n_rules']:.1f} | {m['n_conditions']:.1f} |\n")
    L.append(f"\n## Losses: per dataset (mean across folds, after {MAX_RULES} rules)\n\n"
             "| dataset | learner | accuracy | log-loss | conditions |\n|---|---|--:|--:|--:|\n")
    last = table[table["stage"] == MAX_RULES].groupby(["dataset", "learner"])[
        ["accuracy", "log_loss", "n_conditions"]].mean()
    for (dataset, learner), m in last.iterrows():
        L.append(f"| {dataset} | {learner} | {format_accuracy(m['accuracy'])} | {m['log_loss']:.4f} | "
                 f"{m['n_conditions']:.1f} |\n")
    L.append("\n")
    return L


# -- part 3: one heuristic, four strategies --------------------------------------------

def _strategy_sources():
    """(heuristic, strategy) -> the learner it is read from, in report order."""
    out = {}
    for h, (_, criteria) in HEURISTICS.items():
        for s in COVERING_STRATEGIES:
            out[(h, s)] = f"{s} / {h}"
        out[(h, "boosting")] = ender_name("logistic", f"heuristic {h}")
        for c in criteria:
            out[(h, f"boosting, {c}")] = ender_name("logistic", c)
    return out


def strategy_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, fold, heuristic and strategy, stage); stage -1
    for the covering strategies."""
    rows = []
    for (h, strategy), source in _strategy_sources().items():
        for _, r in results[results["learner"] == source].iterrows():
            if isinstance(r.get("error"), str):
                continue
            covering = not math.isnan(r.get("accuracy@-1", float("nan")))
            for n in ([-1] if covering else BOOSTING_STAGES):
                rows.append({"dataset": r["dataset"], "fold": r["fold"], "learner": f"{h} / {strategy}",
                             "heuristic": h, "strategy": strategy, "stage": n,
                             "accuracy": r.get(f"accuracy@{n}"), "n_rules": r.get(f"rules@{n}"),
                             "n_conditions": r.get(f"conditions@{n}")})
    return pd.DataFrame(rows)


def part_strategies(results, binary, quick) -> list:
    sources = _strategy_sources()
    failed = _failed(results[results["dataset"].isin([d.name for d in binary])], set(sources.values()))
    table = strategy_table(results)
    table = table[table["dataset"].isin([d.name for d in binary]) & ~table["dataset"].isin(failed["dataset"])]
    pairs = "; ".join(f"{h}: {', '.join(c)}" for h, (_, c) in HEURISTICS.items())
    L = ["# Part 3: One heuristic, four strategies\n\n",
         f"On the {len(binary)} two-class datasets, each heuristic under four strategies: covering (removal), "
         "weighted covering (CN2-SD's multiplicative reweighting, gamma 0.5, until every positive is covered "
         "five times), boosting with the heuristic on gradient-weighted coverage, and boosting with the "
         f"criteria of the logistic loss that equal the heuristic right after the default rule ({pairs}; "
         f"the fits of part 2). The cost measure is a p - b n with the loss changes of a constant step of "
         f"{BETA} at the default rule's margin. All rule searches: hill climbing, no pruning.\n\n"]
    L += _failures(failed, table, "configuration")
    summ = _summary(table)
    present = summ.index.get_level_values(0)
    order = [f"{h} / {s}" for h, s in sources]
    L.append("## Strategies: summary\n\nPer heuristic and strategy: accuracy (conditions) of covering and "
             "weighted covering, and of the boosted models after " + ", ".join(map(str, TABLE_STAGES))
             + " rules.\n\n| heuristic | strategy | rules | accuracy | conditions |\n|---|---|--:|--:|--:|\n")
    for name in order:
        if name not in present:
            continue
        heuristic, strategy = name.split(" / ")
        m = summ.loc[name]
        for n in ([-1] if -1 in m.index else TABLE_STAGES):
            rules = f"{m.loc[n, 'n_rules']:.1f}" if n == -1 else str(n)
            L.append(f"| {heuristic} | {strategy} | {rules} | {format_accuracy(m.loc[n, 'accuracy'])} | "
                     f"{m.loc[n, 'n_conditions']:.1f} |\n")
    L.append("\nRules: for covering, the number found (shifted geometric mean); for boosting, the number of "
             "rounds. Conditions: shifted geometric mean.\n\n")

    def draw(plt):
        from matplotlib.ticker import PercentFormatter
        fig, axes = plt.subplots(1, len(HEURISTICS), figsize=(4.4 * len(HEURISTICS), 3.6), squeeze=False)
        stages = [n for n in BOOSTING_STAGES if n > 0]
        for ax, (h, (_, criteria)) in zip(axes[0], HEURISTICS.items()):
            for strategy, marker in (("covering", "s"), ("weighted covering", "D")):
                if f"{h} / {strategy}" in present:
                    m = summ.loc[(f"{h} / {strategy}", -1)]
                    ax.plot([m["n_conditions"]], [m["accuracy"]], marker, markersize=7, label=strategy)
            for strategy in ["boosting"] + [f"boosting, {c}" for c in criteria]:
                if f"{h} / {strategy}" in present:
                    m = summ.loc[f"{h} / {strategy}"]
                    ax.plot(m.loc[stages, "n_conditions"], m.loc[stages, "accuracy"], "-o", markersize=3,
                            label="boosting, heuristic" if strategy == "boosting" else strategy)
            ax.set_xscale("log")
            ax.set_title(h)
            ax.set_xlabel("conditions (geometric mean)")
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7)
        axes[0][0].set_ylabel("mean test accuracy")
        return fig

    L += _plot(draw, "strategies", quick, "accuracy against size per heuristic and strategy")
    L.append("## Strategies: per stage\n\n| heuristic | strategy | stage | accuracy | rules (geo.) | "
             "conditions (geo.) |\n|---|---|--:|--:|--:|--:|\n")
    for name in order:
        if name in present:
            heuristic, strategy = name.split(" / ")
            for n, m in summ.loc[name].iterrows():
                L.append(f"| {heuristic} | {strategy} | {'-' if n == -1 else n} | "
                         f"{format_accuracy(m['accuracy'])} | {m['n_rules']:.1f} | {m['n_conditions']:.1f} |\n")
    L.append(f"\n## Strategies: per dataset (mean across folds; boosting after {MAX_RULES} rules)\n\n"
             "| dataset | learner | accuracy | conditions |\n|---|---|--:|--:|\n")
    last = table[table["stage"].isin([-1, MAX_RULES])].groupby(["dataset", "learner"])[
        ["accuracy", "n_conditions"]].mean()
    for (dataset, learner), m in last.iterrows():
        L.append(f"| {dataset} | {learner} | {format_accuracy(m['accuracy'])} | {m['n_conditions']:.1f} |\n")
    L.append("\n")
    return L


# -- report ------------------------------------------------------------------------------

def _description(quick: bool, n_folds: int) -> str:
    mode = ("**Quick run** -- a fast sanity check, the default with no arguments. Full run: "
            f"`python demos/{NAME}.py --full`.\n\n" if quick else
            f"**Full run.** Quick sanity check instead: `python demos/{NAME}.py`.\n\n")
    return f"""\
{mode}Rule boosting in three parts, computed in one run: a configuration that appears in several parts
is fit once per fold, so that its numbers are the same in each (ENDER with the logistic loss and CS,
its defaults, appears in all three).

Boosting: every learner is fit once per fold at its largest size and scored after each number of
rounds of its stages (boosting never changes earlier rounds). `ENDER`: {MAX_RULES} rules, otherwise its
defaults (shrinkage 0.1, subsample 0.25, no L2 penalty). Sizes: the rules with at least one condition
(the default rule not counted) and their conditions.

Averages over the datasets: accuracies and losses as arithmetic means of the means over the folds;
rules and conditions as shifted geometric means, exp(mean(log(x + 1))) - 1, so that the large
datasets don't dominate (except where a table says otherwise).

Protocol: {n_folds}-fold stratified cross-validation, one `DataSpec` per training fold
(`TreeDiscretizer(max_intervals={MAX_INTERVALS})`). Each fit is capped at {FIT_TIMEOUT:.0f}s
({LONG_FIT_TIMEOUT:.0f}s for {', '.join(f'`{n}`' for n in LONG_DATASETS)}).
"""


def write_report(results, multiclass, binary, quick: bool, n_folds: int, report_path: str) -> None:
    L = ["# Rule boosting\n\n", render_setup_section(_description(quick, n_folds))]
    L.append(f"Two-class datasets: {', '.join(f'`{d.name}`' for d in binary)}.\n\n")
    L += part_weighting(results, multiclass, binary, quick)
    L += part_losses(results, binary, quick)
    L += part_strategies(results, binary, quick)
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(L)
    print(f"Report -> {report_path}")


def main(quick: bool = True) -> None:
    catalog = Catalog.default()
    multiclass = [d for d in catalog.select(names=QUICK_MULTICLASS if quick else FULL_DATASETS) if d.n_classes > 2]
    binary = [d for d in catalog.select(names=QUICK_BINARY if quick else BINARY_DATASETS) if d.n_classes == 2]
    n_folds = QUICK_FOLDS if quick else N_FOLDS
    common = dict(n_folds=n_folds, discretizer=TreeDiscretizer(max_intervals=MAX_INTERVALS),
                  random_state=RANDOM_STATE, cache_dir=CACHE_DIR, measure_fn=measure, n_jobs=_n_jobs())
    groups = [(weighting_learners() + binary_learners(), binary, FIT_TIMEOUT),
              (weighting_learners(), [d for d in multiclass if d.name not in LONG_DATASETS], FIT_TIMEOUT),
              (weighting_learners(), [d for d in multiclass if d.name in LONG_DATASETS], LONG_FIT_TIMEOUT)]
    runs = [run_cv(learners, datasets, fit_timeout=timeout, **common)
            for learners, datasets, timeout in groups if datasets]
    results = pd.concat(runs, ignore_index=True)
    report = os.path.join(HERE, f"{NAME}_{'quick_' if quick else ''}report.md")
    write_report(results, multiclass, binary, quick, n_folds, report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help=f"{len(FULL_DATASETS)} multi-class and {len(BINARY_DATASETS)} two-class "
                             f"datasets, {N_FOLDS}-fold")
    parser.add_argument("--n-jobs", default="1",
                        help="fits to run at the same time (default 1); capped at the available cores "
                             "unless given as 'N!'")
    args = parser.parse_args()
    N_JOBS = args.n_jobs
    main(quick=not args.full)
