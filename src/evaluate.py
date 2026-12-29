"""
Shared evaluation harness for every rung of the model ladder.

The contract a model must satisfy is one function:

    fit_predict(train_df, test_df) -> pd.Series   # scores aligned to test_df.index

The model computes scores and nothing else. This module owns the splitting,
the metrics, the results table and the figures, so that every rung is scored
the same way and its rows stay comparable.

Four evaluation regimes, all reported:

    random_cv      5-fold CV over rows. Variants from one gene land in both
                   train and test, so a model can reuse what it learned about
                   that gene. This is standard practice and what inflates
                   published numbers.
    gene_cv        5-fold CV over the precomputed gene_fold column, which is
                   gene-disjoint by construction. No test gene is ever seen in
                   training. This is what deployment looks like.
    random_holdout single split_random holdout, scored on `val`.
    gene_holdout   single split_gene holdout, scored on `val`.

Holdouts are scored on `val`, not `test`. The gene-disjoint `test` split is the
locked holdout and is opened once, at the end of the project (see README).
Pass evaluate_on="test" explicitly when that moment comes.

Metrics are threshold-free (ROC-AUC, PR-AUC) because every model here emits a
continuous score. Thresholding before scoring would discard the ranking these
metrics measure.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold

DATA_PATH = Path("data/processed/clinvar_missense.parquet")
RESULTS_CSV = Path("results/results.csv")
FIGURES_DIR = Path("results/figures")

SCHEMA = [
    "model",
    "regime",
    "fold",
    "roc_auc",
    "pr_auc",
    "base_rate",
    "n",
    "n_distinct_scores",
]

SEED = 42
N_FOLDS = 5


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def metrics(y, score) -> dict:
    """ROC-AUC, PR-AUC and the context needed to read them.

    base_rate is the no-skill value for PR-AUC, so the two must be read
    together: PR-AUC == base_rate means no skill, whatever the number looks
    like in isolation.

    n_distinct_scores exposes degenerate predictions. A constant score gives
    1, which is the visible proof that ROC-AUC 0.5 is structural rather than
    a coincidence.
    """
    y = np.asarray(y)
    score = np.asarray(score)

    if np.isnan(score).any():
        raise ValueError(
            f"{np.isnan(score).sum()} NaN scores: the model left some test rows "
            "unscored. Check the unseen-category fallback."
        )
    if len(np.unique(y)) < 2:
        raise ValueError("test rows contain a single class; AUC is undefined")

    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "base_rate": float(y.mean()),
        "n": int(len(y)),
        "n_distinct_scores": int(pd.Series(score).nunique()),
    }


def _row(model, regime, fold, y, score) -> dict:
    row = {"model": model, "regime": regime, "fold": fold}
    row.update(metrics(y, score))
    return row


# --------------------------------------------------------------------------
# regimes
# --------------------------------------------------------------------------
def score_split(df, fit_predict, model, split_col, evaluate_on="val", regime=None):
    """Score one named train/val/test split. Returns a single row."""
    train_df = df[df[split_col] == "train"]
    test_df = df[df[split_col] == evaluate_on]
    if train_df.empty or test_df.empty:
        raise ValueError(f"{split_col}=={evaluate_on!r} or 'train' selected no rows")

    score = fit_predict(train_df, test_df)
    return _row(model, regime or split_col, "all", test_df["label"], score)


def random_cv(df, fit_predict, model, n_folds=N_FOLDS, seed=SEED):
    """5-fold CV over rows. Genes are shared across folds.

    The parquet has no random-fold column -- split_random is a single holdout
    and gene_fold is gene-disjoint -- so the folds are generated here.
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(kf.split(df)):
        train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
        score = fit_predict(train_df, test_df)
        rows.append(_row(model, "random_cv", fold, test_df["label"], score))
    return rows


def gene_cv(df, fit_predict, model, fold_col="gene_fold"):
    """5-fold CV over gene_fold, which assigns whole genes to folds.

    Each fold is held out in turn, so no test gene appears in training.
    """
    rows = []
    for fold in sorted(df[fold_col].unique()):
        train_df = df[df[fold_col] != fold]
        test_df = df[df[fold_col] == fold]

        # The assertion the QC checklist calls non-negotiable, every fold.
        shared = set(train_df["gene"]) & set(test_df["gene"])
        assert not shared, f"fold {fold} leaks {len(shared)} genes into training"

        score = fit_predict(train_df, test_df)
        rows.append(_row(model, "gene_cv", int(fold), test_df["label"], score))
    return rows


def per_gene_auroc(test_df, score, min_per_class=5):
    """AUROC computed within each gene, over genes with enough of both classes.

    Overall AUROC can be high purely because a model learned which genes are
    mostly pathogenic. Within one gene that information is constant, so this
    measures whether the model distinguishes variants. A model scoring every
    variant in a gene identically gets 0.5 here by construction.
    """
    tmp = test_df[["gene", "label"]].copy()
    tmp["score"] = np.asarray(score)

    out = {}
    for gene, g in tmp.groupby("gene"):
        if (g["label"] == 1).sum() >= min_per_class and (
            g["label"] == 0
        ).sum() >= min_per_class:
            out[gene] = roc_auc_score(g["label"], g["score"])
    return pd.Series(out, name="per_gene_auroc").sort_values()


# --------------------------------------------------------------------------
# results table
# --------------------------------------------------------------------------
def append_results(rows, path=RESULTS_CSV):
    """Append rows to the results CSV, replacing any (model, regime, fold) match.

    Re-running a model overwrites its own rows instead of duplicating them.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    new = pd.DataFrame(rows)[SCHEMA]
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    # fold mixes ints and "all", so it round-trips through CSV as a string.
    # Without this cast the int 0 and the string "0" are different keys and
    # re-running a model appends duplicate rows instead of replacing them.
    new["fold"] = new["fold"].astype(str)
    new = new.drop_duplicates(["model", "regime", "fold"], keep="last")
    new = new.sort_values(["model", "regime", "fold"]).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def summarize(path=RESULTS_CSV):
    """Mean and standard deviation per (model, regime), across folds."""
    df = pd.read_csv(path)
    g = df.groupby(["model", "regime"])
    return pd.DataFrame(
        {
            "roc_auc": g["roc_auc"].mean(),
            "roc_auc_sd": g["roc_auc"].std().fillna(0.0),
            "pr_auc": g["pr_auc"].mean(),
            "pr_auc_sd": g["pr_auc"].std().fillna(0.0),
            "base_rate": g["base_rate"].mean(),
            "n_folds": g.size(),
        }
    ).reset_index()


def to_markdown(path=RESULTS_CSV) -> str:
    """Render the results CSV as a markdown table for the README."""
    s = summarize(path)
    lines = ["| Model | Regime | ROC-AUC | PR-AUC | Base rate | Folds |",
             "|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        roc = f"{r.roc_auc:.3f}" + (f" ± {r.roc_auc_sd:.3f}" if r.n_folds > 1 else "")
        pr = f"{r.pr_auc:.3f}" + (f" ± {r.pr_auc_sd:.3f}" if r.n_folds > 1 else "")
        lines.append(
            f"| {r.model} | {r.regime} | {roc} | {pr} | {r.base_rate:.3f} | {int(r.n_folds)} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def plot_curves(df, fit_predict, model, evaluate_on="val", outdir=FIGURES_DIR):
    """ROC and PR curves, random holdout against gene-disjoint holdout.

    The gap between the two curves is the gene-identity confound.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    panels = {}
    for regime, split_col in [("random", "split_random"), ("gene-disjoint", "split_gene")]:
        train_df = df[df[split_col] == "train"]
        test_df = df[df[split_col] == evaluate_on]
        panels[regime] = (test_df["label"].to_numpy(),
                          np.asarray(fit_predict(train_df, test_df)))

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = {"random": "#C44E52", "gene-disjoint": "#4C72B0"}

    for regime, (y, score) in panels.items():
        fpr, tpr, _ = roc_curve(y, score)
        ax_roc.plot(fpr, tpr, color=colors[regime], lw=2,
                    label=f"{regime} (AUC {roc_auc_score(y, score):.3f})")

        precision, recall, _ = precision_recall_curve(y, score)
        ax_pr.plot(recall, precision, color=colors[regime], lw=2,
                   label=f"{regime} (AP {average_precision_score(y, score):.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="chance")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")

    base = panels["random"][0].mean()
    ax_pr.axhline(base, color="k", ls="--", lw=1, alpha=0.5,
                  label=f"chance ({base:.3f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")

    for ax in (ax_roc, ax_pr):
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

    fig.suptitle(f"{model}: random vs gene-disjoint evaluation", fontsize=12)
    fig.tight_layout()

    out = outdir / f"{model}_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def run_all(df, fit_predict, model, evaluate_on="val", plot=True, write=True):
    """Run every regime, print the rows, append to the CSV and draw the figure."""
    rows = []
    rows += random_cv(df, fit_predict, model)
    rows += gene_cv(df, fit_predict, model)
    rows.append(score_split(df, fit_predict, model, "split_random",
                            evaluate_on, regime="random_holdout"))
    rows.append(score_split(df, fit_predict, model, "split_gene",
                            evaluate_on, regime="gene_holdout"))

    print(f"\n{model}  (holdouts scored on {evaluate_on!r})")
    print("-" * 78)
    for r in rows:
        print(f"  {r['regime']:<15} fold={str(r['fold']):<4} "
              f"ROC-AUC={r['roc_auc']:.3f}  PR-AUC={r['pr_auc']:.3f}  "
              f"base={r['base_rate']:.3f}  n={r['n']:>6,}  "
              f"distinct={r['n_distinct_scores']}")

    if write:
        append_results(rows)
        print(f"\n-> {RESULTS_CSV}")

    if plot:
        print(f"-> {plot_curves(df, fit_predict, model, evaluate_on)}")

    print()
    print(to_markdown() if write else "")
    return rows


def load_data(path=DATA_PATH):
    return pd.read_parquet(path)
