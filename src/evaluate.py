"""
Shared evaluation harness for every rung of the model ladder.

The contract a model must satisfy is one function:

    fit_predict(train_df, test_df) -> pd.Series   # scores aligned to test_df.index

The model computes scores and nothing else. This module owns the splitting,
the metrics, the results table and the figures, so that every rung is scored
the same way and its rows stay comparable.

Two evaluation regimes, both 5-fold, both reported as mean +- sd:

    random_cv  5-fold CV over rows. Variants from one gene land in both train
               and test, so a model can reuse what it learned about that gene.
               This is standard practice and what inflates published numbers.
    gene_cv    5-fold CV over the precomputed gene_fold column, which is
               gene-disjoint by construction. No test gene is ever seen in
               training. This is what deployment looks like.

In both, every row is tested exactly once across the folds, so the two regimes
cover the same variants and differ only in how the folds were drawn.

A single train/test holdout measures the same thing once, without a spread, so
it is not reported; score_split remains available for one if you want it.

load_data drops split_gene == "test", the locked holdout, because gene_fold
splits genes independently of split_gene and every gene fold would otherwise
contain 400-500 of its genes. Pass include_locked=True once, at the end.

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

DATA_PATH = Path("data/processed/clinvar_missense.parquet")
FOLDS_DIR = Path("results/folds")      # one CSV per model, every fold
SUMMARY_CSV = Path("results/summary.csv")   # one row per model x regime, averaged
SUMMARY_MD = Path("results/summary.md")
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


def folds(df, fold_col, gene_disjoint):
    """Hold out each fold of fold_col in turn, yielding (fold, train, test).

    Both regimes read a fold column written by prepare_clinvar.py, so they
    differ only in how the folds were drawn -- per row for random_fold, per
    gene for gene_fold -- and nothing else about the comparison changes.
    """
    for fold in sorted(df[fold_col].unique()):
        train_df = df[df[fold_col] != fold]
        test_df = df[df[fold_col] == fold]

        if gene_disjoint:
            # The assertion the QC checklist calls non-negotiable, every fold.
            shared = set(train_df["gene"]) & set(test_df["gene"])
            assert not shared, f"fold {fold} leaks {len(shared)} genes into training"

        yield int(fold), train_df, test_df


def random_folds(df):
    """5-fold CV over rows. Variants of one gene land in several folds."""
    return folds(df, "random_fold", gene_disjoint=False)


def gene_folds(df):
    """5-fold CV over genes. No test gene is ever seen in training."""
    return folds(df, "gene_fold", gene_disjoint=True)


REGIMES = {"random_cv": random_folds, "gene_cv": gene_folds}


def cross_validate(df, fit_predict, model, regime):
    """Score every fold of one regime. Returns (rows, per_fold_predictions).

    per_fold_predictions is a list of (y, score) arrays, one per fold, and is
    deliberately NOT pooled into a single pair. A model's scores are only
    comparable within the fold that produced them: gene_identity, for example,
    returns a different constant for each gene_cv fold, and because a fold's
    constant is the mean of the OTHER folds, it runs opposite to that fold's
    own pathogenic rate. Concatenating the folds turns that into apparent
    signal -- it reads as AUROC 0.446 when every fold is exactly 0.500.
    Curves are therefore drawn per fold and averaged, never pooled.
    """
    rows, predictions = [], []
    for fold, train_df, test_df in REGIMES[regime](df):
        score = fit_predict(train_df, test_df)
        rows.append(_row(model, regime, fold, test_df["label"], score))
        predictions.append((np.asarray(test_df["label"]), np.asarray(score)))
    return rows, predictions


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
def write_folds(rows, model, outdir=FOLDS_DIR):
    """Write one model's fold rows to results/folds/<model>.csv, overwriting.

    One file per model, so re-running a model replaces only its own rows and
    no append-and-deduplicate step is needed.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{model}.csv"
    pd.DataFrame(rows)[SCHEMA].to_csv(path, index=False)
    return path


def load_folds(outdir=FOLDS_DIR):
    """Every model's fold rows, concatenated."""
    files = sorted(Path(outdir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no fold CSVs in {outdir}; run a model first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarize(outdir=FOLDS_DIR):
    """Mean and standard deviation per (model, regime), across folds."""
    df = load_folds(outdir)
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


def to_markdown(outdir=FOLDS_DIR) -> str:
    """Render the summary as a markdown table for the README."""
    s = summarize(outdir)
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
def plot_curves(panels, model, outdir=FIGURES_DIR):
    """ROC and PR curves: one thin line per fold, the mean AUC in the legend.

    panels maps a regime name to its list of per-fold (y, score) arrays. Folds
    are drawn separately and never concatenated -- see cross_validate for why
    pooling them invents signal. The spread between a regime's lines is the
    same spread the table reports as +- sd, and the gap between the two
    regimes is the gene-identity confound.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = {"random_cv": "#C44E52", "gene_cv": "#4C72B0"}
    grid = np.linspace(0, 1, 200)

    for regime, folds_ in panels.items():
        c = colors.get(regime)
        aucs, aps, tprs = [], [], []

        for i, (y, score) in enumerate(folds_):
            fpr, tpr, _ = roc_curve(y, score)
            ax_roc.plot(fpr, tpr, color=c, lw=0.9, alpha=0.45)
            tprs.append(np.interp(grid, fpr, tpr))
            aucs.append(roc_auc_score(y, score))

            precision, recall, _ = precision_recall_curve(y, score)
            ax_pr.plot(recall, precision, color=c, lw=0.9, alpha=0.45)
            aps.append(average_precision_score(y, score))
            ax_pr.axhline(y.mean(), color=c, ls=":", lw=0.8, alpha=0.4)

        # The mean ROC across folds, drawn thick, with mean +- sd in the label.
        mean_tpr = np.mean(tprs, axis=0)
        ax_roc.plot(grid, mean_tpr, color=c, lw=2.2,
                    label=f"{regime}  {np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}")
        ax_pr.plot([], [], color=c, lw=2.2,
                   label=f"{regime}  {np.mean(aps):.3f} ± {np.std(aps, ddof=1):.3f}")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="chance")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC  (thin = each fold, thick = mean)")
    ax_pr.set(xlabel="Recall", ylabel="Precision",
              title="Precision-Recall  (dotted = chance)")

    for ax in (ax_roc, ax_pr):
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

    fig.suptitle(f"{model}: 5-fold CV, random vs gene-disjoint", fontsize=12)
    fig.tight_layout()

    out = outdir / f"{model}_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def run_all(df, fit_predict, model, plot=True, write=True):
    """Run both CV regimes, print the folds, write the tables and the figure.

    The reported numbers are the CV means, as the README's evaluation plan
    sets out. score_split() remains available for a one-shot holdout.
    """
    rows, panels = [], {}
    for regime in REGIMES:
        fold_rows, fold_predictions = cross_validate(df, fit_predict, model, regime)
        rows += fold_rows
        panels[regime] = fold_predictions

    print(f"\n{model}  ({len(df):,} variants, locked test split excluded)")
    print("-" * 78)
    for r in rows:
        print(f"  {r['regime']:<15} fold={str(r['fold']):<4} "
              f"ROC-AUC={r['roc_auc']:.3f}  PR-AUC={r['pr_auc']:.3f}  "
              f"base={r['base_rate']:.3f}  n={r['n']:>6,}  "
              f"distinct={r['n_distinct_scores']}")

    if write:
        fold_path = write_folds(rows, model)
        # The averaged table is the headline result, so it is written to disk
        # rather than only printed -- a number copied into the README by hand
        # goes stale the next time anything is re-run.
        summarize().to_csv(SUMMARY_CSV, index=False)
        SUMMARY_MD.write_text(to_markdown() + "\n")
        print(f"\n-> {fold_path}   (this model, every fold)")
        print(f"-> {SUMMARY_CSV}   (all models, averaged)")
        print(f"-> {SUMMARY_MD}    (same, as a README table)")

    if plot:
        print(f"-> {plot_curves(panels, model)}")

    if write:
        print()
        print(to_markdown())
    return rows


def load_data(path=DATA_PATH, include_locked=False):
    """Load the dataset, with the locked holdout removed by default.

    gene_fold splits genes independently of split_gene, so every gene fold
    contains 400-500 genes from split_gene == "test". Running CV over the full
    frame therefore spends the locked holdout without saying so. Those rows are
    dropped here, in one place, so no regime can touch them by accident.

    Pass include_locked=True once, at the end of the project, to open it.
    """
    df = pd.read_parquet(path)
    if not include_locked:
        df = df[df["split_gene"] != "test"].reset_index(drop=True)
    return df
