"""
Rung 3 of the ladder: predict pathogenicity from the amino acid substitution.

The entire model is a lookup table of each substitution's pathogenic rate in
the training set -- C->F, V->I and so on, pooled across every gene. It never
looks at which gene the variant sits in, nor where in the protein, so it
carries variant-level information and nothing else.

That makes it the control for rung 2. Gene identity scored 0.934 under random
CV and collapsed to 0.500 when genes were held out, because it had memorised
genes. A substitution is the same substitution in any gene, so this model
should score the same under both regimes. If it collapses too, the fault is in
the gene-disjoint evaluation rather than in rung 2.

It is also the floor ESM has to clear: it knows WHICH substitution but not
WHERE, and supplying the position context is exactly what ESM adds.

The group mean is not a shortcut here -- with 150 distinct (ref, alt) pairs and
at least 63 observations each, it is the saturated model. XGBoost on the same
two columns reaches AUROC 0.7482 against the group mean's 0.7482.

Scoring, splitting and reporting live in evaluate.py. This file holds the model.

Run:  python src/aa_substitution.py
"""
import pandas as pd

import evaluate

MODEL_NAME = "aa_substitution"


def fit_predict(train_df, test_df):
    """Each substitution's training pathogenic rate, looked up per variant.

    Keyed on two columns, so the lookup takes (aa_ref, aa_alt) tuples rather
    than the single-column .map() rung 2 could use.

    Returns scores aligned to test_df.index.
    """
    by_sub = train_df.groupby(["aa_ref", "aa_alt"])["label"].mean()
    overall = train_df["label"].mean()
    key = zip(test_df["aa_ref"], test_df["aa_alt"])
    return pd.Series([by_sub.get(k, overall) for k in key], index=test_df.index)


if __name__ == "__main__":
    df = evaluate.load_data()
    evaluate.run_all(df, fit_predict, MODEL_NAME)

    # Unlike rung 2, this varies within a gene -- two variants in one gene get
    # different scores if their substitutions differ. So per-gene AUROC is a
    # real measurement here, not 0.5 by construction.
    train_df = df[df["gene_fold"] != 0]
    test_df = df[df["gene_fold"] == 0]
    pg = evaluate.per_gene_auroc(test_df, fit_predict(train_df, test_df))
    print(f"per-gene AUROC: median={pg.median():.3f} over {len(pg)} genes "
          f"(>=5 of each class)")
