"""
Rung 2 of the ladder: predict pathogenicity from gene identity alone.

The entire model is a lookup table of each gene's pathogenic fraction in the
training set. It never looks at the amino acid substitution, the position, or
anything else about the variant, so it provably carries zero variant-level
information. Whatever it scores is a floor any real model must clear.

Scoring, splitting and reporting live in evaluate.py. This file holds the model.

Run:  python src/gene_identity.py
"""
import evaluate

MODEL_NAME = "gene_identity"


def fit_predict(train_df, test_df):
    """Each gene's training pathogenic fraction, looked up per test variant.
    Genes absent from training fall back to the overall training rate, which is
    the best guess available when the lookup table has no entry. Under
    gene-disjoint evaluation every gene takes that fallback, so the score is
    constant and ROC-AUC is exactly 0.5 -- the result, not a bug.

    Returns scores aligned to test_df.index.
    """
    by_gene = train_df.groupby("gene")["label"].mean()
    overall = train_df["label"].mean()
    return test_df["gene"].map(by_gene).fillna(overall)


if __name__ == "__main__":
    df = evaluate.load_data()
    evaluate.run_all(df, fit_predict, MODEL_NAME)

    # Within-gene AUROC: constant per gene here, so 0.5 by construction.
    # Printed as the reference point later rungs are measured against.
    train_df = df[df["split_random"] == "train"]
    test_df = df[df["split_random"] == "val"]
    pg = evaluate.per_gene_auroc(test_df, fit_predict(train_df, test_df))
    print(f"per-gene AUROC: median={pg.median():.3f} over {len(pg)} genes "
          f"(>=5 of each class)")
