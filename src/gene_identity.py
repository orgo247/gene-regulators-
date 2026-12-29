"""
Simple model that predicts pathogeneity only based on gene identity.
Baseline model for comparison with more complex models

Steps
1. Calculate proportion of pathogenic variants for each gene in the training set
2. For each variant in the test set, assign the proportion of pathogenic variants for its gene
3. For unseen gene in the test set, assign the overall proportion of pathogenic variants in the training set
4. Evaluate the model using ROC AUC and PR AUC
"""
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# load dataset
df = pd.read_parquet("data/processed/clinvar_missense.parquet")

# Calculate the proportion of pathogenic variants for each gene in the training set
# make function to run in both random and gene disjoint
def add_proportion_pathogenic(df, split, evaluate_on="val"):
    train_df = df[df[split]=="train"]
    test_df = df[df[split]==evaluate_on].copy()

    proportion_pathogenic = train_df.groupby("gene")["label"].mean()
    base = train_df["label"].mean()

    test_df["proportion_pathogenic"] = test_df["gene"].map(proportion_pathogenic).fillna(base)
    return test_df

test_random = add_proportion_pathogenic(df, "split_random")
test_gene_disjoint = add_proportion_pathogenic(df, "split_gene")

def evaluate_model(test_df, name):
    y, pred = test_df["label"], test_df["proportion_pathogenic"]
    roc_auc = roc_auc_score(y, pred)
    pr_auc = average_precision_score(y, pred)
    print(f"{name:16s} ROC-AUC={roc_auc:.3f}  PR-AUC={pr_auc:.3f}  "
          f"(base rate {y.mean():.3f}, n={len(y):,}, "
          f"{pred.nunique()} distinct scores)")
    return {"model": "gene_identity", "regime": name,
            "roc_auc": roc_auc, "pr_auc": pr_auc,
            "base_rate": y.mean(), "n": len(y)}

results = [evaluate_model(test_random, "random"),
           evaluate_model(test_gene_disjoint, "gene_disjoint")]