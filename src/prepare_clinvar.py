"""Prepare ClinVar variant_summary.txt into a clean missense pathogenicity dataset.

Steps
-----
1. Stream the (4 GB) file in chunks, keeping only the columns we need.
2. Keep GRCh38, germline, single-nucleotide variants whose HGVS name has a
   missense protein change (p.Arg23His; excludes synonymous, nonsense,
   stop-loss and start-loss).
3. Map ClinicalSignificance to a binary label:
     Pathogenic / Likely pathogenic -> 1, Benign / Likely benign -> 0.
   VUS, conflicting and everything else is dropped.
4. Convert ReviewStatus to gold stars and filter by --min-stars.
5. Parse transcript, gene, cDNA and protein change from the Name field.
6. Deduplicate by genomic coordinate (chrom, pos, ref, alt); coordinates that
   carry contradictory labels are dropped.
7. Assign splits:
     split_gene   - gene-disjoint train/val/test (no gene in two splits)
     split_random - variant-level random train/val/test (the confounded baseline)
     gene_fold    - gene-disjoint fold id 0..k-1 for cross-validation
     random_fold  - variant-level fold id 0..k-1 for cross-validation
8. Write a parquet file plus a JSON summary.

Usage
-----
    python src/prepare_clinvar.py \
        --input ~/Downloads/variant_summary.txt \
        --outdir data/processed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

USECOLS = [
    "Type", "Name", "GeneID", "ClinicalSignificance",
    "LastEvaluated", "PhenotypeList", "OriginSimple", "Assembly",
    "Chromosome", "ReviewStatus", "NumberSubmitters", "VariationID",
    "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF",
]

PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}

REVIEW_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, conflicting interpretations": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no assertion provided": 0,
    "no interpretation for the single variant": 0,
    "no classification for the single variant": 0,
}

AA3TO1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
    "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
    "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
    "Tyr": "Y", "Val": "V",
}

# e.g. NM_000059.4(BRCA2):c.68G>A (p.Arg23His)
NAME_RE = (
    r"^(?P<transcript>[^(:\s]+)\((?P<gene>[^)]+)\):(?P<hgvs_c>c\.[^\s]+)"
    r"\s+\(p\.(?P<aa_ref3>[A-Z][a-z]{2})(?P<aa_pos>\d+)(?P<aa_alt3>[A-Z][a-z]{2})\)$"
)

CHROMS = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]


def filter_chunk(df: pd.DataFrame) -> pd.DataFrame:
    df = df[
        (df["Assembly"] == "GRCh38")
        & (df["Type"] == "single nucleotide variant")
        & (df["OriginSimple"] == "germline")
        & (df["ClinicalSignificance"].isin(PATHOGENIC | BENIGN))
    ]
    if df.empty:
        return df

    parsed = df["Name"].str.extract(NAME_RE)
    df = pd.concat([df, parsed], axis=1)
    # Missense only: both residues standard amino acids, and they differ.
    df = df[
        df["aa_ref3"].isin(AA3TO1.keys())
        & df["aa_alt3"].isin(AA3TO1.keys())
        & (df["aa_ref3"] != df["aa_alt3"])
    ]
    return df


def stable_bucket(key: str, n: int, seed: int) -> int:
    """Deterministic hash bucket, independent of Python's hash randomisation."""
    h = hashlib.md5(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:12], 16) % n


def assign_split(u: float, val_frac: float, test_frac: float) -> str:
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=Path.home() / "Downloads" / "variant_summary.txt",
                   help="variant_summary.txt or variant_summary.txt.gz")
    p.add_argument("--outdir", type=Path, default=Path("data/processed"))
    p.add_argument("--min-stars", type=int, default=1,
                   help="Minimum ClinVar review stars to keep (default 1: drops 'no assertion criteria').")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunksize", type=int, default=500_000)
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    # ---- 1-2. Stream and filter ------------------------------------------------
    kept, n_raw = [], 0
    reader = pd.read_csv(
        args.input.expanduser(), sep="\t", usecols=USECOLS, dtype=str,
        quoting=csv.QUOTE_NONE, chunksize=args.chunksize, na_values=["-", "na", ""],
        keep_default_na=False,
    )
    for i, chunk in enumerate(reader):
        n_raw += len(chunk)
        kept.append(filter_chunk(chunk))
        print(f"  chunk {i + 1}: {n_raw:,} rows read, {sum(map(len, kept)):,} kept", end="\r")
    print()
    df = pd.concat(kept, ignore_index=True)
    n_missense_labelled = len(df)

    df = df.rename(columns={
        "GeneID": "gene_id", "ClinicalSignificance": "clinsig",
        "LastEvaluated": "last_evaluated", "PhenotypeList": "phenotypes",
        "ReviewStatus": "review_status", "NumberSubmitters": "n_submitters",
        "VariationID": "variation_id", "Chromosome": "chrom", "PositionVCF": "pos",
        "ReferenceAlleleVCF": "ref", "AlternateAlleleVCF": "alt",
    })

    # ---- 3. Label ---------------------------------------------------------------
    df["label"] = df["clinsig"].isin(PATHOGENIC).astype(np.int8)

    # ---- 4. Review stars --------------------------------------------------------
    df["stars"] = df["review_status"].str.strip().str.lower().map(REVIEW_STARS)
    unknown = df.loc[df["stars"].isna(), "review_status"].unique()
    if len(unknown):
        print(f"WARNING: unmapped review statuses (treated as 0 stars): {list(unknown)}")
    df["stars"] = df["stars"].fillna(0).astype(np.int8)
    df = df[df["stars"] >= args.min_stars]

    # ---- 5. Clean fields --------------------------------------------------------
    df = df[df["chrom"].isin(CHROMS)]
    df = df[df["ref"].isin(list("ACGT")) & df["alt"].isin(list("ACGT")) & (df["ref"] != df["alt"])]
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce")
    df = df.dropna(subset=["pos"])
    df["pos"] = df["pos"].astype(np.int64)
    df["aa_pos"] = df["aa_pos"].astype(np.int32)
    df["aa_ref"] = df["aa_ref3"].map(AA3TO1)
    df["aa_alt"] = df["aa_alt3"].map(AA3TO1)
    df["protein_change"] = df["aa_ref"] + df["aa_pos"].astype(str) + df["aa_alt"]
    df["n_submitters"] = pd.to_numeric(df["n_submitters"], errors="coerce").astype("Int16")
    df["last_evaluated"] = pd.to_datetime(df["last_evaluated"], format="%b %d, %Y", errors="coerce")
    # The gene comes from the HGVS name, which is the one the protein change
    # refers to; ClinVar's GeneSymbol column can list several overlapping
    # genes ("A;B"), so it is not read at all.
    df["gene"] = df["gene"].str.strip()
    df["variant_id"] = df["chrom"] + "-" + df["pos"].astype(str) + "-" + df["ref"] + "-" + df["alt"]

    # ---- 6. Deduplicate ---------------------------------------------------------
    n_before_dedup = len(df)
    conflicting = df.groupby("variant_id")["label"].nunique()
    conflicting = conflicting[conflicting > 1].index
    df = df[~df["variant_id"].isin(conflicting)]
    df = (df.sort_values(["stars", "n_submitters"], ascending=False)
            .drop_duplicates("variant_id", keep="first"))

    # ---- 7. Splits --------------------------------------------------------------
    genes = pd.Series(df["gene"].unique())
    gene_u = genes.map(lambda g: stable_bucket(g, 10**6, args.seed) / 10**6)
    gene_split = dict(zip(genes, gene_u.map(lambda u: assign_split(u, args.val_frac, args.test_frac))))
    gene_fold = dict(zip(genes, genes.map(lambda g: stable_bucket(g, args.n_folds, args.seed + 1))))
    df["split_gene"] = df["gene"].map(gene_split)
    df["gene_fold"] = df["gene"].map(gene_fold).astype(np.int8)

    rng = np.random.default_rng(args.seed)
    df["split_random"] = [assign_split(u, args.val_frac, args.test_frac) for u in rng.random(len(df))]

    # random_fold is the variant-level counterpart of gene_fold: the same
    # number of folds, assigned per row instead of per gene. Both CV regimes
    # therefore read a column instead of one of them building folds at
    # evaluation time, which is what made them hard to compare.
    df["random_fold"] = rng.integers(0, args.n_folds, size=len(df)).astype(np.int8)

    # Sanity check: no gene leaks across gene-disjoint splits.
    assert (df.groupby("gene")["split_gene"].nunique() == 1).all()
    assert (df.groupby("gene")["gene_fold"].nunique() == 1).all()

    # ---- 8. Write ---------------------------------------------------------------
    # Column groups, in order. What goes in the MODEL is a separate decision --
    # see FEATURES in the modelling code. Metadata columns below are kept for
    # filtering, robustness checks and provenance, and must never be used as
    # features: they encode curation effort, not variant biology.
    cols = [
        # identity and join keys
        "variant_id", "chrom", "pos", "ref", "alt", "variation_id",
        # the variant itself -- what features are built from
        "gene", "gene_id", "transcript", "hgvs_c",
        "aa_ref", "aa_pos", "aa_alt", "protein_change",
        # target
        "label", "clinsig",
        # metadata -- NOT features
        "stars", "review_status", "n_submitters", "last_evaluated", "phenotypes",
        # splits
        "split_gene", "gene_fold", "split_random", "random_fold",
    ]
    df = df[cols].sort_values(["chrom", "pos"], key=lambda s: s.map(
        {c: i for i, c in enumerate(CHROMS)}) if s.name == "chrom" else s).reset_index(drop=True)

    out_path = args.outdir / "clinvar_missense.parquet"
    df.to_parquet(out_path, index=False)

    def split_stats(col: str) -> dict:
        g = df.groupby(col)
        return {k: {"n": int(len(v)), "n_pathogenic": int(v["label"].sum()),
                    "frac_pathogenic": round(float(v["label"].mean()), 4),
                    "n_genes": int(v["gene"].nunique())} for k, v in g}

    summary = {
        "input": str(args.input), "min_stars": args.min_stars, "seed": args.seed,
        "rows_raw": n_raw,
        "rows_missense_labelled_grch38_germline": n_missense_labelled,
        "rows_after_star_and_allele_filters": n_before_dedup,
        "coordinates_dropped_conflicting_labels": int(len(conflicting)),
        "rows_final": int(len(df)),
        "n_pathogenic": int(df["label"].sum()),
        "n_benign": int((df["label"] == 0).sum()),
        "n_genes": int(df["gene"].nunique()),
        "split_gene": split_stats("split_gene"),
        "split_random": split_stats("split_random"),
        "gene_fold": split_stats("gene_fold"),
        "random_fold": split_stats("random_fold"),
    }
    (args.outdir / "clinvar_missense_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Wrote {len(df):,} variants ({summary['n_pathogenic']:,} P/LP, "
          f"{summary['n_benign']:,} B/LB, {summary['n_genes']:,} genes) -> {out_path}")
    print(json.dumps({k: summary[k] for k in ("split_gene", "split_random")}, indent=2))


if __name__ == "__main__":
    main()
