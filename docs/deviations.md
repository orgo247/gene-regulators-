# Deviations from the plan

Departures from the layout and method committed in `README.md` and
`PREREGISTRATION.md`, dated, with the reason. Recorded so the work stays
auditable.

---

## 2026-12-31 — `random_fold` added to the prepared dataset

**Planned.** `prepare_clinvar.py` wrote `split_gene`, `split_random` (both
fixed train/val/test) and `gene_fold` (5 gene-disjoint folds).

**Changed to.** It also writes `random_fold`, a variant-level fold id over the
same number of folds.

**Reason.** The README's evaluation plan is two CV regimes, random and
leave-one-gene-out, but only the gene-disjoint one had a fold column. The
random side had to build folds at evaluation time with `KFold`, so the two
regimes were not symmetric and were easy to confuse with the holdout columns.
Both now read a column written once, by the same seed, in the same place.

`split_gene` and `split_random` are kept: the gene-disjoint `test` split is
still the locked holdout.

---

## 2026-12-31 — Locked holdout excluded at load time

**Planned.** The README commits to a holdout opened once at the end.

**Changed to.** `evaluate.load_data()` drops `split_gene == "test"` unless
called with `include_locked=True`.

**Reason.** `gene_fold` assigns genes independently of `split_gene`, so every
gene fold contained 400–500 genes from the locked test split — 30,126 rows,
15% of the dataset. Cross-validation over the full frame was therefore
spending the holdout silently. Dropping it in one place means no regime can
reach it by accident.

Numbers barely moved (random CV 0.933 → 0.934), which is itself evidence the
result does not depend on dataset size.

---

## 2026-12-31 — Model code moved from notebooks to `src/`

**Planned.** The original layout put the gene-identity and allele-frequency
probes in `notebooks/02_baselines.ipynb`, with `src/` holding only
`prepare_clinvar.py`, `features.py` and `evaluate.py`.

**Changed to.** Each rung of the ladder gets a module in `src/`
(`gene_identity.py`, then `allele_frequency.py`, `gbm.py`, `esm2.py`).
Notebooks import from `src/` and present results; they define nothing.

**Reason.** Notebook output is a claim about code that may no longer exist —
edit an earlier cell and a later figure silently stops matching the code that
produced it. The QC checklist requires a label permutation test returning
AUC ~0.50, and that check is only meaningful if the state that produced the
number is reproducible.

The original layout also had no home for rungs 4–6, so it needed extending
regardless.

---

## 2026-12-31 — Results split into per-model files plus one summary

**Planned.** Not specified.

**Changed to.** `results/folds/<model>.csv` holds one model's fold rows;
`results/summary.csv` holds every model's averages, rebuilt from those files.

**Reason.** A single shared append-only table needed an append-and-deduplicate
step to stop a re-run from doubling its own rows, and that step had a bug: the
fold column mixes integers with the string `"all"`, so it round-trips through
CSV as a string and `0` never matched `"0"`. One file per model removes the
problem rather than fixing it.

---

## Not a deviation, but worth recording: pooled out-of-fold scores

Concatenating predictions across CV folds and scoring them as one array is
invalid for any model whose score scale shifts between folds. `gene_identity`
returns a constant per gene fold, and because that constant is the mean of the
*other* folds, it runs opposite to the fold's own pathogenic rate. Pooling
reads as AUROC 0.446 and per-gene AUROC 0.319 when the correct answer, fold by
fold, is exactly 0.500. Curves are drawn per fold and averaged.

This was caught because 0.446 contradicted the table. A model with real signal
would have hidden it.
