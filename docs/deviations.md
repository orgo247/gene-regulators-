# Deviations from the plan

Departures from the layout and method committed in `README.md` and
`PREREGISTRATION.md`, dated, with the reason. Recorded so the work stays
auditable.

---

## 2026-12-29 — Model code moved from notebooks to `src/`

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
number is reproducible. For a project whose central argument is that a
methodological subtlety inflates published numbers, our own numbers have to
come from version-controlled, re-runnable modules.

The original layout also had no home for rungs 4–6, so it needed extending
regardless.

---

## 2026-12-29 — Baseline holdouts scored on `val`, not `test`

**Planned.** The README commits to a locked holdout opened once at the end.

**Changed to.** All baseline reporting uses the `val` split. `evaluate.py`
takes `evaluate_on` as a parameter, defaulting to `"val"`.

**Reason.** An earlier draft of `gene_identity.py` scored on
`split_gene == "test"`, which would have spent the locked holdout on a probe
that does not need it. The validation split answers the same question. The
switch to `test` is now a single explicit argument, made once, deliberately.

---

## 2026-12-29 — Random CV folds generated at evaluation time

**Planned.** Implicitly, that the prepared dataset carried the splits.

**Changed to.** `evaluate.py` generates random CV folds with
`KFold(n_splits=5, shuffle=True, random_state=42)`.

**Reason.** `prepare_clinvar.py` writes `split_random` (a single holdout) and
`gene_fold` (gene-disjoint by construction). Neither provides row-level CV
folds, so the random-CV regime had to build its own. Seeded, so it is
reproducible.
