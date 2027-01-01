# variant-pathogenicity-eval

Missense variant pathogenicity prediction with gene-disjoint evaluation. Reproduces the gene-identity confound in ClinVar benchmarks, then builds and calibrates a predictor on top.

---

## What this is

Given a missense variant — one amino acid substituted for another in a human protein — predict the probability that it causes disease.

The project answers one question: **how much of a variant predictor's apparent performance is real, and how much comes from knowing which gene the variant sits in?**

It produces one table with three numbers:

| Model | Random CV | Leave-one-gene-out |
|---|---|---|
| Chance | 0.50 | 0.50 |
| Gene identity only | **0.934** | **0.500** |
| Our predictor | _tbd_ | _tbd_ |

The gap between the two columns is the finding.

## What this is not

**This is a reproduction, not a discovery.** The central finding was published in 2026 ("Gene identity, not variant effect, dominates ClinVar benchmarks of missense pathogenicity predictors", bioRxiv). We verify it independently on our own dataset and build a predictor evaluated against it.

We say this plainly because most student ML projects report a strong metric from a random split without understanding why that number misleads. Reproducing a known confound and designing around it is more useful than claiming a discovery we did not make.

---

## Background

A patient is sequenced and a missense variant appears. A curator must classify it as pathogenic, benign, or a **variant of uncertain significance (VUS)**, following the ACMG/AMP guidelines by assembling weighted evidence codes. VUS is common, and it means the patient received no actionable answer.
p
BRCA1 alone has over 16,000 catalogued variants, and roughly 35,000 missense substitutions are possible in that one gene. Hand curation cannot close that gap at any staffing level, which is why computational prediction exists.

Predictors enter the classification at exactly two evidence codes — **PP3** (supporting pathogenic) and **BP4** (supporting benign) — both at the weakest evidence tier, worth one point each in the Tavtigian point system. A model never classifies a variant on its own.

**The problem.** Predictors are trained on ClinVar and usually evaluated on ClinVar too. ClinVar's composition reflects which genes clinicians choose to sequence, not a neutral sample of human variation, so pathogenic fraction varies sharply by gene. A model can score well by learning gene identity rather than variant biology.

Grimm et al. (2015) named two forms of this:

- **Type 1 circularity** — the same variants in training and evaluation
- **Type 2 circularity** — different variants from the *same genes*

Type 2 is the subtle one. Variant-level deduplication does not fix it, and neither does leave-one-out.

---

## Method

### The gene-identity probe

The central experiment, and it is barely a model:

1. On the training split, group by gene and compute each gene's pathogenic fraction
2. That lookup table is the entire model
3. At test time, ignore everything about the variant — look up its gene, output that fraction

It provably has zero variant-level information. Whatever it scores is a floor any real model must clear.

### Model ladder

Every rung is reported, including the ones that embarrass the sophisticated model.

| Rung | Features | Model |
|---|---|---|
| 1 | — | Chance |
| 2 | Gene identity | Lookup table |
| 3 | Allele frequency | Logistic regression |
| 4 | Conservation + AA properties | Gradient boosting |
| 5 | ESM-2 embeddings | Logistic regression / small MLP |
| 6 | — | Zero-shot ESM-2 (no training) |

Gradient boosting handles the tabular features; embeddings go to a linear model or small MLP, since trees split one feature at a time and a dense embedding has no individually meaningful dimensions. The two are combined by stacking.

### Evaluation

Two regimes, same features, same model.

**Random cross-validation.** Variants from the same gene land in both train and test, so the model reuses what it learned about that gene. This is standard practice and it is what inflates published numbers.

**Leave-one-gene-out.** Each gene is held out in turn. When BRCA1 is the test gene the model has never seen a single BRCA1 variant, so the gene lookup is worthless and it must judge the substitution itself. This is what deployment looks like.

---

## Data

| Source | Use |
|---|---|
| [ClinVar](https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/) `variant_summary.txt.gz` | Labels |
| [gnomAD](https://gnomad.broadinstitute.org/) | Allele frequency |
| phyloP / GERP | Conservation |
| [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D) | Sequence embeddings |

Labels are binary: Pathogenic and Likely pathogenic → `1`, Benign and Likely benign → `0`. VUS are excluded from training and evaluation because they have no ground truth, and reappear only in the interpretation exercise.

No data is committed to this repo. Run `src/prepare_clinvar.py` to regenerate.

### Feature exclusion

**Scores from predictors trained on clinical labels — REVEL, ClinPred, MetaRNN, BayesDel and similar — are not used as input features.** Doing so would import their ClinVar contamination into our model and invalidate our own evaluation.

ESM-2 is safe because it was trained on protein sequences from UniProt and never saw a clinical label. This distinction is load-bearing.

---

## Decisions

Every choice below changes the resulting dataset. Recorded so the work is reproducible.

| Decision | Setting | Reasoning |
|---|---|---|
| Genome assembly | GRCh38 | Current, and matches downstream feature sources |
| Minimum review stars | 1 | Drops "no assertion criteria provided" without over-filtering toward famous variants |
| Collapse "Likely" | Yes | Both tiers sit above 90% confidence; labs manage them the same way |
| Variant types | Missense only | Nonsense and frameshift are predictable from simple rules and would inflate our own benchmark |
| Conflicting labels | Dropped | Count reported as the label-noise floor |
| Class imbalance | Left as-is | AUPRC reported alongside AUC |
| Gene scope | See `docs/gene_panel.md` | |

Deviations from the original plan are logged in `docs/deviations.md`.

---

## Quality control

We cannot verify that predictions on novel variants are correct — no lab access, and no ground truth exists for unclassified variants. **QC here means systematically catching the ways we could fool ourselves.**

Five checks are non-negotiable. The full set is in `QC_CHECKLIST.md`.

| Check | Catches | Pass condition |
|---|---|---|
| Reference allele verification | Transcript / coordinate mismatch | ClinVar's reference amino acid matches the UniProt residue at that position |
| Label permutation test | Leakage or a bug, anywhere | Shuffle labels, retrain: AUC returns ~0.50 |
| Gene-disjointness assertion | Silent leakage in the CV loop | Train and test gene sets share nothing, asserted every fold |
| Seed stability | A headline number that is noise | 10 seeds, standard deviation under ~0.03 |
| Locked holdout | Unconscious tuning on the test set | Set aside at the start, opened once at the end |

Reference allele verification matters most. Coordinate and transcript mismatches throw no errors — they produce a dataset that looks fine and is wrong.

---

## Repository layout

```
├── PREREGISTRATION.md      hypotheses and stopping rules, committed before any results
├── QC_CHECKLIST.md         all 25 checks with owners
├── data/                   gitignored
│   ├── raw/
│   └── processed/
├── docs/
│   ├── gene_panel.md       gene selection criteria, frozen before modeling
│   ├── features.md         every feature and its source
│   └── deviations.md       departures from the plan, dated
├── notebooks/              present results; import from src/, define nothing
│   ├── 01_inventory.ipynb  EDA and panel inventory
│   ├── 02_baselines.ipynb  gene-identity and allele-frequency probes
│   └── qc_report.ipynb     every check, run end to end
├── results/                committed, unlike data/
│   ├── folds/<model>.csv   one file per model, every fold
│   ├── summary.csv         all models, averaged per regime
│   └── figures/
└── src/
    ├── prepare_clinvar.py  raw ClinVar → clean parquet
    ├── evaluate.py         metrics, regimes, results table, figures
    ├── features.py
    ├── gene_identity.py    rung 2
    ├── allele_frequency.py rung 3
    ├── gbm.py              rung 4
    └── esm2.py             rungs 5-6
```

Model code lives in `src/`, not in notebooks — notebook output is a claim about
code that may no longer exist, and our central argument is about methodological
rigor. See `docs/deviations.md`.

Each model exposes one function, and `evaluate.py` does the rest:

```python
fit_predict(train_df, test_df) -> pd.Series   # scores aligned to test_df.index
```

---

## Setup

```bash
git clone https://github.com/<user>/variant-pathogenicity-eval.git
cd variant-pathogenicity-eval
conda env create -f environment.yml
conda activate vpe

# download labels (~100 MB compressed)
mkdir -p data/raw && cd data/raw
curl -O https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
cd ../..

# build the clean dataset
python src/prepare_clinvar.py \
    --input data/raw/variant_summary.txt.gz \
    --outdir data/processed \
    --min-stars 1
```

Writes `data/processed/clinvar_missense.parquet` plus a JSON summary containing the filter funnel.

---

## Results

Regenerate with `python src/gene_identity.py`. Per-fold rows in
`results/folds/<model>.csv`, averages in `results/summary.csv`.

Both regimes are 5-fold CV over 170,449 variants, reported as mean ± sd across
folds. The gene-disjoint `test` split is the locked holdout: `load_data()`
drops it, and it stays sealed until the end.

### Rung 2 — gene identity only

| Regime | ROC-AUC | PR-AUC | Base rate |
|---|---|---|---|
| Random CV (5-fold) | **0.934 ± 0.001** | 0.852 ± 0.003 | 0.297 |
| Gene-disjoint CV (5-fold) | **0.500 ± 0.000** | 0.296 ± 0.045 | 0.296 |

![gene identity, random vs gene-disjoint](results/figures/gene_identity_curves.png)

**A model containing zero variant-level information scores 0.934 AUROC under
random cross-validation.** It never reads the amino acid substitution, the
position, or anything else about the variant — it looks up the gene and
returns that gene's pathogenic fraction. Under gene-disjoint evaluation the
same model is exactly chance, in every fold.

Three things confirm the collapse is structural rather than a bug:

- **One distinct score per gene fold.** No test gene appears in training, so
  every variant in the fold takes the same fallback value.
- **PR-AUC equals the base rate** to four decimals, in every gene fold. That
  is the no-skill value, an independent check on the same rows.
- **Base rates match** across regimes (0.297 vs 0.296), so the gap cannot be
  explained by class balance.

Per-gene AUROC is 0.500 over 116 genes with at least 5 of each class — by
construction, since the model assigns every variant in a gene the same score.
This is the reference line later rungs must beat: a model can only exceed 0.5
here by judging the substitution itself.

Genes in the random folds collapse to ~650 distinct scores, because genes with
one or two variants produce exactly 0.0, 0.5 or 1.0. That memorisation of
small genes is the mechanism behind the inflation.

**Do not pool predictions across folds.** Each gene fold returns its own
constant, and because a fold's constant is the mean of the *other* folds, it
runs opposite to that fold's own pathogenic rate. Concatenating the five folds
turns that into apparent signal and reads as AUROC 0.446 when every fold is
exactly 0.500. Curves are drawn per fold and averaged.

### Remaining

Rungs 3–6, calibration before and after, and the comparison against the
published figures.

---

## Limitations

- **Neither author is a clinical geneticist.** Gene selection and biological interpretation follow published guidance rather than our own judgment.
- **This is a reproduction.** The central finding is published; we verify it independently.
- **We cannot verify novel predictions.** No lab access. Evaluation rests on held-out labeled data, and the honest claim is performance on held-out labeled variants under gene-disjoint splitting.
- **ClinVar labels are human judgments** with documented disagreement between submitters, not objective truth. Our labels inherit that.
- **VUS have no ground truth**, so the interpretation exercise is illustrative. We produce a ranked list for expert attention, never a verdict on a specific unclassified variant.
- **Functional assays are a proxy.** Where used for validation, they measure whether a protein still works, not whether a patient becomes ill.

---

## References

- Richards et al. (2015), [ACMG/AMP standards and guidelines for the interpretation of sequence variants](https://pmc.ncbi.nlm.nih.gov/articles/4544753/)
- Grimm et al. (2015), [The evaluation of tools used to predict the impact of missense variants is hindered by two types of circularity](https://pmc.ncbi.nlm.nih.gov/articles/PMC4409520)
- Tavtigian et al. (2020), [Fitting a naturally scaled point system to the ACMG/AMP variant classification guidelines](https://pmc.ncbi.nlm.nih.gov/articles/PMC8011844)
- Pejaver et al. (2022), [Calibration of computational tools for missense variant pathogenicity classification and ClinGen recommendations for PP3/BP4](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9748256/)
- Brandes et al. (2023), [Genome-wide prediction of disease variant effects with a deep protein language model](https://pmc.ncbi.nlm.nih.gov/articles/PMC10484790)
- Rubin et al. (2025), [MaveDB 2024: a curated community database with over seven million variant effects](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11753097/)

---

## Authors

Simon Hong — pipeline, modeling, evaluation design
Kyle Choi — baselines, exploratory analysis, calibration, variant interpretation

## License

MIT