# Injection Molding Defect Prediction & Inspection Prioritization

Rank injection-molded parts by defect risk so a limited inspection budget catches the most defects — and state clearly what the machine signals cannot catch.

**6th K-AI Manufacturing Data Analysis Competition (KAMP), 2026** · Team of 3 · **Role: Team lead**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Reproducible](https://img.shields.io/badge/reproducible-72%2F72%20files-2ea44f)

## Results

| Product line | Selected model | CV F1 (5-fold × 10 seeds) | Inspect top 10% of parts |
|---|---|---|---|
| CN7 | Logistic regression | 0.44 ± 0.06 | **14 of 17 defects caught (8.7× random)** |
| RG3 | — | No candidate beat the random baseline | Reported as not learnable from machine signals |

![Defects caught by inspection budget](results/figures/fig4_budget.png)

**Inspection budget, CN7** (out-of-fold predictions on the labeled set, 17 defects in 1,211 parts)

| Inspect | Parts | Defects caught | Lift vs. random |
|---|---|---|---|
| 1% | 14 | 8 / 17 | 40.7× |
| 5% | 54 | 10 / 17 | 13.2× |
| 10% | 114 | 14 / 17 | 8.7× |
| 20% | 239 | 17 / 17 | 5.1× |

## Key findings

- **A hard ceiling exists in the data itself.** The 2-cavity mold produces twin parts with identical machine inputs. When one twin is defective and the other is not, no model can tell them apart, which caps F1 at **0.756 (CN7)** and **0.667 (RG3)** regardless of the model.
- **Model choice was pre-registered.** The candidate lineup and the selection rule were committed before any model results were seen, to prevent picking the winner after the fact.
- **The guidebook baseline did not hold up under the same rules.** A re-implementation of the organizer's denoising-autoencoder approach scored F1 0.34 on CN7, below logistic regression (0.44).
- **Honest limits over forced scores.** On RG3, no candidate beat a random baseline, so the pipeline reports this as a limit instead of shipping a model that does not work.

## Pipeline

One command runs everything from preprocessing to figures.

```mermaid
flowchart LR
    A[Adapter<br/>process-specific input] --> B[Diagnose<br/>twins, outliers, shift]
    B --> C[Evaluate<br/>5-fold × 10 seeds]
    C --> D[Analyze<br/>drivers, error types]
    D --> E[Prioritize<br/>inspection budget]
    E --> F[Infer<br/>unlabeled batches]
    F --> G[Report<br/>tables & figures]
```

The adapter is the only process-specific stage. Evaluation and ranking logic stay fixed, so the same framework can be reused for another manufacturing process by swapping the adapter.

## My role

- Team lead of a 3-person team.
- Designed the reusable 7-stage framework and the pre-registered evaluation protocol.
- Built the reproducibility checks, then integrated and submitted the final code and report.
- Teammates contributed model implementation and chemical-engineering domain review.

## Reproduce

Requires the competition data (not included in this repository). Place these four files in `data/raw/injection/`:

- `moldset_labeled_cn7.csv`, `moldset_labeled_rg3.csv`
- `moldset_unlabeled_cn7.csv`, `moldset_unlabeled_rg3.csv`

```bash
conda env create -f environment.yml
conda run -n kamp2026 python run.py        # full pipeline, CPU only, ~15–40 min
conda run -n kamp2026 python -m pytest     # tests
```

Re-running from a fresh clone regenerates all 72 result files identically (except `run_record.json`, which logs time and commit). Seeds are fixed in `config.py`, and random forest runs single-threaded for determinism.

## Project structure

```
kamp_2026/
├── run.py                 # entry point: runs the full pipeline
├── config.py              # paths and seeds (0–9)
├── configs/               # pre-registered settings and variable dictionary
├── src/
│   ├── framework/         # adapter, diagnose, evaluate, analyze, prioritize, infer, report
│   └── models/            # random / deviation / autoencoder baselines, candidate models
├── results/               # all output tables per product line, plus figures/
├── tests/                 # automated tests for metrics, selection rules, model contracts
├── known_issues/          # bugs found and fixed, with root cause
└── docs/                  # decision log and plan (Korean)
```

Internal working documents (`docs/`, `known_issues/`, `notes/`) are written in Korean.
