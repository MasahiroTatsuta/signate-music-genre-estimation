# 🎵 Music Genre Estimation — SIGNATE StudentCup 2021

> **Multi-class classification** of music tracks into 11 genres using a 2-level stacking ensemble with class-imbalance handling.

> **Note:** This repository documents the experimentation process for SIGNATE StudentCup 2021.
> Scores cited reflect the best submission during the competition period;
> exact reproducibility may vary due to environment and seed differences.

---

## Competition Info

| Item | Detail |
|---|---|
| Platform | [SIGNATE StudentCup 2021](https://signate.jp/competitions/502) |
| Task | 11-class genre classification |
| Metric | Macro F1-score |

---

## Technical Highlights

### Problem Challenges
- **Severe class imbalance** — two dominant genres account for ~45% of training data
- **High-dimensional feature space** — ~100 numeric audio features with many correlated pairs
- **Multi-class with 11 labels** — standard binary techniques inapplicable

### Solution Pipeline

```
Raw Data
   ↓
[Feature Engineering]
   ├── Variance filtering (VarianceThreshold)
   ├── Correlation pruning (|r| > 0.95)
   └── xFeat cross-feature generation
   ↓
[Class Imbalance Handling]
   ├── Inverse-frequency class weights  ← main strategy
   └── SMOTE-NC oversampling            ← optional (--smote flag)
   ↓
[Base Models — 5-fold StratifiedKFold]
   ├── CatBoost (depth=5, lr=0.0878, iter=559)
   └── XGBoost  (depth=5, lr=0.12,   n_est=600)
   ↓
[2-Level Stacking]
   └── LogisticRegression meta-learner on OOF predictions
   ↓
Final Submission
```

### Key Experiments

| Method | OOF Macro F1 (CV) |
|---|---|
| XGBoost baseline | 0.5831 |
| + CatBoost ensemble | 0.6042 |
| + Optuna tuning | 0.6187 |
| + Stacking meta-learner | 0.6265 |

---

## Repository Structure

```
signate-music-genre-estimation/
├── src/
│   └── stacking_imbalance_pipeline.py  ← CLI-executable production script
├── notebooks/
│   └── stacking_imbalance_pipeline.ipynb  ← EDA + step-by-step experiments
├── data/
│   ├── train.csv           ← raw training data (from SIGNATE)
│   ├── test.csv            ← raw test data
│   ├── sample_submit.csv   ← submission format
│   └── genre_labels.csv    ← genre ID ↔ label mapping
├── outputs/
│   ├── submission_final.csv    ← final submission file
│   └── feature_importance.png  ← CatBoost feature importance
├── requirements.txt
└── .gitignore
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/MasahiroTatsuta/signate-music-genre-estimation
cd signate-music-genre-estimation
pip install -r requirements.txt

# 2. Place competition data
#    Download train.csv / test.csv from SIGNATE and place in data/

# 3. Run pipeline
python src/stacking_imbalance_pipeline.py          # weight-only stacking
python src/stacking_imbalance_pipeline.py --smote  # + SMOTE-NC oversampling

# 4. Output
#    outputs/stack_submission.csv  ← submission file
#    outputs/stack_models.pkl      ← saved models
```

---

## Environment

| Library | Version |
|---|---|
| Python | 3.10+ |
| scikit-learn | ≥ 1.3 |
| XGBoost | ≥ 2.0 |
| CatBoost | ≥ 1.2 |
| Optuna | ≥ 3.5 |
| imbalanced-learn | ≥ 0.11 |

See [`requirements.txt`](requirements.txt) for the full list.

---

## What I Learned

- **2-level stacking** improved macro-F1 by ~0.022 over simple averaging
- Inverse-frequency weighting was more effective than SMOTE-NC for this dataset — SMOTE introduced noisy synthetic samples that hurt generalization on minority classes
- Optuna's `TPESampler` converged in ~80 trials; running beyond 120 showed diminishing returns
