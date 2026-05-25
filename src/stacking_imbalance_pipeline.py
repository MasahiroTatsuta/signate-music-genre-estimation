"""
stacking_imbalance_pipeline.py
-------------------------------
2-level stacking ensemble for SIGNATE StudentCup 2021 – Music Genre Estimation

Pipeline Overview
-----------------
1. Class-balanced base models
   - CatBoost  (class_weights=inverse frequency)
   - XGBoost   (scale_pos_weight per class)
2. Optional oversampling with SMOTE-NC
3. Out-of-fold predictions (5-fold StratifiedKFold) -> meta-features
4. Meta-learner: LogisticRegression (class_weight="balanced")

Usage
-----
# Weight-only stacking (default)
python src/stacking_imbalance_pipeline.py

# SMOTE + stacking
python src/stacking_imbalance_pipeline.py --smote

Requirements
------------
pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

# Optional SMOTE-NC
try:
    from imblearn.over_sampling import SMOTENC
    _has_smote = True
except ImportError:
    _has_smote = False

# ─────────────────────────────────────────────────────────────────────────────
# Paths  (relative to repo root)
# ─────────────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).resolve().parent.parent
TRAIN_CSV  = BASE / "data" / "train.csv"
TEST_CSV   = BASE / "data" / "test.csv"
OUT_DIR    = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Music genre stacking pipeline")
    parser.add_argument(
        "--smote", action="store_true",
        help="Enable SMOTE-NC oversampling (requires imbalanced-learn)"
    )
    parser.add_argument(
        "--train-csv", default=str(TRAIN_CSV),
        help="Path to training CSV (default: data/train.csv)"
    )
    parser.add_argument(
        "--test-csv", default=str(TEST_CSV),
        help="Path to test CSV (default: data/test.csv)"
    )
    parser.add_argument(
        "--out-dir", default=str(OUT_DIR),
        help="Output directory (default: outputs/)"
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────
def macro_f1(y_true: np.ndarray, pred) -> float:
    """Safe macro-F1 for both label arrays and probability matrices."""
    if isinstance(pred, np.ndarray):
        if pred.ndim == 2 and pred.shape[1] > 1:
            pred = np.argmax(pred, axis=1)
        else:
            pred = pred.reshape(-1)
    return f1_score(y_true, pred.astype(int), average="macro")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    if args.smote and not _has_smote:
        raise SystemExit(
            "imbalanced-learn is not installed.\n"
            "Run: pip install imbalanced-learn"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────────
    train_df = pd.read_csv(args.train_csv)
    X_test   = pd.read_csv(args.test_csv)

    X_full = train_df.drop(columns=["genre"])
    y_full = train_df["genre"].values
    n_classes = len(np.unique(y_full))

    # ── Class weights (inverse frequency) ────────────────────────────────────
    class_freq   = train_df["genre"].value_counts(normalize=True).sort_index()
    class_weight = (1 / class_freq).to_dict()

    # ── Cross-validation setup ────────────────────────────────────────────────
    kfold    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_cat  = np.zeros((len(train_df), n_classes))
    oof_xgb  = np.zeros_like(oof_cat)

    cat_model = None
    xgb_model = None

    print(f"Training with {'SMOTE-NC + ' if args.smote else ''}stacking ensemble …\n")

    for fold, (tr_idx, val_idx) in enumerate(kfold.split(X_full, y_full), 1):
        X_tr, y_tr   = X_full.iloc[tr_idx].copy(), y_full[tr_idx].copy()
        X_val, y_val = X_full.iloc[val_idx], y_full[val_idx]

        # ── Optional SMOTE-NC ─────────────────────────────────────────────────
        if args.smote:
            cat_col_indices = [
                i for i, c in enumerate(X_tr.columns)
                if c.startswith(("tempo_", "region_", "tempo_bin_"))
            ]
            sm = SMOTENC(categorical_features=cat_col_indices, random_state=42)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

        # ── CatBoost (CPU) ────────────────────────────────────────────────────
        from catboost import CatBoostClassifier, Pool

        cat_model = CatBoostClassifier(
            loss_function="MultiClass",
            depth=5,
            learning_rate=0.0878,
            l2_leaf_reg=3.4,
            iterations=559,
            class_weights=class_weight,
            random_state=42,
            verbose=False,
        )
        cat_model.fit(Pool(X_tr, y_tr))
        oof_cat[val_idx] = cat_model.predict_proba(X_val)

        # ── XGBoost (CPU) ─────────────────────────────────────────────────────
        from xgboost import XGBClassifier

        xgb_model = XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            tree_method="hist",          # CPU
            learning_rate=0.12,
            max_depth=5,
            n_estimators=600,
            subsample=0.8,
            colsample_bytree=0.7,
            random_state=42,
            eval_metric="mlogloss",
            verbosity=0,
        )
        xgb_model.fit(X_tr, y_tr)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)

        fold_f1 = macro_f1(y_val, (oof_cat[val_idx] + oof_xgb[val_idx]) / 2)
        print(f"  Fold {fold}  avg-ensemble macro-F1 = {fold_f1:.4f}")

    # ── Build meta-features ───────────────────────────────────────────────────
    meta_X    = np.hstack([oof_cat, oof_xgb])
    meta_test = np.hstack([
        cat_model.predict_proba(X_test),
        xgb_model.predict_proba(X_test),
    ])

    # ── Meta-learner ──────────────────────────────────────────────────────────
    meta = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        multi_class="multinomial",
    )
    meta.fit(meta_X, y_full)

    train_f1 = macro_f1(y_full, meta.predict(meta_X))
    print(f"\nMeta-learner train macro-F1 = {train_f1:.4f}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    final_preds = meta.predict(meta_test)
    submission  = pd.DataFrame({"genre": final_preds})
    sub_path    = out_dir / "stack_submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"Submission saved → {sub_path}")

    model_path = out_dir / "stack_models.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"cat": cat_model, "xgb": xgb_model, "meta": meta}, f)
    print(f"Models saved     → {model_path}")


if __name__ == "__main__":
    main()
