# 🎵 Music Genre Estimation — SIGNATE StudentCup 2021

> **11ジャンルの音楽ジャンル分類タスク**  
> クラス不均衡対策を組み込んだ 2段階スタッキングアンサンブルによるマルチクラス分類。

> **注記:**  
> このリポジトリは SIGNATE StudentCup 2021 における実験プロセスを記録したものです。  
> 記載されているスコアはコンペ期間中のベスト提出結果であり、環境や乱数シードの違いにより完全再現できない場合があります。

---

# コンペ概要

| 項目 | 内容 |
|---|---|
| プラットフォーム | SIGNATE StudentCup 2021 |
| タスク | 11クラス音楽ジャンル分類 |
| 評価指標 | Macro F1-score |

---

# 技術的ハイライト

## 問題の難しさ

- **深刻なクラス不均衡**  
  → 上位2ジャンルだけで学習データの約45%を占有

- **高次元特徴量空間**  
  → 約100種類の音響特徴量が存在し、強い相関を持つ特徴量ペアが多数存在

- **11クラスのマルチクラス分類**  
  → 一般的な二値分類テクニックをそのまま適用できない

---

## ソリューションパイプライン

```text
Raw Data
   ↓
[Feature Engineering]
   ├── 分散フィルタリング（VarianceThreshold）
   ├── 相関削減（|r| > 0.95）
   └── xFeat による交差特徴量生成
   ↓
[Class Imbalance Handling]
   ├── 逆頻度クラス重み付け ← 主戦略
   └── SMOTE-NC オーバーサンプリング ← 任意（--smote フラグ）
   ↓
[Base Models — 5-fold StratifiedKFold]
   ├── CatBoost
   │      ├── depth=5
   │      ├── lr=0.0878
   │      └── iter=559
   └── XGBoost
          ├── depth=5
          ├── lr=0.12
          └── n_est=600
   ↓
[2-Level Stacking]
   └── OOF予測を用いた LogisticRegression メタ学習器
   ↓
Final Submission
```

---

## 主な実験結果

| 手法 | OOF Macro F1（CV） |
|---|---|
| XGBoost ベースライン | 0.5831 |
| + CatBoost アンサンブル | 0.6042 |
| + Optuna チューニング | 0.6187 |
| + スタッキングメタ学習器 | 0.6265 |

---

# リポジトリ構成

```text
signate-music-genre-estimation/
├── src/
│   └── stacking_imbalance_pipeline.py
│          ← CLI実行可能な本番用スクリプト
│
├── notebooks/
│   └── stacking_imbalance_pipeline.ipynb
│          ← EDA + ステップごとの実験
│
├── data/
│   ├── train.csv
│   │      ← 学習データ（SIGNATE提供）
│   ├── test.csv
│   │      ← テストデータ
│   ├── sample_submit.csv
│   │      ← 提出フォーマット
│   └── genre_labels.csv
│          ← genre ID ↔ ラベル対応表
│
├── outputs/
│   ├── submission_final.csv
│   │      ← 最終提出ファイル
│   └── feature_importance.png
│          ← CatBoost特徴量重要度
│
├── requirements.txt
└── .gitignore
```

---

# クイックスタート

```bash
# 1. Clone & install
git clone https://github.com/MasahiroTatsuta/signate-music-genre-estimation
cd signate-music-genre-estimation

pip install -r requirements.txt

# 2. コンペデータ配置
#    SIGNATEから train.csv / test.csv を取得して data/ に配置

# 3. パイプライン実行
python src/stacking_imbalance_pipeline.py

# 重み付け + SMOTE-NC オーバーサンプリング版
python src/stacking_imbalance_pipeline.py --smote

# 4. 出力
#    outputs/stack_submission.csv ← 提出ファイル
#    outputs/stack_models.pkl     ← 保存済みモデル
```

---

# 実行環境

| ライブラリ | バージョン |
|---|---|
| Python | 3.10+ |
| scikit-learn | ≥ 1.3 |
| XGBoost | ≥ 2.0 |
| CatBoost | ≥ 1.2 |
| Optuna | ≥ 3.5 |
| imbalanced-learn | ≥ 0.11 |

完全な一覧は `requirements.txt` を参照してください。

---

# 学んだこと

- **2段階スタッキング** により、単純平均アンサンブルと比較して Macro-F1 が約 `+0.022` 改善した

- このデータセットでは、SMOTE-NC よりも **逆頻度クラス重み付け** の方が有効だった  
  → SMOTE による人工サンプルが minority class の汎化性能を悪化させた

- Optuna の `TPESampler` は約80 trialでほぼ収束し、120 trial を超えると改善幅が急激に小さくなった
