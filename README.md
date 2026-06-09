# Store Sales Forecasting & Recommendation System

## プロジェクト概要

小売業の売上データを用いた端到端データサイエンスプロジェクト。
データ基盤構築 → 機械学習による需要予測 → レコメンドシステム → ビジネス提案まで一貫して実装。

## 技術スタック

- **言語**: Python 3.11
- **データ処理**: Pandas, NumPy, SQLAlchemy
- **機械学習**: Scikit-learn, LightGBM, Prophet
- **可視化**: Matplotlib, Seaborn, Plotly, Streamlit
- **データベース**: SQLite (local) / PostgreSQL (production)
- **デプロイ**: Docker, Docker Compose

## クイックスタート

```bash
# 環境構築
conda create -n store-sales python=3.11 -y
conda activate store-sales
pip install -r requirements.txt

# ETL 実行
python src/etl.py

# モデル学習
python src/modeling.py

# Dashboard 起動
streamlit run app.py
```

## プロジェクト構造

```
store-sales-ds/
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── app.py                    # Streamlit Dashboard
├── data/
│   ├── raw/                  # 原始データ
│   └── processed/            # 加工後データ
├── src/
│   ├── etl.py                # ETL パイプライン
│   ├── analysis.py           # SQL 分析 + 可視化
│   ├── modeling.py           # ML モデル
│   ├── recommendation.py     # レコメンドモジュール
│   └── utils.py              # ユーティリティ
├── notebooks/
│   ├── 01_eda.ipynb          # 探索的データ分析
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
├── docs/
│   └── business_proposal.md  # ビジネス提案
├── tests/
│   ├── test_etl.py
│   └── test_model.py
└── reports/
    ├── figures/
    └── interview_pack/
```
