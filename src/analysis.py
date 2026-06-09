"""
SQL 分析 + 可視化モジュール

対応 JD: データの基本的な集計・可視化、クライアントへのヒアリング（要件定義）
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DB_PATH, FIGURES_DIR, logger

engine = create_engine(f"sqlite:///{DB_PATH}")

# 日本語フォント設定（Windows）
plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "MS Gothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# SQL 分析クエリ
# ============================================================

def query(sql: str) -> pd.DataFrame:
    """SQL を実行して DataFrame で返す"""
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


def sales_by_store_month() -> pd.DataFrame:
    """店舗別・月別売上推移"""
    return query("""
        SELECT
            store_nbr,
            strftime('%Y-%m', date) AS month,
            SUM(sales) AS total_sales,
            AVG(sales) AS avg_daily_sales,
            COUNT(DISTINCT date) AS active_days
        FROM sales
        GROUP BY store_nbr, month
        ORDER BY store_nbr, month
    """)


def sales_by_category() -> pd.DataFrame:
    """カテゴリ別売上ランキング"""
    return query("""
        SELECT
            family AS product_category,
            SUM(sales) AS total_sales,
            AVG(sales) AS avg_daily_sales,
            COUNT(DISTINCT store_nbr) AS store_count
        FROM sales
        GROUP BY family
        ORDER BY total_sales DESC
    """)


def holiday_vs_normal() -> pd.DataFrame:
    """祝日 vs 平日 売上比較"""
    return query("""
        SELECT
            CASE WHEN is_holiday = 1 THEN '祝日' ELSE '平日' END AS day_type,
            AVG(sales) AS avg_sales,
            SUM(sales) AS total_sales,
            COUNT(*) AS record_count
        FROM sales
        GROUP BY is_holiday
    """)


def weekday_pattern() -> pd.DataFrame:
    """曜日別売上パターン"""
    return query("""
        SELECT
            dayofweek,
            CASE dayofweek
                WHEN 0 THEN '月'
                WHEN 1 THEN '火'
                WHEN 2 THEN '水'
                WHEN 3 THEN '木'
                WHEN 4 THEN '金'
                WHEN 5 THEN '土'
                WHEN 6 THEN '日'
            END AS weekday_name,
            AVG(sales) AS avg_sales,
            SUM(sales) AS total_sales
        FROM sales
        GROUP BY dayofweek
        ORDER BY dayofweek
    """)


def monthly_trend() -> pd.DataFrame:
    """月別売上トレンド（全体）"""
    return query("""
        SELECT
            strftime('%Y-%m', date) AS month,
            SUM(sales) AS total_sales,
            AVG(sales) AS avg_daily_sales,
            COUNT(DISTINCT store_nbr) AS active_stores
        FROM sales
        GROUP BY month
        ORDER BY month
    """)


def top_stores(limit: int = 10) -> pd.DataFrame:
    """売上トップ店舗"""
    return query(f"""
        SELECT
            s.store_nbr,
            st.city,
            st.state,
            st.type AS store_type,
            SUM(s.sales) AS total_sales,
            AVG(s.sales) AS avg_daily_sales
        FROM sales s
        LEFT JOIN (
            SELECT DISTINCT store_nbr, city, state, type FROM sales
        ) st ON s.store_nbr = st.store_nbr
        GROUP BY s.store_nbr
        ORDER BY total_sales DESC
        LIMIT {limit}
    """)


# ============================================================
# 可視化
# ============================================================

def plot_monthly_trend(save: bool = True):
    """月別売上トレンド"""
    df = monthly_trend()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["month"], df["total_sales"] / 1e6, marker="o", markersize=3)
    ax.set_title("月別売上トレンド", fontsize=14)
    ax.set_xlabel("月")
    ax.set_ylabel("売上（百万）")
    ax.tick_params(axis="x", rotation=45)
    # 月ラベルを間引く
    n = len(df)
    step = max(1, n // 12)
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels(df["month"].iloc[::step])
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "monthly_trend.png", dpi=150, bbox_inches="tight")
        logger.info("Saved: monthly_trend.png")
    return fig


def plot_category_ranking(top_n: int = 15, save: bool = True):
    """カテゴリ別売上ランキング"""
    df = sales_by_category().head(top_n)
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(
        df["product_category"], df["total_sales"] / 1e6,
        color=sns.color_palette("viridis", len(df)),
    )
    ax.set_title(f"カテゴリ別売上ランキング（Top {top_n}）", fontsize=14)
    ax.set_xlabel("売上（百万）")
    ax.invert_yaxis()
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "category_ranking.png", dpi=150, bbox_inches="tight")
        logger.info("Saved: category_ranking.png")
    return fig


def plot_weekday_pattern(save: bool = True):
    """曜日別売上パターン"""
    df = weekday_pattern()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#3498db"] * 5 + ["#e74c3c"] * 2  # 平日=青, 土日=赤
    ax.bar(df["weekday_name"], df["avg_sales"], color=colors)
    ax.set_title("曜日別平均売上", fontsize=14)
    ax.set_xlabel("曜日")
    ax.set_ylabel("平均売上")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "weekday_pattern.png", dpi=150, bbox_inches="tight")
        logger.info("Saved: weekday_pattern.png")
    return fig


def plot_holiday_comparison(save: bool = True):
    """祝日 vs 平日 売上比較"""
    df = holiday_vs_normal()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 平均売上
    axes[0].bar(df["day_type"], df["avg_sales"], color=["#3498db", "#e74c3c"])
    axes[0].set_title("平均売上: 平日 vs 祝日")
    axes[0].set_ylabel("平均売上")

    # レコード数
    axes[1].bar(df["day_type"], df["record_count"], color=["#3498db", "#e74c3c"])
    axes[1].set_title("レコード数: 平日 vs 祝日")
    axes[1].set_ylabel("レコード数")

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "holiday_comparison.png", dpi=150, bbox_inches="tight")
        logger.info("Saved: holiday_comparison.png")
    return fig


def plot_store_heatmap(save: bool = True):
    """店舗別・月別売上ヒートマップ"""
    df = sales_by_store_month()
    pivot = df.pivot_table(
        index="store_nbr", columns="month",
        values="total_sales", aggfunc="sum"
    )
    # 店舗数が多い場合はトップ20に絞る
    if len(pivot) > 20:
        top_stores = pivot.sum(axis=1).nlargest(20).index
        pivot = pivot.loc[top_stores]

    fig, ax = plt.subplots(figsize=(16, 10))
    sns.heatmap(
        pivot / 1e6, cmap="YlOrRd", ax=ax,
        cbar_kws={"label": "売上（百万）"},
    )
    ax.set_title("店舗別・月別売上ヒートマップ", fontsize=14)
    ax.set_xlabel("月")
    ax.set_ylabel("店舗番号")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "store_heatmap.png", dpi=150, bbox_inches="tight")
        logger.info("Saved: store_heatmap.png")
    return fig


def run_all_analyses():
    """全分析を実行"""
    logger.info("📊 Running all analyses...")

    # SQL 集計
    logger.info("\n--- カテゴリ別売上 ---")
    print(sales_by_category().to_string(index=False))

    logger.info("\n--- 曜日別売上 ---")
    print(weekday_pattern().to_string(index=False))

    logger.info("\n--- 祝日 vs 平日 ---")
    print(holiday_vs_normal().to_string(index=False))

    # 可視化
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_monthly_trend()
    plot_category_ranking()
    plot_weekday_pattern()
    plot_holiday_comparison()
    plot_store_heatmap()

    logger.info("✅ All analyses completed!")
    logger.info(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    run_all_analyses()
