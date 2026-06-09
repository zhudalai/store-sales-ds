"""
Streamlit Dashboard: 売上分析 + 需要予測 + レコメンド

対応 JD: データの可視化、管理画面でのグラフ/表表示
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from utils import DB_PATH
from analysis import (
    monthly_trend, sales_by_category, weekday_pattern,
    holiday_vs_normal, sales_by_store_month, top_stores,
)
from recommendation import product_recommendation, store_recommendation

# ============================================================
# ページ設定
# ============================================================

st.set_page_config(
    page_title="Store Sales Dashboard",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# データロード（キャッシュ）
# ============================================================

@st.cache_data(ttl=3600)
def load_data():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = pd.read_sql("SELECT * FROM sales", engine)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=3600)
def load_monthly():
    return monthly_trend()


@st.cache_data(ttl=3600)
def load_categories():
    return sales_by_category()


@st.cache_data(ttl=3600)
def load_weekday():
    return weekday_pattern()


@st.cache_data(ttl=3600)
def load_holiday():
    return holiday_vs_normal()


@st.cache_data(ttl=3600)
def load_top_stores():
    return top_stores()


# ============================================================
# サイドバー
# ============================================================

st.sidebar.title("🏪 Store Sales Dashboard")
page = st.sidebar.radio(
    "ページ選択",
    [
        "📊 売上ダッシュボード",
        "🔮 需要予測",
        "🎯 商品レコメンド",
        "📋 データ品質レポート",
    ],
)

# フィルター
st.sidebar.markdown("---")
st.sidebar.subheader("フィルター")

try:
    df = load_data()
    stores = sorted(df["store_nbr"].unique())
    families = sorted(df["family"].unique())
    date_min = df["date"].min().date()
    date_max = df["date"].max().date()

    selected_stores = st.sidebar.multiselect(
        "店舗選択", stores, default=stores[:5]
    )
    selected_families = st.sidebar.multiselect(
        "カテゴリ選択", families, default=families[:5]
    )
    date_range = st.sidebar.date_input(
        "期間選択", [date_min, date_max],
        min_value=date_min, max_value=date_max,
    )
except Exception as e:
    st.error(f"データ読み込みエラー: {e}")
    st.info("ETL パイプラインを先に実行してください: python src/etl.py")
    st.stop()


# ============================================================
# ページ1: 売上ダッシュボード
# ============================================================

if page == "📊 売上ダッシュボード":
    st.title("📊 売上ダッシュボード")

    # KPI カード
    col1, col2, col3, col4 = st.columns(4)
    total_sales = df["sales"].sum()
    avg_daily = df.groupby("date")["sales"].sum().mean()
    total_stores = df["store_nbr"].nunique()
    total_categories = df["family"].nunique()

    col1.metric("総売上", f"{total_sales/1e6:.1f}M")
    col2.metric("日平均売上", f"{avg_daily/1e3:.0f}K")
    col3.metric("店舗数", total_stores)
    col4.metric("カテゴリ数", total_categories)

    st.markdown("---")

    # 月別トレンド
    st.subheader("月別売上トレンド")
    monthly = load_monthly()
    fig_trend = px.line(
        monthly, x="month", y="total_sales",
        title="月別売上推移",
        labels={"month": "月", "total_sales": "売上"},
    )
    fig_trend.update_xaxes(tickangle=45)
    st.plotly_chart(fig_trend, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        # カテゴリ別ランキング
        st.subheader("カテゴリ別売上ランキング")
        categories = load_categories().head(15)
        fig_cat = px.bar(
            categories, x="total_sales", y="product_category",
            orientation="h",
            title="Top 15 カテゴリ",
            labels={"total_sales": "売上", "product_category": "カテゴリ"},
            color="total_sales",
            color_continuous_scale="Viridis",
        )
        fig_cat.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_right:
        # 曜日別パターン
        st.subheader("曜日別売上パターン")
        weekday = load_weekday()
        fig_wd = px.bar(
            weekday, x="weekday_name", y="avg_sales",
            title="曜日別平均売上",
            labels={"weekday_name": "曜日", "avg_sales": "平均売上"},
            color="avg_sales",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_wd, use_container_width=True)

    # 祝日 vs 平日
    st.subheader("祝日 vs 平日 売上比較")
    holiday = load_holiday()
    fig_hol = make_subplots(rows=1, cols=2, subplot_titles=["平均売上", "レコード数"])
    fig_hol.add_trace(
        go.Bar(x=holiday["day_type"], y=holiday["avg_sales"], name="平均売上"),
        row=1, col=1,
    )
    fig_hol.add_trace(
        go.Bar(x=holiday["day_type"], y=holiday["record_count"], name="レコード数"),
        row=1, col=2,
    )
    st.plotly_chart(fig_hol, use_container_width=True)

    # トップ店舗
    st.subheader("売上トップ店舗")
    top = load_top_stores()
    st.dataframe(top, use_container_width=True)


# ============================================================
# ページ2: 需要予測
# ============================================================

elif page == "🔮 需要予測":
    st.title("🔮 需要予測")

    st.info("""
    このページでは、LightGBM / Prophet モデルによる売上予測結果を表示します。
    `python src/modeling.py` を実行すると予測結果が生成されます。
    """)

    # 店舗選択
    pred_store = st.selectbox("店舗を選択", stores)

    # フィルタリング
    store_data = df[df["store_nbr"] == pred_store].copy()
    store_daily = store_data.groupby("date")["sales"].sum().reset_index()

    # 実績表示
    st.subheader(f"店舗 {pred_store} の売上実績")
    fig_actual = px.line(
        store_daily, x="date", y="sales",
        title=f"店舗 {pred_store} - 日別売上実績",
    )
    st.plotly_chart(fig_actual, use_container_width=True)

    # カテゴリ別内訳
    st.subheader("カテゴリ別売上内訳")
    cat_data = store_data.groupby("family")["sales"].sum().reset_index()
    fig_pie = px.pie(
        cat_data, values="sales", names="family",
        title=f"店舗 {pred_store} - カテゴリ別売上構成",
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # 予測結果（モデル実行後）
    st.subheader("予測結果")
    pred_file = Path("data/processed/predictions.csv")
    if pred_file.exists():
        pred_df = pd.read_csv(pred_file)
        pred_df["date"] = pd.to_datetime(pred_df["date"])
        st.dataframe(pred_df, use_container_width=True)

        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(
            x=store_daily["date"], y=store_daily["sales"],
            name="実績", mode="lines",
        ))
        fig_pred.add_trace(go.Scatter(
            x=pred_df["date"], y=pred_df["predicted"],
            name="予測", mode="lines", line=dict(dash="dash"),
        ))
        fig_pred.update_layout(title="実績 vs 予測")
        st.plotly_chart(fig_pred, use_container_width=True)
    else:
        st.warning("予測結果がありません。modeling.py を実行してください。")


# ============================================================
# ページ3: 商品レコメンド
# ============================================================

elif page == "🎯 商品レコメンド":
    st.title("🎯 商品レコメンド")

    st.subheader("人気カテゴリランキング")
    top_products = product_recommendation(top_n=20)
    fig_rec = px.bar(
        top_products, x="total_sales", y="product_category",
        orientation="h",
        title="売上トップカテゴリ",
        color="total_sales",
        color_continuous_scale="Viridis",
    )
    fig_rec.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_rec, use_container_width=True)

    st.subheader("店舗別レコメンド")
    rec_store = st.selectbox("店舗を選択（レコメンド用）", stores, key="rec_store")
    rec_df = store_recommendation(rec_store)
    st.write(f"店舗 {rec_store} のおすすめカテゴリ:")
    st.dataframe(rec_df, use_container_width=True)

    fig_store_rec = px.bar(
        rec_df, x="product_category", y="total_sales",
        title=f"店舗 {rec_store} - カテゴリ別売上",
        color="total_sales",
    )
    st.plotly_chart(fig_store_rec, use_container_width=True)


# ============================================================
# ページ4: データ品質レポート
# ============================================================

elif page == "📋 データ品質レポート":
    st.title("📋 データ品質レポート")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("基本統計")
        st.write(f"- 総レコード数: {len(df):,}")
        st.write(f"- 日付範囲: {df['date'].min().date()} ~ {df['date'].max().date()}")
        st.write(f"- 店舗数: {df['store_nbr'].nunique()}")
        st.write(f"- カテゴリ数: {df['family'].nunique()}")

    with col2:
        st.subheader("欠損値チェック")
        null_counts = df.isnull().sum()
        null_df = null_counts[null_counts > 0].reset_index()
        null_df.columns = ["カラム", "欠損数"]
        if len(null_df) > 0:
            st.dataframe(null_df, use_container_width=True)
        else:
            st.success("欠損値なし ✅")

    # 売上分布
    st.subheader("売上分布")
    fig_dist = px.histogram(
        df.sample(min(10000, len(df))), x="sales",
        title="売上分布（サンプル 10,000件）",
        nbins=100,
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # 異常値チェック
    st.subheader("異常値チェック")
    q99 = df["sales"].quantile(0.99)
    outliers = df[df["sales"] > q99]
    st.write(f"- 99パーセンタイル: {q99:,.0f}")
    st.write(f"- 異常値候補数: {len(outliers):,} ({len(outliers)/len(df)*100:.2f}%)")
