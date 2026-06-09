"""
Flask API + Swagger 文档

対応 JD: データ基盤の構築、API 提供
中风险改造: API 文档（Flask + Swagger / Flasgger）

启动:
  python src/api.py

Swagger UI: http://localhost:5000/apidocs
"""

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from flask import Flask, jsonify, request
from flasgger import Swagger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DB_PATH
from recommendation import product_recommendation, store_recommendation

# ============================================================
# Flask App
# ============================================================

app = Flask(__name__)
Swagger(app)

engine = create_engine(f"sqlite:///{DB_PATH}")


# ============================================================
# Health Check
# ============================================================

@app.route("/health", methods=["GET"])
def health():
    """
    Health Check
    ---
    tags:
      - System
    responses:
      200:
        description: API is healthy
    """
    return jsonify({"status": "healthy", "database": str(DB_PATH)})


# ============================================================
# Sales API
# ============================================================

@app.route("/api/v1/sales/summary", methods=["GET"])
def sales_summary():
    """
    売上サマリー
    ---
    tags:
      - Sales
    responses:
      200:
        description: 売上サマリーを返す
    """
    df = pd.read_sql("""
        SELECT
            COUNT(*) as total_records,
            SUM(sales) as total_sales,
            AVG(sales) as avg_sales,
            MIN(date) as start_date,
            MAX(date) as end_date,
            COUNT(DISTINCT store_nbr) as store_count,
            COUNT(DISTINCT family) as category_count
        FROM sales
    """, engine)
    return jsonify(df.to_dict("records")[0])


@app.route("/api/v1/sales/by-store", methods=["GET"])
def sales_by_store():
    """
    店舗別売上
    ---
    tags:
      - Sales
    parameters:
      - name: store_nbr
        in: query
        type: integer
        required: false
        description: 店舗番号
    responses:
      200:
        description: 店舗別売上データ
    """
    store_nbr = request.args.get("store_nbr", type=int)
    sql = """
        SELECT store_nbr, strftime('%Y-%m', date) as month,
               SUM(sales) as total_sales, AVG(sales) as avg_daily_sales
        FROM sales
    """
    params = {}
    if store_nbr:
        sql += " WHERE store_nbr = :store_nbr"
        params["store_nbr"] = store_nbr
    sql += " GROUP BY store_nbr, month ORDER BY store_nbr, month"

    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn, params=params)
    return jsonify(df.to_dict("records"))


@app.route("/api/v1/sales/monthly-trend", methods=["GET"])
def monthly_trend():
    """
    月別売上トレンド
    ---
    tags:
      - Sales
    responses:
      200:
        description: 月別売上トレンド
    """
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT strftime('%Y-%m', date) as month,
                   SUM(sales) as total_sales,
                   AVG(sales) as avg_daily_sales
            FROM sales
            GROUP BY month ORDER BY month
        """), conn)
    return jsonify(df.to_dict("records"))


@app.route("/api/v1/sales/weekday-pattern", methods=["GET"])
def weekday_pattern():
    """
    曜日別売上パターン
    ---
    tags:
      - Sales
    responses:
      200:
        description: 曜日別売上パターン
    """
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT dayofweek,
                   CASE dayofweek
                       WHEN 0 THEN '月' WHEN 1 THEN '火' WHEN 2 THEN '水'
                       WHEN 3 THEN '木' WHEN 4 THEN '金' WHEN 5 THEN '土' WHEN 6 THEN '日'
                   END as weekday_name,
                   AVG(sales) as avg_sales,
                   SUM(sales) as total_sales
            FROM sales GROUP BY dayofweek ORDER BY dayofweek
        """), conn)
    return jsonify(df.to_dict("records"))


# ============================================================
# Recommendation API
# ============================================================

@app.route("/api/v1/recommendations/products", methods=["GET"])
def recommend_products():
    """
    人気商品レコメンド
    ---
    tags:
      - Recommendation
    parameters:
      - name: top_n
        in: query
        type: integer
        default: 10
        description: レコメンド数
    responses:
      200:
        description: 人気商品ランキング
    """
    top_n = request.args.get("top_n", 10, type=int)
    df = product_recommendation(top_n=top_n)
    return jsonify(df.to_dict("records"))


@app.route("/api/v1/recommendations/store/<int:store_id>", methods=["GET"])
def recommend_for_store(store_id):
    """
    店舗別レコメンド
    ---
    tags:
      - Recommendation
    parameters:
      - name: store_id
        in: path
        type: integer
        required: true
        description: 店舗番号
      - name: top_n
        in: query
        type: integer
        default: 5
    responses:
      200:
        description: 店舗向けレコメンド
    """
    top_n = request.args.get("top_n", 5, type=int)
    df = store_recommendation(store_id, top_n=top_n)
    return jsonify(df.to_dict("records"))


# ============================================================
# Data Quality API
# ============================================================

@app.route("/api/v1/quality/report", methods=["GET"])
def quality_report():
    """
    データ品質レポート
    ---
    tags:
      - Quality
    responses:
      200:
        description: データ品質チェック結果
    """
    from data_quality import DataQualityChecker
    checker = DataQualityChecker(str(DB_PATH))
    report = checker.run_all_checks("sales")

    results = []
    for r in report.results:
        results.append({
            "rule_name": r.rule_name,
            "passed": r.passed,
            "details": r.details,
            "severity": r.severity,
        })

    return jsonify({
        "table": report.table_name,
        "total_rows": report.total_rows,
        "timestamp": report.timestamp,
        "overall_passed": report.passed,
        "error_count": report.error_count,
        "warning_count": report.warning_count,
        "results": results,
    })


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    print("Starting Flask API...")
    print("Swagger UI: http://localhost:5000/apidocs")
    app.run(host="0.0.0.0", port=5000, debug=True)
