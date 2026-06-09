-- ============================================================
-- 核心業務 SQL クエリ集
-- 対応 JD: データの基本的な集計・可視化
-- ============================================================

-- 1. 店舗別・月別売上推移
SELECT
    store_nbr,
    strftime('%Y-%m', date) AS month,
    SUM(sales) AS total_sales,
    AVG(sales) AS avg_daily_sales,
    COUNT(DISTINCT date) AS active_days
FROM sales
GROUP BY store_nbr, month
ORDER BY store_nbr, month;

-- 2. カテゴリ別売上ランキング
SELECT
    family AS product_category,
    SUM(sales) AS total_sales,
    AVG(sales) AS avg_daily_sales,
    COUNT(DISTINCT store_nbr) AS store_count
FROM sales
GROUP BY family
ORDER BY total_sales DESC;

-- 3. 祝日 vs 平日 売上比較
SELECT
    CASE WHEN is_holiday = 1 THEN '祝日' ELSE '平日' END AS day_type,
    AVG(sales) AS avg_sales,
    SUM(sales) AS total_sales,
    COUNT(*) AS record_count
FROM sales
GROUP BY is_holiday;

-- 4. 曜日別売上パターン
SELECT
    dayofweek,
    CASE dayofweek
        WHEN 0 THEN '月' WHEN 1 THEN '火' WHEN 2 THEN '水'
        WHEN 3 THEN '木' WHEN 4 THEN '金' WHEN 5 THEN '土' WHEN 6 THEN '日'
    END AS weekday_name,
    AVG(sales) AS avg_sales,
    SUM(sales) AS total_sales
FROM sales
GROUP BY dayofweek
ORDER BY dayofweek;

-- 5. 月別売上トレンド（全体）
SELECT
    strftime('%Y-%m', date) AS month,
    SUM(sales) AS total_sales,
    AVG(sales) AS avg_daily_sales,
    COUNT(DISTINCT store_nbr) AS active_stores
FROM sales
GROUP BY month
ORDER BY month;

-- 6. 原油価格と売上の相関
SELECT
    strftime('%Y-%m', s.date) AS month,
    AVG(s.sales) AS avg_sales,
    AVG(o.dcoilwtico) AS avg_oil_price
FROM sales s
LEFT JOIN (
    SELECT date, dcoilwtico FROM sales GROUP BY date
) o ON s.date = o.date
GROUP BY month
ORDER BY month;

-- 7. 店舗タイプ別売上比較
SELECT
    type AS store_type,
    COUNT(DISTINCT store_nbr) AS store_count,
    AVG(sales) AS avg_sales,
    SUM(sales) AS total_sales
FROM sales
WHERE type IS NOT NULL AND type != ''
GROUP BY type
ORDER BY avg_sales DESC;

-- 8. プロモーション効果分析
SELECT
    CASE WHEN onpromotion > 0 THEN 'プロモーションあり' ELSE 'プロモーションなし' END AS promo_status,
    AVG(sales) AS avg_sales,
    COUNT(*) AS record_count
FROM sales
GROUP BY CASE WHEN onpromotion > 0 THEN 1 ELSE 0 END;
