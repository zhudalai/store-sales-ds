"""
生成逼真的零售模拟数据集（与 Kaggle Store Sales 结构一致）
用于本地开发、测试和面试演示
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

RAW_DIR = Path(__file__).resolve().parent / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. Stores
# ============================================================
store_nbrs = range(1, 55)
cities = ["Quito", "Guayaquil", "Ambato", "Riobamba", "Machala",
          "Loja", "Esmeraldas", "Manta", "Latacunga", "Quevedo"]
states = ["Pichincha", "Guayas", "Tungurahua", "Chimborazo", "El Oro",
          "Loja", "Esmeraldas", "Manabi", "Cotopaxi", "Los Rios"]
store_types = ["A", "B", "C", "D", "E"]
clusters = list(range(1, 18))

stores = pd.DataFrame({
    "store_nbr": list(store_nbrs),
    "city": np.random.choice(cities, len(store_nbrs)),
    "state": np.random.choice(states, len(store_nbrs)),
    "type": np.random.choice(store_types, len(store_nbrs)),
    "cluster": np.random.choice(clusters, len(store_nbrs)),
})
stores.to_csv(RAW_DIR / "stores.csv", index=False)
print(f"stores.csv: {stores.shape}")

# ============================================================
# 2. Holidays
# ============================================================
years = range(2021, 2024)
holiday_dates = []
for y in years:
    holiday_dates.extend([
        {"date": f"{y}-01-01", "type": "Holiday", "locale": "National",
         "locale_name": "Ecuador", "description": "New Year",
         "transferred": False},
        {"date": f"{y}-04-15", "type": "Holiday", "locale": "National",
         "locale_name": "Ecuador", "description": "Good Friday",
         "transferred": False},
        {"date": f"{y}-05-01", "type": "Holiday", "locale": "National",
         "locale_name": "Ecuador", "description": "Labor Day",
         "transferred": False},
        {"date": f"{y}-12-25", "type": "Holiday", "locale": "National",
         "locale_name": "Ecuador", "description": "Christmas",
         "transferred": False},
        {"date": f"{y}-08-10", "type": "Holiday", "locale": "National",
         "locale_name": "Ecuador", "description": "Independence Day",
         "transferred": False},
        {"date": f"{y}-11-02", "type": "Holiday", "locale": "National",
         "locale_name": "Ecuador", "description": "Day of the Dead",
         "transferred": False},
    ])

holidays = pd.DataFrame(holiday_dates)
holidays.to_csv(RAW_DIR / "holidays_events.csv", index=False)
print(f"holidays_events.csv: {holidays.shape}")

# ============================================================
# 3. Oil prices
# ============================================================
dates = pd.date_range("2021-01-01", "2023-12-31")
oil_base_price = 50
oil_prices = []
for i, d in enumerate(dates):
    trend = i * 0.02
    seasonal = 10 * np.sin(2 * np.pi * i / 365)
    noise = np.random.normal(0, 3)
    price = max(20, oil_base_price + trend + seasonal + noise)
    oil_prices.append({"date": d.strftime("%Y-%m-%d"), "dcoilwtico": round(price, 2)})

oil = pd.DataFrame(oil_prices)
# Add some missing values (realistic)
oil.loc[np.random.choice(oil.index, 20, replace=False), "dcoilwtico"] = np.nan
oil.to_csv(RAW_DIR / "oil.csv", index=False)
print(f"oil.csv: {oil.shape}")

# ============================================================
# 4. Train data (main sales data)
# ============================================================
families = [
    "AUTOMOTIVE", "BEVERAGES", "BEAUTY", "BREAD/BAKERY", "CLEANING",
    "DAIRY", "DELI", "EGGS", "GROCERY I", "GROCERY II",
    "HARDWARE", "HOME AND KITCHEN", "LINGERIE", "LIQUOR,WINE,BEER",
    "MAGAZINES", "MEATS", "PERSONAL CARE", "PET SUPPLIES",
    "POULTRY", "PREPARED FOODS", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES",
    "SEAFOOD",
]
family_weights = {
    "GROCERY I": 500, "BEVERAGES": 300, "CLEANING": 250, "PRODUCE": 200,
    "DAIRY": 180, "BREAD/BAKERY": 150, "MEATS": 120, "POULTRY": 110,
    "DELI": 100, "PERSONAL CARE": 90, "EGGS": 80, "GROCERY II": 70,
    "BEAUTY": 60, "HARDWARE": 40, "LINGERIE": 35,
    "PET SUPPLIES": 30, "HOME AND KITCHEN": 45, "SEAFOOD": 25,
    "PREPARED FOODS": 55, "LIQUOR,WINE,BEER": 65,
    "MAGAZINES": 20, "SCHOOL AND OFFICE SUPPLIES": 30, "AUTOMOTIVE": 15,
}

train_dates = pd.date_range("2021-01-01", "2023-08-15")
records = []

print("Generating sales data...")
for store_id in store_nbrs:
    store_type = stores.loc[stores["store_nbr"] == store_id, "type"].values[0]
    store_multiplier = {"A": 1.5, "B": 1.2, "C": 1.0, "D": 0.8, "E": 0.6}[store_type]

    for family in families:
        base_sales = family_weights.get(family, 50) * store_multiplier
        family_idx = families.index(family)

        for date in train_dates:
            # Weekly seasonality
            dow = date.dayofweek
            weekly_factor = [0.9, 0.85, 0.95, 1.0, 1.1, 1.3, 1.2][dow]

            # Yearly seasonality
            day_of_year = date.timetuple().tm_yday
            yearly_factor = 1 + 0.3 * np.sin(2 * np.pi * (day_of_year - 350) / 365)

            # Trend
            days_from_start = (date - train_dates[0]).days
            trend_factor = 1 + days_from_start * 0.0002

            # Holiday
            date_str = date.strftime("%Y-%m-%d")
            is_holiday = date_str in holidays["date"].values
            holiday_factor = 0.3 if is_holiday else 1.0

            # Random noise
            noise = np.random.lognormal(0, 0.3)

            sales = max(0, base_sales * weekly_factor * yearly_factor * trend_factor * holiday_factor * noise)

            # Promotion (random, ~15% of days)
            onpromotion = np.random.choice([0, 1], p=[0.85, 0.15])
            if onpromotion:
                sales *= np.random.uniform(1.1, 1.5)

            records.append({
                "id": len(records),
                "date": date_str,
                "store_nbr": store_id,
                "family": family,
                "sales": round(sales, 2),
                "onpromotion": onpromotion,
            })

train = pd.DataFrame(records)
train.to_parquet(RAW_DIR / "train.parquet", index=False)
train.to_csv(RAW_DIR / "train.csv", index=False)
print(f"train.csv: {train.shape}")

# ============================================================
# 5. Test data (last 16 days)
# ============================================================
test_dates = pd.date_range("2023-08-16", "2023-08-31")
test_records = []
for store_id in store_nbrs:
    for family in families:
        for date in test_dates:
            test_records.append({
                "id": len(test_records),
                "date": date.strftime("%Y-%m-%d"),
                "store_nbr": store_id,
                "family": family,
                "onpromotion": np.random.choice([0, 1], p=[0.85, 0.15]),
            })

test = pd.DataFrame(test_records)
test.to_csv(RAW_DIR / "test.csv", index=False)
print(f"test.csv: {test.shape}")

# ============================================================
# 6. Transactions
# ============================================================
trans_records = []
for store_id in store_nbrs:
    store_type = stores.loc[stores["store_nbr"] == store_id, "type"].values[0]
    trans_mult = {"A": 2000, "B": 1500, "C": 1000, "D": 800, "E": 500}[store_type]
    for date in train_dates:
        dow = date.dayofweek
        factor = [0.9, 0.85, 0.95, 1.0, 1.1, 1.3, 1.2][dow]
        transactions = int(max(100, trans_mult * factor * np.random.lognormal(0, 0.2)))
        trans_records.append({
            "date": date.strftime("%Y-%m-%d"),
            "store_nbr": store_id,
            "transactions": transactions,
        })

transactions = pd.DataFrame(trans_records)
transactions.to_csv(RAW_DIR / "transactions.csv", index=False)
print(f"transactions.csv: {transactions.shape}")

# ============================================================
# Summary
# ============================================================
print("\n=== Data Generation Summary ===")
for f in RAW_DIR.glob("*.csv"):
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name}: {size_kb:.0f} KB")
print(f"\nTotal stores: {len(store_nbrs)}")
print(f"Total families: {len(families)}")
print(f"Date range: {train_dates[0].date()} ~ {test_dates[-1].date()}")
print(f"Total sales records: {len(train):,}")
print(f"Total sales amount: ${train['sales'].sum():,.0f}")
print("\nData generation complete!")
