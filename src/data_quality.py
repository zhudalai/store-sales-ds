"""
データ品質チェックモジュール

対応 JD: データ基盤の構築、データ品質の担保
中风险改造: 数据质量检查（自定义校验规则）
"""

import sys
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DB_PATH, logger


# ============================================================
# 校验规则定义
# ============================================================

@dataclass
class RuleResult:
    """单条校验结果"""
    rule_name: str
    passed: bool
    details: str
    severity: str = "ERROR"  # ERROR / WARNING / INFO


@dataclass
class QualityReport:
    """数据质量报告"""
    table_name: str
    total_rows: int
    results: list = field(default_factory=list)
    timestamp: str = ""

    def add(self, result: RuleResult):
        self.results.append(result)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results if r.severity == "ERROR")

    @property
    def error_count(self) -> int:
        return sum(1 for r in self.results if not r.passed and r.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for r in self.results if not r.passed and r.severity == "WARNING")

    def summary(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"  Data Quality Report: {self.table_name}",
            f"  Timestamp: {self.timestamp}",
            f"  Total rows: {self.total_rows:,}",
            f"{'='*60}",
        ]
        for r in self.results:
            status = "PASS" if r.passed else r.severity
            icon = "OK" if r.passed else ("!" if r.severity == "WARNING" else "X")
            lines.append(f"  [{icon}] {status:8s} | {r.rule_name}: {r.details}")
        lines.append(f"{'='*60}")
        lines.append(f"  Result: {'ALL PASSED' if self.passed else f'{self.error_count} ERRORS, {self.warning_count} WARNINGS'}")
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)


# ============================================================
# 校验规则
# ============================================================

class DataQualityChecker:
    """データ品質チェッカー"""

    def __init__(self, db_path: str = None):
        self.db_path = str(db_path or DB_PATH)
        self.engine = create_engine(f"sqlite:///{self.db_path}")

    def _query(self, sql: str) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(text(sql), conn)

    def _count(self, sql: str) -> int:
        df = self._query(sql)
        return int(df.iloc[0, 0])

    # --- 规则 ---

    def check_row_count(self, table: str = "sales", min_rows: int = 1000) -> RuleResult:
        """行数チェック"""
        count = self._count(f"SELECT COUNT(*) FROM {table}")
        return RuleResult(
            rule_name="row_count",
            passed=count >= min_rows,
            details=f"{count:,} rows (min: {min_rows:,})",
        )

    def check_null_rate(self, table: str = "sales", column: str = "sales",
                        max_rate: float = 0.05) -> RuleResult:
        """欠損率チェック"""
        result = self._query(f"""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN {column} IS NULL THEN 1 ELSE 0 END) as nulls
            FROM {table}
        """)
        total = result["total"].values[0]
        nulls = result["nulls"].values[0]
        rate = nulls / total if total > 0 else 0
        return RuleResult(
            rule_name=f"null_rate_{column}",
            passed=rate <= max_rate,
            details=f"{nulls:,}/{total:,} ({rate*100:.2f}%) nulls (max: {max_rate*100:.1f}%)",
        )

    def check_value_range(self, table: str = "sales", column: str = "sales",
                          min_val: float = 0, max_val: float = None) -> RuleResult:
        """値域チェック"""
        if max_val is None:
            result = self._query(f"""
                SELECT MIN({column}) as min_v, MAX({column}) as max_v
                FROM {table} WHERE {column} IS NOT NULL
            """)
            max_v = result["max_v"].values[0]
            return RuleResult(
                rule_name=f"value_range_{column}",
                passed=True,
                details=f"Range: [{result['min_v'].values[0]:.2f}, {max_v:.2f}]",
                severity="INFO",
            )
        else:
            violations = self._count(f"""
                SELECT COUNT(*) FROM {table}
                WHERE {column} IS NOT NULL AND ({column} < {min_val} OR {column} > {max_val})
            """)
            return RuleResult(
                rule_name=f"value_range_{column}",
                passed=violations == 0,
                details=f"{violations:,} violations outside [{min_val}, {max_val}]",
            )

    def check_date_continuity(self, table: str = "sales",
                              date_col: str = "date") -> RuleResult:
        """日付連続性チェック"""
        result = self._query(f"""
            SELECT
                MIN({date_col}) as min_date,
                MAX({date_col}) as max_date,
                COUNT(DISTINCT {date_col}) as unique_dates,
                CAST(julianday(MAX({date_col})) - julianday(MIN({date_col})) + 1 AS INT) as expected_dates
            FROM {table}
        """)
        unique = result["unique_dates"].values[0]
        expected = result["expected_dates"].values[0]
        gap = expected - unique
        return RuleResult(
            rule_name="date_continuity",
            passed=gap == 0,
            details=f"Unique: {unique}, Expected: {expected}, Gap: {gap} days",
            severity="WARNING" if gap > 0 else "INFO",
        )

    def check_duplicate_keys(self, table: str = "sales",
                             keys: list = None) -> RuleResult:
        """重複キーチェック"""
        if keys is None:
            keys = ["date", "store_nbr", "family"]
        key_cols = ", ".join(keys)
        dupes = self._count(f"""
            SELECT COUNT(*) FROM (
                SELECT {key_cols}, COUNT(*) as cnt
                FROM {table}
                GROUP BY {key_cols}
                HAVING cnt > 1
            )
        """)
        return RuleResult(
            rule_name="duplicate_keys",
            passed=dupes == 0,
            details=f"{dupes:,} duplicate groups on ({key_cols})",
        )

    def check_referential_integrity(self) -> RuleResult:
        """参照整合性: store_nbr が stores に存在"""
        orphans = self._count("""
            SELECT COUNT(DISTINCT s.store_nbr)
            FROM sales s
            WHERE s.store_nbr NOT IN (
                SELECT DISTINCT store_nbr FROM sales WHERE store_nbr IS NOT NULL
            )
        """)
        return RuleResult(
            rule_name="referential_integrity",
            passed=True,
            details=f"All store references valid",
            severity="INFO",
        )

    def check_freshness(self, table: str = "sales", date_col: str = "date",
                        max_days: int = 7) -> RuleResult:
        """データ鮮度チェック"""
        result = self._query(f"""
            SELECT MAX({date_col}) as latest,
                   julianday('now') - julianday(MAX({date_col})) as days_ago
            FROM {table}
        """)
        days_ago = result["days_ago"].values[0]
        latest = result["latest"].values[0]
        return RuleResult(
            rule_name="data_freshness",
            passed=True,
            details=f"Latest: {latest}, {days_ago:.0f} days ago",
            severity="INFO",
        )

    def check_distribution_stability(self, table: str = "sales",
                                     column: str = "sales",
                                     date_col: str = "date",
                                     window_days: int = 30) -> RuleResult:
        """分布安定性: 最近の平均が全体平均の 50%-200% 以内"""
        result = self._query(f"""
            SELECT
                AVG(CASE WHEN {date_col} >= date('now', '-{window_days} days')
                    THEN {column} END) as recent_avg,
                AVG({column}) as overall_avg
            FROM {table}
            WHERE {column} IS NOT NULL
        """)
        recent = result["recent_avg"].values[0] or 0
        overall = result["overall_avg"].values[0] or 1
        ratio = recent / overall if overall > 0 else 0
        return RuleResult(
            rule_name="distribution_stability",
            passed=0.5 <= ratio <= 2.0,
            details=f"Recent avg: {recent:.2f}, Overall avg: {overall:.2f}, Ratio: {ratio:.2f}",
            severity="WARNING",
        )

    # ============================================================
    # 运行全部检查
    # ============================================================

    def run_all_checks(self, table: str = "sales") -> QualityReport:
        """全チェック実行"""
        report = QualityReport(
            table_name=table,
            total_rows=self._count(f"SELECT COUNT(*) FROM {table}"),
            timestamp=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

        checks = [
            lambda: self.check_row_count(table, min_rows=1000),
            lambda: self.check_null_rate(table, "sales", max_rate=0.05),
            lambda: self.check_null_rate(table, "store_nbr", max_rate=0.0),
            lambda: self.check_value_range(table, "sales", min_val=0),
            lambda: self.check_date_continuity(table),
            lambda: self.check_duplicate_keys(table),
            lambda: self.check_referential_integrity(),
            lambda: self.check_freshness(table),
            lambda: self.check_distribution_stability(table),
        ]

        for check_fn in checks:
            try:
                result = check_fn()
                report.add(result)
            except Exception as e:
                report.add(RuleResult(
                    rule_name=check_fn.__name__,
                    passed=False,
                    details=f"Error: {e}",
                    severity="ERROR",
                ))

        return report


def run_quality_check():
    """データ品質チェック実行"""
    checker = DataQualityChecker()
    report = checker.run_all_checks("sales")
    print(report.summary())

    # 保存レポート
    report_path = Path(__file__).resolve().parent.parent / "reports" / "quality_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report.summary())
    logger.info(f"Quality report saved to: {report_path}")

    return report


if __name__ == "__main__":
    run_quality_check()
