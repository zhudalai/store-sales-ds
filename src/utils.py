"""ユーティリティ関数"""

import os
import logging
from pathlib import Path

import pandas as pd

# パス設定
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DB_PATH = PROCESSED_DIR / "sales.db"

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def ensure_dirs():
    """必要なディレクトリを作成"""
    for d in [RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_raw_data(data_dir: Path = None) -> dict[str, pd.DataFrame]:
    """原始 CSV データを読み込む"""
    if data_dir is None:
        data_dir = RAW_DIR

    files = {
        "train": "train.csv",
        "test": "test.csv",
        "stores": "stores.csv",
        "oil": "oil.csv",
        "holidays": "holidays_events.csv",
        "transactions": "transactions.csv",
    }

    dfs = {}
    for name, fname in files.items():
        fpath = data_dir / fname
        if fpath.exists():
            dfs[name] = pd.read_csv(fpath)
            logger.info(f"Loaded {fname}: {dfs[name].shape}")
        else:
            logger.warning(f"Not found: {fpath}")

    return dfs


def save_figure(fig, name: str, dir: Path = None):
    """図を保存"""
    if dir is None:
        dir = FIGURES_DIR
    dir.mkdir(parents=True, exist_ok=True)
    path = dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved figure: {path}")
