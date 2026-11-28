from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_COMMIT = "6d886c6aa755ab28354ff99d95e2ed6f3ba872b6"
SOURCE_URL = (
    "https://raw.githubusercontent.com/ArturSepp/TrendFollowingSystems/"
    f"{SOURCE_COMMIT}/src/trendfollowing/resources/futures/tf_system_data_prices.csv"
)
SOURCE_SHA256 = "454c0292dea4d817526042ff10db9e7b35b6c5c1ebb210f97ca97a449a739ace"
DEFAULT_PATH = Path("data") / "tf_system_data_prices.csv"

MARKETS = {
    "CL1 Comdty": ("WTI crude", "energy"),
    "CO1 Comdty": ("Brent crude", "energy"),
    "HO1 Comdty": ("ULSD", "energy"),
    "XB1 Comdty": ("RBOB gasoline", "energy"),
    "QS1 Comdty": ("Gasoil", "energy"),
    "CUA1 Comdty": ("Ethanol", "energy"),
    "NG1 Comdty": ("Natural gas", "energy"),
    "GC1 Comdty": ("Gold", "metals"),
    "HG1 Comdty": ("Copper", "metals"),
    "SI1 Comdty": ("Silver", "metals"),
    "PL1 Comdty": ("Platinum", "metals"),
    "PA1 Comdty": ("Palladium", "metals"),
    "SCO1 Comdty": ("Iron ore", "metals"),
    "C 1 Comdty": ("Corn", "grains"),
    "W 1 Comdty": ("Chicago wheat", "grains"),
    "KW1 Comdty": ("Kansas wheat", "grains"),
    "MWE1 Comdty": ("Minneapolis wheat", "grains"),
    "CA1 Comdty": ("Milling wheat", "grains"),
    "S 1 Comdty": ("Soybeans", "grains"),
    "SM1 Comdty": ("Soybean meal", "grains"),
    "BO1 Comdty": ("Soybean oil", "grains"),
    "RS1 Comdty": ("Canola", "grains"),
    "IJ1 Comdty": ("Rapeseed", "grains"),
    "LC1 Comdty": ("Live cattle", "livestock"),
    "LH1 Comdty": ("Lean hogs", "livestock"),
    "FC1 Comdty": ("Feeder cattle", "livestock"),
    "SB1 Comdty": ("Sugar No. 11", "softs"),
    "QW1 Comdty": ("White sugar", "softs"),
    "KC1 Comdty": ("Arabica coffee", "softs"),
    "DF1 Comdty": ("Robusta coffee", "softs"),
    "CC1 Comdty": ("NY cocoa", "softs"),
    "QC1 Comdty": ("London cocoa", "softs"),
    "CT1 Comdty": ("Cotton", "softs"),
}

DAILY_LIMIT_MARKETS = frozenset(
    {
        "C 1 Comdty",
        "W 1 Comdty",
        "KW1 Comdty",
        "MWE1 Comdty",
        "S 1 Comdty",
        "SM1 Comdty",
        "BO1 Comdty",
        "RS1 Comdty",
        "LC1 Comdty",
        "LH1 Comdty",
        "FC1 Comdty",
        "CT1 Comdty",
    }
)

SECTORS = ("energy", "metals", "grains", "livestock", "softs")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(path: Path = DEFAULT_PATH, url: str = SOURCE_URL, expected_sha256: str = SOURCE_SHA256) -> Path:
    path = Path(path)
    if path.exists() and sha256(path) == expected_sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
        shutil.copyfileobj(response, fh)
    actual = sha256(tmp)
    if expected_sha256 and actual != expected_sha256:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}")
    tmp.replace(path)
    return path


def load_prices(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    columns = [c for c in MARKETS if c in prices.columns]
    prices = prices[columns].astype(float)
    return prices.where(prices > 0)


def log_returns(prices: pd.DataFrame, min_obs: int = 2500, start: str | None = "1970-01-01") -> pd.DataFrame:
    returns = np.log(prices).diff()
    returns = returns.where(prices.notna() & prices.shift(1).notna())
    if start is not None:
        returns = returns.loc[start:]
    returns = returns.where(returns != 0.0)
    returns = returns[returns.notna().any(axis=1)]
    keep = [c for c in returns.columns if returns[c].notna().sum() >= min_obs]
    return returns[keep]


def market_groups(columns) -> dict[str, list[str]]:
    groups = {"all": list(columns)}
    for sector in SECTORS:
        members = [c for c in columns if MARKETS[c][1] == sector]
        if members:
            groups[sector] = members
    groups["no daily limits"] = [c for c in columns if c not in DAILY_LIMIT_MARKETS]
    return groups


def market_series(returns: pd.DataFrame, column: str) -> pd.Series:
    return returns[column].dropna()
