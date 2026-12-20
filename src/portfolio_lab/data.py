"""Monthly returns of the 12 Fama-French industry portfolios.

The bundled snapshot (``data/ff12_monthly.csv``) covers January 1949 to March 2017 and comes
from Kenneth R. French's Data Library: value-weighted industry returns, the market return
(Mkt-RF + RF) and the one-month T-bill rate (RF), all as decimals.

:func:`fetch_french` downloads the latest version of the same series straight from the
Data Library, so the study can be rerun on current data.
"""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path

import pandas as pd

INDUSTRIES = [
    "NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
    "Telcm", "Utils", "Shops", "Hlth", "Money", "Other",
]  # fmt: skip

INDUSTRY_NAMES = {
    "NoDur": "Consumer non-durables",
    "Durbl": "Consumer durables",
    "Manuf": "Manufacturing",
    "Enrgy": "Energy",
    "Chems": "Chemicals",
    "BusEq": "Business equipment",
    "Telcm": "Telecom",
    "Utils": "Utilities",
    "Shops": "Retail",
    "Hlth": "Healthcare",
    "Money": "Finance",
    "Other": "Other",
}

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"


def load_industries(path: str | Path | None = None) -> pd.DataFrame:
    """Load the industry dataset: 12 industry columns, ``Mkt`` and ``RF``, monthly index.

    With no ``path``, reads the bundled snapshot.
    """
    if path is None:
        source = resources.files("portfolio_lab").joinpath("data/ff12_monthly.csv")
        with source.open("r") as fh:
            df = pd.read_csv(fh, index_col="month")
    else:
        df = pd.read_csv(path, index_col="month")
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


def parse_french_csv(text: str, section: str | None = None) -> pd.DataFrame:
    """Parse one monthly table from a Ken French Data Library CSV file.

    The files hold several tables, each a title line, a header row starting with a comma,
    then ``YYYYMM,value,...`` rows in percent. ``section`` picks the table whose title
    contains it (for example ``"Average Value Weighted Returns -- Monthly"``); without it,
    the first table is used. Missing values (-99.99 or -999) become NaN.
    """
    lines = text.splitlines()
    start = 0
    if section is not None:
        hits = [i for i, line in enumerate(lines) if section.lower() in line.lower()]
        if not hits:
            raise ValueError(f"section {section!r} not found")
        start = hits[0]
    header_idx = next(
        (i for i in range(start, len(lines)) if lines[i].lstrip().startswith(",")), None
    )
    if header_idx is None:
        raise ValueError("no table header found")
    columns = [c.strip() for c in lines[header_idx].split(",")[1:]]
    rows = []
    for line in lines[header_idx + 1 :]:
        parts = [p.strip() for p in line.split(",")]
        if not re.fullmatch(r"\d{6}", parts[0]):
            break  # blank line or the start of the annual table
        rows.append(parts)
    if not rows:
        raise ValueError("table has no monthly rows")
    df = pd.DataFrame([r[1:] for r in rows], columns=columns, dtype=float)
    df.index = pd.PeriodIndex([f"{r[0][:4]}-{r[0][4:]}" for r in rows], freq="M", name="month")
    df = df.mask(df <= -99.99)
    return df / 100.0


def _download(name: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(FRENCH_URL.format(name=name), timeout=timeout) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = zf.namelist()[0]
        return zf.read(member).decode("latin-1")


def fetch_french() -> pd.DataFrame:
    """Download the latest 12-industry and factor files and build the dataset."""
    industries = parse_french_csv(
        _download("12_Industry_Portfolios"), "Average Value Weighted Returns -- Monthly"
    )
    factors = parse_french_csv(_download("F-F_Research_Data_Factors"))
    return combine(industries, factors)


def combine(industries: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Join industry returns with factors into the dataset layout used by the study."""
    df = industries[INDUSTRIES].join(factors[["Mkt-RF", "RF"]], how="inner")
    df["Mkt"] = df.pop("Mkt-RF") + df["RF"]
    df = df[[*INDUSTRIES, "Mkt", "RF"]].dropna()
    df.index.name = "month"
    return df
