import numpy as np
import pandas as pd
import pytest

from portfolio_lab.data import INDUSTRIES, combine, load_industries, parse_french_csv
from portfolio_lab.style import style_weights

FRENCH_SAMPLE = """\
  This file was created by CMPT_IND_RETS using the 202410 CRSP database.
  It contains value- and equal-weighted returns for 12 industry portfolios.
  Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Monthly
,NoDur,Durbl,Manuf,Enrgy,Chems,BusEq,Telcm,Utils,Shops,Hlth ,Money,Other
192607,   1.45,  15.55,   4.69,  -1.18,   8.47,   0.94,   0.82,   7.04,   0.11,   1.96,   2.16,   1.32
192608,   3.97,   3.68,   2.81,   3.47,   2.24,   2.57,   2.17,  -1.69,  -0.71, -99.99,   4.25,   2.15

  Average Equal Weighted Returns -- Monthly
,NoDur,Durbl,Manuf,Enrgy,Chems,BusEq,Telcm,Utils,Shops,Hlth ,Money,Other
192607,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99,   9.99
"""

FACTORS_SAMPLE = """\
This file was created using the 202410 CRSP database.

,Mkt-RF,SMB,HML,RF
192607,    2.96,   -2.56,   -2.43,    0.22
192608,    2.64,   -1.17,    3.82,    0.25

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
  1927,   29.47,   -2.46,   -3.75,    3.12
"""


def test_bundled_dataset_is_complete():
    df = load_industries()
    assert list(df.columns) == [*INDUSTRIES, "Mkt", "RF"]
    assert str(df.index[0]) == "1949-01" and str(df.index[-1]) == "2017-03"
    assert not df.isna().any().any()
    assert df.index.is_monotonic_increasing and df.index.is_unique
    # Monthly decimal returns, not percentages.
    assert df[INDUSTRIES].abs().max().max() < 0.5


def test_parse_french_picks_the_requested_section():
    df = parse_french_csv(FRENCH_SAMPLE, "Average Value Weighted Returns -- Monthly")
    assert list(df.columns) == INDUSTRIES  # trailing spaces in "Hlth " are stripped
    assert df.loc[pd.Period("1926-07", "M"), "NoDur"] == pytest.approx(0.0145)
    assert np.isnan(df.loc[pd.Period("1926-08", "M"), "Hlth"])
    assert len(df) == 2


def test_parse_french_stops_before_annual_table():
    df = parse_french_csv(FACTORS_SAMPLE)
    assert len(df) == 2
    assert df.loc[pd.Period("1926-08", "M"), "RF"] == pytest.approx(0.0025)


def test_combine_builds_market_return():
    ind = parse_french_csv(FRENCH_SAMPLE, "Average Value Weighted Returns -- Monthly")
    fac = parse_french_csv(FACTORS_SAMPLE)
    df = combine(ind, fac)
    assert len(df) == 1  # the month with a missing industry return is dropped
    assert df["Mkt"].iloc[0] == pytest.approx(0.0296 + 0.0022)


def test_style_analysis_recovers_true_weights(rng):
    f = rng.normal(0.01, 0.05, size=(200, 5))
    w_true = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
    fit = style_weights(f @ w_true, f)
    np.testing.assert_allclose(fit.weights, w_true, atol=1e-5)
    assert fit.r_squared == pytest.approx(1.0)


def test_market_is_explained_by_industries():
    last_decade = load_industries().iloc[-120:]
    fit = style_weights(last_decade["Mkt"].to_numpy(), last_decade[INDUSTRIES].to_numpy())
    assert fit.r_squared > 0.99
