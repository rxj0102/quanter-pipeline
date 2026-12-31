import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from quanter import crypto_paper as cp

START = cp.FIRST_TRADE - timedelta(days=130)
DAYS = pd.date_range(START, periods=160)


def panel(btc_drift=0.002):
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.02, (160, 12))
    r[:, 0] = btc_drift
    names = ["BTCUSDT"] + [f"C{i}USDT" for i in range(1, 12)]
    close = pd.DataFrame(np.cumprod(1 + r, 0), index=DAYS, columns=names)
    return close, close * 0 + 1e6


def empty():
    return pd.DataFrame(columns=cp.COLS)


def test_day_by_day_equals_all_at_once():
    c, v = panel()
    end = cp.FIRST_TRADE + timedelta(days=20)
    once = cp.advance(empty(), c, v, end)
    log = empty()
    for k in range(21):
        log = cp.advance(log, c, v, cp.FIRST_TRADE + timedelta(days=k))
    assert list(once["date"]) == list(log["date"]) and len(log) == 21
    assert np.allclose(once["net_return"].astype(float), log["net_return"].astype(float), atol=1e-5)


def test_old_rows_never_change():
    c, v = panel()
    log = cp.advance(empty(), c, v, cp.FIRST_TRADE + timedelta(days=5))
    c2 = c * 3
    more = cp.advance(log, c2, v, cp.FIRST_TRADE + timedelta(days=9))
    pd.testing.assert_frame_equal(more.iloc[:6], log)


def test_first_day_only_pays_the_cost():
    c, v = panel()
    log = cp.advance(empty(), c, v, cp.FIRST_TRADE)
    assert log["net_return"].iloc[0] == pytest.approx(-cp.COST) and log["btc_return"].iloc[0] == 0


def test_the_pick_ignores_the_trade_day():
    c, v = panel()
    a = json.loads(cp.advance(empty(), c, v, cp.FIRST_TRADE)["weights"].iloc[0])
    c2 = c.copy()
    c2.loc[cp.FIRST_TRADE] *= np.linspace(0.5, 2, 12)
    b = json.loads(cp.advance(empty(), c2, v, cp.FIRST_TRADE)["weights"].iloc[0])
    assert a == b and len(a) == cp.TOP


def test_cash_when_bitcoin_is_falling():
    c, v = panel(btc_drift=-0.002)
    log = cp.advance(empty(), c, v, cp.FIRST_TRADE + timedelta(days=3))
    assert json.loads(log["weights"].iloc[-1]) == {} and (log["net_return"] == 0).all()
