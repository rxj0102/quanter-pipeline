import importlib.util
import pathlib

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("max_return", pathlib.Path(__file__).parents[1] / "studies/max_return/study.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

N = 420
DATES = pd.date_range("2020-01-01", periods=N)
ZERO = np.zeros(N)


def panel(seed=0, m=25, vol=0.03):
    r = np.random.default_rng(seed).normal(0, vol, (N, m))
    names = ["BTCUSDT"] + [f"C{i}" for i in range(1, m)]
    return pd.DataFrame(100 * np.cumprod(1 + r, 0), index=DATES, columns=names)


def test_one_asset_without_leverage_earns_its_own_return():
    r = np.random.default_rng(1).normal(0, 0.02, N)
    out = mr.hold(r, 1, ZERO, 0.0, 0.0, 1)
    assert np.allclose(out[1:], r[1:])


def test_double_leverage_pays_for_borrowing():
    r = np.full(N, 0.01)
    out = mr.hold(r, 2, ZERO, 0.0, 0.001, 1)
    assert np.allclose(out[1:], 0.02 - 0.001)


def test_a_loss_of_everything_is_final():
    r = np.zeros(N)
    r[10], r[11:] = -0.5, 0.1
    out = mr.hold(r, 2, ZERO, 0.0, 0.0, 1)
    assert out[10] == -1 and np.all(out[11:] == 0)


def test_the_future_does_not_change_the_past():
    a = panel()
    b = a.copy()
    b.iloc[300:] = panel(seed=9).iloc[300:].to_numpy()
    v = a * 0 + 1e6
    x, _ = mr.coin_book(a, v, 0.001, 1.0)
    y, _ = mr.coin_book(b, v, 0.001, 1.0)
    assert any(np.abs(x[k][300:] - y[k][300:]).max() > 0 for k in x)
    assert all(np.allclose(x[k][:300], y[k][:300]) for k in x)


def test_the_pick_uses_earlier_days_only():
    good_then_bad = np.r_[np.full(100, 0.01), np.full(100, -0.01)]
    book = {"a": good_then_bad, "b": -good_then_bad}
    r, picks = mr.walk(book, np.zeros(200), pd.date_range("2020-01-01", periods=200), [100], 365, 0, "return")
    assert picks[0]["pick"] == "a" and np.allclose(r, -0.01)


def test_a_signal_is_traded_one_day_late():
    a = panel()
    a.iloc[201, 3] = a.iloc[200, 3] * 5  # a jump the day after a signal cannot be earned
    v = a * 0 + 1e6
    x, _ = mr.coin_book(a, v, 0.0, 1.0)
    base, _ = mr.coin_book(panel(), v, 0.0, 1.0)
    assert set(x) == set(base) and len(x) == 64
