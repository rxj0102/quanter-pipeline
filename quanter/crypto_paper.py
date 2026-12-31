"""Paper trading of the highest return pick from studies/max_return, with nothing left to choose.

The rule is the version that study had selected at its last choice date (October 2026):
  * every 7 days, rank the 50 coins with the highest median dollar volume over the last 30 days
    by their return over the last 14 days and buy the top 5 in equal amounts
  * hold cash instead when Bitcoin is below its 100 day average
  * no borrowing, 10 basis points per unit traded, signal at one close and trade at the next

Coins are the ones still trading at the end of the study data, so nothing listed later is used.
A day is a UTC day. The log only gains rows: each run adds the days that have closed since the
last row and never edits an earlier one. The first signal is the close of 2026-12-31.

    python -m quanter.crypto_paper
"""
import concurrent.futures as cf
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

API = "https://data-api.binance.vision/api/v3/klines"
COINS = pathlib.Path(__file__).with_name("crypto_coins.json")
LOG = "site_data/crypto_log.csv"
OUT = "site_data/crypto_paper.json"
FIRST_TRADE = pd.Timestamp("2027-01-01")
TOP, LOOKBACK, UNIVERSE, EVERY, COST, TREND = 5, 14, 50, 7, 0.001, 100
COLS = ["date", "net_return", "btc_return", "traded", "weights"]


def fetch(symbol, limit=140):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{API}?symbol={symbol}&interval=1d&limit={limit}", timeout=30) as r:
                rows = json.load(r)
            return symbol, [(pd.Timestamp(k[0], unit="ms"), float(k[4]), float(k[7])) for k in rows]
        except urllib.error.HTTPError as e:
            if e.code == 400:  # no longer listed
                return symbol, []
            time.sleep(2 ** attempt * (10 if e.code in (418, 429) else 1))
        except OSError:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"no data for {symbol}")


def panel(symbols, last_day):
    with cf.ThreadPoolExecutor(8) as pool:
        got = list(pool.map(fetch, symbols))
    close = pd.DataFrame({s: {d: c for d, c, v in rows if v > 0} for s, rows in got if rows}).sort_index()
    vol = pd.DataFrame({s: {d: v for d, c, v in rows if v > 0} for s, rows in got if rows}).sort_index()
    return close.loc[:last_day], vol.loc[:last_day]


def pick(close, vol, day):
    """Target weights from data up to the close of day."""
    c, v = close.loc[:day], vol.loc[:day]
    if c.empty or c.index[-1] != day:
        raise RuntimeError(f"no prices for {day.date()}")
    b = c["BTCUSDT"].iloc[-TREND:]
    if len(b) < TREND or not b.iloc[-1] > b.mean():
        return {}
    past = c.shift(LOOKBACK).iloc[-1]
    ok = c.iloc[-1].notna() & (c.notna().sum() >= 30)
    liquid = v.iloc[-30:].median()[ok].sort_values(ascending=False, kind="stable").index[:UNIVERSE]
    move = (c.iloc[-1] / past - 1)[liquid].dropna().sort_values(ascending=False, kind="stable")
    return {s: 1 / TOP for s in move.index[:TOP]}


def advance(log, close, vol, last_day):
    """Rows for every closed day after the last one in the log."""
    px = close.ffill()
    rows = []
    if len(log):
        day = pd.Timestamp(log["date"].iloc[-1]) + timedelta(days=1)
        w = json.loads(log["weights"].iloc[-1])
    else:
        day, w = FIRST_TRADE, {}
    while day <= last_day:
        if day not in px.index:
            raise RuntimeError(f"no prices for {day.date()}")
        prev = px.loc[day - timedelta(days=1)]
        r = {s: (px.at[day, s] / prev[s] - 1 if s in px and prev.get(s, np.nan) > 0 else 0.0) for s in w}
        r = {s: 0.0 if np.isnan(x) else x for s, x in r.items()}
        gross = sum(w[s] * r[s] for s in w)
        w = {s: w[s] * (1 + r[s]) / (1 + gross) for s in w}
        traded = 0.0
        if (day - FIRST_TRADE).days % EVERY == 0:
            new = pick(close, vol, day - timedelta(days=1))
            new = {s: x for s, x in new.items() if not np.isnan(close.at[day, s])}
            traded = sum(abs(new.get(s, 0) - w.get(s, 0)) for s in set(w) | set(new))
            w = new
        btc = px.at[day, "BTCUSDT"] / prev["BTCUSDT"] - 1
        first = day == FIRST_TRADE  # bought at this close, so only the cost counts today
        rows.append(dict(zip(COLS, [str(day.date()), round((1 + gross) * (1 - COST * traded) - 1, 8), round(0.0 if first else btc, 8),
                                    round(traded, 6), json.dumps({s: round(x, 6) for s, x in w.items()}, sort_keys=True)])))
        day += timedelta(days=1)
    return pd.concat([log, pd.DataFrame(rows, columns=COLS)], ignore_index=True) if rows else log


def summary(log, last_day):
    out = {"first_trade": str(FIRST_TRADE.date()), "last_day": str(last_day.date()), "days": len(log), "dates": [], "growth": [], "btc": [], "holdings": {}, "next_trade": None}
    nxt = FIRST_TRADE
    while nxt <= last_day:
        nxt += timedelta(days=EVERY)
    out["next_trade"] = str(nxt.date())
    if len(log):
        g, b = (1 + log["net_return"]).cumprod(), (1 + log["btc_return"]).cumprod()
        peak = np.maximum.accumulate(np.r_[1.0, g])[1:]
        out.update(dates=log["date"].tolist(), growth=[round(x, 6) for x in g], btc=[round(x, 6) for x in b],
                   holdings=json.loads(log["weights"].iloc[-1]), worst_fall=round(float((g / peak - 1).min()), 6))
    return out


def main():
    now = datetime.now(timezone.utc)
    last_day = pd.Timestamp(now.date()) - timedelta(days=1)  # last UTC day that has closed
    log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)
    if last_day >= FIRST_TRADE:
        held = {s for w in log["weights"] for s in json.loads(w)}
        close, vol = panel(sorted(set(json.loads(COINS.read_text())) | held | {"BTCUSDT"}), last_day)
        log = advance(log, close, vol, last_day)
        log.to_csv(LOG, index=False)
    with open(OUT, "w") as f:
        json.dump(summary(log, last_day), f, separators=(",", ":"))
    print(f"{len(log)} days logged, last closed day {last_day.date()}")


if __name__ == "__main__":
    main()
