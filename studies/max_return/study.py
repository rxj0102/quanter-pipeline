"""What happens if you chase the highest return and ignore risk? See RULES.md.

    python studies/max_return/study.py        # writes results.json
"""
import io
import itertools
import json
import pathlib
import urllib.request

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/rxj0102"
FUNDS = f"{RAW}/Alpha-Engine/bd60eb364bf04b36064bc5554a7e620cc1862c25/data/snapshot"
COINS = f"{RAW}/crypto-stat-arb/b07b511333395e646b26e547a49de6c4d5eb7160/data/snapshot"


def read(url):
    with urllib.request.urlopen(url) as r:
        raw = r.read()
    return pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True, compression="gzip" if url.endswith(".gz") else None)


def cagr(r, year):
    g = np.prod(1 + r)
    return float(g ** (year / len(r)) - 1)


def sharpe(r, rf, year):
    e = r - rf
    return float(e.mean() / e.std(ddof=1) * year**0.5) if e.std() > 0 else float("nan")


def drawdown(r):
    g = np.concatenate([[1.0], np.cumprod(1 + r)])
    return float((g / np.maximum.accumulate(g) - 1).min())


def describe(r, rf, year, window):
    g = pd.Series(np.concatenate([[1.0], np.cumprod(1 + r)]))
    w = (g / g.shift(window) - 1).dropna()
    return dict(cagr=cagr(r, year), multiple=float(np.prod(1 + r)), vol=float(r.std(ddof=1) * year**0.5), sharpe=sharpe(r, rf, year),
                max_drawdown=drawdown(r), up25=float((w > 0.25).mean()), down25=float((w < -0.25).mean()),
                window_median=float(w.median()), window_best=float(w.max()), window_worst=float(w.min()))


def bootstrap(a, b, year, block=21, draws=2000):
    """95% interval for the yearly gap in mean log return, resampling whole blocks of days."""
    d = np.log(np.maximum(1 + a, 1e-9)) - np.log(np.maximum(1 + b, 1e-9))
    rng = np.random.default_rng(0)
    k = int(np.ceil(len(d) / block))
    starts = rng.integers(0, len(d) - block + 1, (draws, k))
    m = np.array([d[(s[:, None] + np.arange(block)).ravel()[: len(d)]].mean() for s in starts]) * year
    return dict(gap=float(d.mean() * year), lo=float(np.quantile(m, 0.025)), hi=float(np.quantile(m, 0.975)))


def walk(book, rf, dates, choice, year, start, score):
    """At each choice date use the version that scored best on all earlier days."""
    names = list(book)
    M = np.column_stack([book[n] for n in names])
    out, picks = np.zeros(len(M)), []
    for i, a in enumerate(choice):
        b = choice[i + 1] if i + 1 < len(choice) else len(M)
        past = M[start:a]
        if score == "return":
            s = np.log(np.maximum(1 + past, 1e-12)).sum(0)
        else:
            e = past - rf[start:a, None]
            s = e.mean(0) / np.where(e.std(0) > 0, e.std(0), np.inf)
        k = int(np.argmax(s))
        out[a:b] = M[a:b, k]
        picks.append(dict(date=str(dates[a].date()), pick=names[k], before=cagr(past[:, k], year), after=cagr(M[a:b, k], year)))
    return out[choice[0]:], picks


def fund_book(px, rf, cost):
    rets = px.pct_change(fill_method=None)
    P = px.to_numpy()
    sma = px.rolling(200).mean().to_numpy()
    n, m = P.shape
    first = 252
    trades = list(range(first, n - 1, 21))
    book = {}
    for k, look, lev, trend in itertools.product((1, 2, 3), (21, 63, 126, 252), (1, 2, 3), (False, True)):
        tg = {}
        for t in trades:
            mom = P[t] / P[t - look] - 1
            w = np.zeros(m)
            for j in np.argsort(-np.where(np.isnan(mom), -np.inf, mom), kind="stable")[:k]:
                if not np.isnan(mom[j]) and (not trend or P[t, j] > sma[t, j]):
                    w[j] = 1 / k
            tg[t + 1] = w
        # A partly invested book keeps the empty share in cash, so leverage scales with what is held.
        book[f"top {k}, {look} days, {lev}x{', trend' if trend else ''}"] = run(rets, tg, lev, rf + 0.01 / 252, rf, cost)
    return book, first + 1


def run(rets, tg, lev, borrow, idle, cost):
    """Daily net returns. tg maps the row where a trade happens, at the close, to weights that sum to
    at most 1. The invested share is held at lev times its size every day, and the cost of doing so
    is charged. Whatever is not invested stays in cash."""
    R = np.nan_to_num(rets.to_numpy())
    n = len(R)
    out, w, target, dead = np.zeros(n), np.zeros(R.shape[1]), 0.0, False
    for t in range(n):
        if dead:
            continue
        gross = w.sum()
        cash = 1 - gross
        r = float(w @ R[t]) + cash * (idle[t] if cash >= 0 else borrow[t])
        if r <= -1:
            out[t], dead = -1.0, True
            continue
        w = w * (1 + R[t]) / (1 + r)
        if t in tg:
            new = tg[t] * lev
            target = new.sum()
        else:
            new = w * (target / w.sum()) if w.sum() > 0 else w
        fee = cost * np.abs(new - w).sum()
        out[t] = (1 + r) * (1 - fee) - 1
        w = new
    return out


def coin_book(close, vol, cost, dead_price):
    px = close.ffill()
    last = close.apply(lambda s: s.last_valid_index())
    rets = px.pct_change(fill_method=None)
    if dead_price < 1:  # a coin that stops trading takes one more loss the day after its last price
        for c, d in last.items():
            i = close.index.get_loc(d)
            if i + 1 < len(close):
                rets.iloc[i + 1, rets.columns.get_loc(c)] = dead_price - 1
    P, alive = close.to_numpy(), close.notna()
    hist = alive.cumsum().to_numpy()
    liq = vol.rolling(30, min_periods=1).median().to_numpy()
    b = close["BTCUSDT"]
    risk_on = (b > b.rolling(100).mean()).to_numpy()
    n, m = P.shape
    first = next(t for t in range(100, n) if ((hist[t] >= 85) & ~np.isnan(P[t])).sum() >= 20)
    trades = list(range(first, n - 1, 7))
    zero = np.zeros(n)
    book = {}
    for k, look, lev, trend in itertools.product((1, 3, 5, 10), (7, 14, 28, 84), (1, 2), (False, True)):
        tg = {}
        for t in trades:
            w = np.zeros(m)
            if not trend or risk_on[t]:
                ok = ~np.isnan(P[t]) & ~np.isnan(P[t + 1]) & (hist[t] >= 30) & ~np.isnan(liq[t])
                uni = np.argsort(-np.where(ok, liq[t], -np.inf), kind="stable")[: min(50, ok.sum())]
                mom = P[t, uni] / P[t - look, uni] - 1
                good = uni[~np.isnan(mom)]
                top = good[np.argsort(-mom[~np.isnan(mom)], kind="stable")[:k]]
                w[top] = 1 / k
            tg[t + 1] = w
        book[f"top {k}, {look} days, {lev}x{', trend' if trend else ''}"] = run(rets, tg, lev, zero + 0.10 / 365, zero, cost)
    return book, first + 1


def hold(ret, lev, rf, cost, spread, start):
    """One asset at constant leverage from row start."""
    r = pd.DataFrame({"a": ret})
    return run(r, {start - 1: np.array([1.0])}, lev, rf + spread, rf, cost)


def section(book, start, rf, dates, choice, year, window, bench):
    a = choice[0]
    out = {}
    for score in ("return", "sharpe"):
        r, picks = walk(book, rf, dates, choice, year, start, score)
        out[score] = dict(describe(r, rf[a:], year, window), picks=picks, series=r)
    for name, r in bench.items():
        out[name] = dict(describe(r[a:], rf[a:], year, window), series=r[a:])
    grow = {k: cagr(v[a:], year) for k, v in book.items()}
    top = max(grow, key=grow.get)
    out["hindsight"] = dict(describe(book[top][a:], rf[a:], year, window), version=top)
    out["versions"] = dict(n=len(grow), beat_benchmark=int(sum(v > cagr(next(iter(bench.values()))[a:], year) for v in grow.values())), median=float(np.median(list(grow.values()))),
                           lost_most=int(sum(np.prod(1 + v[a:]) < 0.1 for v in book.values())))
    out["dates"] = [str(d.date()) for d in dates[a:]]
    out["gap"] = bootstrap(out["return"]["series"], next(iter(bench.values()))[a:], year)
    return out


def firsts(dates, months, since):
    """Row of the first day on or after each choice date."""
    s = pd.Series(range(len(dates)), index=dates)
    s = s[s.index >= since]
    s = s[s.index.month.isin(months)]
    return [int(g.iloc[0]) for _, g in s.groupby([s.index.year, s.index.month])]


def main():
    px = read(f"{FUNDS}/prices.csv")
    rf = read(f"{FUNDS}/rf.csv")["RF"].reindex(px.index).fillna(0).to_numpy()
    close, vol = read(f"{COINS}/close.csv.gz"), read(f"{COINS}/dollar_volume.csv.gz")
    ret = px.pct_change(fill_method=None).fillna(0)
    res = {}
    fc = firsts(px.index, [1], "1997-01-01")
    cc = firsts(close.index, [1, 4, 7, 10], "2021-01-01")
    zero = np.zeros(len(close))
    btc = close["BTCUSDT"].pct_change(fill_method=None).fillna(0)
    for tag, cost, dead in (("main", 0.001, 1.0), ("cost30", 0.003, 1.0), ("dead50", 0.001, 0.5)):
        if tag != "dead50":
            book, st = fund_book(px, rf, cost)
            bench = {"S&P 500": hold(ret["SPY"], 1, rf, 0, 0.01 / 252, st), "NASDAQ 100": hold(ret["QQQ"], 1, rf, 0, 0.01 / 252, st),
                     "NASDAQ 100, 3x": hold(ret["QQQ"], 3, rf, cost, 0.01 / 252, st)}
            res[f"funds_{tag}"] = section(book, st, rf, px.index, fc, 252, 63, bench)
        book, st = coin_book(close, vol, cost, dead)
        bench = {"Bitcoin": hold(btc, 1, zero, 0, 0.10 / 365, st), "Bitcoin, 2x": hold(btc, 2, zero, cost, 0.10 / 365, st)}
        res[f"crypto_{tag}"] = section(book, st, zero, close.index, cc, 365, 91, bench)
    # Added after seeing the results: how much of the crypto gain came from the first quarter and year.
    c = res["crypto_main"]
    d = pd.to_datetime(c["dates"])
    later = {}
    for name in ("return", "Bitcoin"):
        r = c[name]["series"]
        later[name] = {k: float(np.prod(1 + r[d >= k])) for k in ("2021-04-01", "2022-01-01")}
    c["added_later_multiple_since"] = later
    g = np.cumprod(1 + c["return"]["series"])
    k = int(np.argmax(g))
    c["added_later_peak"] = dict(date=str(d[k].date()), multiple=float(g[k]), since=float(g[-1] / g[k] - 1), end_2021=float(g[d < "2022-01-01"][-1]))
    mid = len(px) // 2
    curve = {}
    for name, c in (("S&P 500", "SPY"), ("NASDAQ 100", "QQQ")):
        levs = np.arange(0, 5.01, 0.25)
        rows = [hold(ret[c], L, rf, 0.001, 0.01 / 252, 2) for L in levs]
        curve[name] = dict(leverage=levs.tolist(), first=[cagr(r[2:mid], 252) for r in rows], second=[cagr(r[mid:], 252) for r in rows],
                           second_drawdown=[drawdown(r[mid:]) for r in rows])
    curve["split"] = str(px.index[mid].date())
    res["leverage"] = curve
    for s in res.values():  # weekly growth paths for the charts
        if "dates" not in s:
            continue
        step = 5 if len(s["dates"]) > 4000 else 7
        for v in s.values():
            if isinstance(v, dict) and "series" in v:
                v["growth"] = [float(f"{x:.4g}") for x in np.cumprod(1 + v.pop("series"))[::step]]
        s["dates"] = s["dates"][::step]
    (HERE / "results.json").write_text(json.dumps(res, indent=0) + "\n")
    for k, s in res.items():
        if k == "leverage":
            for n in ("S&P 500", "NASDAQ 100"):
                c = s[n]; i, j = int(np.argmax(c["first"])), int(np.argmax(c["second"]))
                print(n, "best lev first", c["leverage"][i], round(c["first"][i], 3), "-> second", round(c["second"][i], 3), "| best second", c["leverage"][j], round(c["second"][j], 3), [round(x, 3) for x in c["second"][::2]])
            continue
        print("\n", k, s.get("added_later_multiple_since", ""), s["versions"], s["gap"])
        for n, v in s.items():
            if isinstance(v, dict) and "cagr" in v:
                print(f"  {n:16s} cagr {v['cagr']:.3f} x{v['multiple']:.2f} vol {v['vol']:.2f} sh {v['sharpe']:.2f} dd {v['max_drawdown']:.3f} up25 {v['up25']:.2f} dn25 {v['down25']:.2f} best {v['window_best']:.2f} worst {v['window_worst']:.2f}", v.get("version", ""))


if __name__ == "__main__":
    main()
