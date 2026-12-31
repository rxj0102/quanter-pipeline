# What happens if you only chase the highest return?

The rules were written and committed before the first run: [RULES.md](RULES.md). Every number below comes from `results.json`, which `study.py` writes.

**Answer: you get a few spectacular stretches and give most of the advantage back.** In crypto the return chaser turned 1 into 30 by September 2021 and then lost 81% of that. It ended October 2026 at 5.59, against 2.68 for Bitcoin. From January 2022 on it turned 1 into 0.30, while Bitcoin turned 1 into 1.68. In funds it turned 1 into 26.3 over 30 years, more than the S&P 500 stand-in (18.3) and less than simply holding the NASDAQ 100 stand-in (37.0). Neither gap to the benchmark is statistically clear.

| Unseen data | Growth a year | 1 becomes | Deepest fall | Three month windows above +25% | Below -25% |
|---|---|---|---|---|---|
| Funds, highest return pick | 11.6% | 26.3 | -86% | 20% | 9% |
| S&P 500 stand-in | 10.3% | 18.3 | -55% | 0% | 1% |
| NASDAQ 100 stand-in | 12.9% | 37.0 | -83% | 4% | 3% |
| NASDAQ 100 stand-in, 3x | 4.8% | 4.1 | -100% | 28% | 16% |
| Crypto, highest return pick | 34.3% | 5.6 | -85% | 25% | 19% |
| Bitcoin | 18.4% | 2.7 | -77% | 27% | 13% |

- **Interval for the gap in log return a year:** funds +0.012 (-0.155 to +0.193) against the S&P 500 stand-in, crypto +0.126 (-0.474 to +0.838) against Bitcoin.
- **Most versions failed.** 11 of 72 fund versions beat the S&P 500 stand-in and 2 of 64 crypto versions beat Bitcoin. 30 of the 64 crypto versions lost more than 90%.
- **Added after seeing the results:** the peak of the crypto pick, and its return since April 2021 (1 became 0.82) and January 2022.

Run it: `pip install numpy pandas && python studies/max_return/study.py` (about 40 seconds, downloads its data from two pinned commits).

Limits: the fund series are stand-ins for the years before the ETFs existed, trades fill at the close, coins are assumed tradable at 10 basis points, and one crypto boom decides the crypto result. Not investment advice.
