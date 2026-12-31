# Rules, written before any result was computed

**Question.** If the only thing that counts is the highest return, what do you end up picking, and how much of it survives on data the pick has not seen? Sharpe ratio plays no part in the choice.

## Data
- **Funds:** daily total returns of 13 open data stand-ins for US listed ETFs, July 1990 to September 2026, from Alpha-Engine.
- **Crypto:** daily prices of 589 Binance coins, including the ones that stopped trading, August 2017 to October 2026, from crypto-stat-arb.

## Strategies tried
Buy the few assets that rose the most, in equal amounts, and use borrowed money.

| Choice | Funds (72 versions) | Crypto (64 versions) |
|---|---|---|
| Assets held | 1, 2, 3 | 1, 3, 5, 10 |
| Lookback, days | 21, 63, 126, 252 | 7, 14, 28, 84 |
| Leverage | 1, 2, 3 | 1, 2 |
| Go to cash when | never, or the fund is below its 200 day average | never, or Bitcoin is below its 100 day average |
| Trade every | 21 trading days | 7 days |

Crypto picks come from the 50 coins with the highest median dollar volume over the last 30 days.

## Execution
- Signal at one close, trade at the next close.
- Cost per unit traded: 10 basis points, including the daily trades that hold leverage constant.
- Borrowing costs the 3-month Treasury bill plus 1% a year for funds, and 10% a year for crypto. Idle money earns bills for funds and nothing for crypto.
- Losing 100% in a day ends the strategy at zero.
- A coin that stops trading is sold at its last price. Sensitivity: at half its last price.

## Choosing
- **Highest return:** at each choice date, take the version with the highest compound growth on all earlier data.
- **Highest Sharpe:** the same, by Sharpe ratio, for comparison only.
- Funds: choose each January from 1997. Crypto: choose each quarter from January 2021.

## What is reported
1. Main result: compound growth per year of the highest return pick on unseen data, against holding the S&P 500 stand-in (funds) and Bitcoin (crypto). The gap in mean daily log return gets a 95% interval from a block bootstrap (21 day blocks, 2,000 draws, seed 0).
2. What the pick had earned before it was chosen, against what it earned after.
3. The deepest fall, and the share of three month windows that gain more than 25% or lose more than 25%, since a contest is one short window.
4. Growth against leverage from 0 to 5 for the S&P 500 and NASDAQ stand-ins, in the first and second half of the sample.
5. The best version with hindsight, labelled as such.
6. Sensitivity: costs of 30 basis points, and the delisting rule above.

Anything added after seeing results is labelled as added later.
