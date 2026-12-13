# Market regime definitions

Thresholds for high volatility and high market correlation were estimated from training dates only. Regime values at each signal date use data available no later than that date.

- Training period: 2010-01-01 to 2018-12-31
- High-volatility threshold (annualized 20-session market volatility): 0.120783
- High-correlation threshold: 0.573869
- Correlation proxy: mean 60-session correlation of each member with the equal-weight market return
- Bull/bear: equal-weight market index above/below its 200-session moving average
- Rates rising/falling: prior published 10-year Treasury yield change over 20 market sessions
- Source: FRED series DGS10; downloaded CSV preserved at `data\raw\fred_dgs10.csv`
