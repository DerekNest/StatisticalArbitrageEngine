"""Research universe. NOTE: survivorship bias — single stocks are today's
large caps (chosen in 2026), so stock-level backtests overstate returns.
ETF results are much less affected (ETFs listed here existed throughout)."""
SECTOR_ETFS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
BROAD = ["SPY", "QQQ", "IWM", "DIA", "MDY", "EFA", "EEM", "VGK", "EWJ"]
COUNTRY = ["EWA", "EWC", "EWG", "EWH", "EWU", "EWZ", "EWW", "EWY", "EWT", "EWS", "EWL", "EWQ", "EWP", "EWI", "EWN", "EWD"]
BONDS = ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "AGG", "EMB", "MBB"]
COMMOD = ["GLD", "SLV", "USO", "DBC", "DBA", "UNG"]
REIT = ["IYR", "VNQ"]
VOL_ETP = ["SVXY", "VIXY"]  # short/long VIX futures ETPs (SVXY from 2011, changed to -0.5x in 2018)
STOCKS = [
    "AAPL","MSFT","AMZN","GOOGL","META","NVDA","JPM","BAC","WFC","GS","MS","C","BLK","SCHW","USB","PNC","AXP",
    "XOM","CVX","COP","SLB","EOG","PSX","VLO","OXY","HAL","DVN","JNJ","UNH","PFE","ABBV","MRK","TMO","ABT",
    "DHR","BMY","AMGN","GILD","NEE","DUK","SO","D","AEP","EXC","SRE","PEG","XEL","WEC","ES","ETR","TRV","CB",
    "ALL","PGR","MET","PRU","AFL","AIG","HON","MMM","GE","EMR","ETN","PH","ITW","DOV","GWW","CAT","DE","UNP",
    "UPS","LMT","RTX","BA","PLD","AMT","EQIX","PSA","SPG","O","EQR","AVB","KO","PEP","PG","WMT","COST","MCD",
    "HD","LOW","NKE","SBUX","TGT","CL","KMB","MO","PM","INTC","CSCO","ORCL","IBM","TXN","QCOM","ADBE","CRM",
    "T","VZ","CMCSA","DIS","NFLX","LIN","APD","SHW","ECL","NEM","FCX","DOW","NUE","F","GM"]
ETFS = SECTOR_ETFS + BROAD + COUNTRY + BONDS + COMMOD + REIT + VOL_ETP
ALL = ETFS + STOCKS
INDICES = ["^VIX", "^VIX3M", "^IRX"]  # signal-only, not tradable
