"""Fetch DOW (missed by batch) and the pre-registered share-class names."""

import pandas as pd
from fetch_alpaca_daily import DATA, get

SPEC = {
    None: [
        "DOW",
        "GOOG",
        "GOOGL",
        "FOX",
        "FOXA",
        "NWS",
        "NWSA",
        "UA",
        "UAA",
        "LEN",
        "LEN.B",
        "BF.A",
        "BF.B",
        "HEI",
        "HEI.A",
        "Z",
        "ZG",
        "LBTYA",
        "LBTYK",
        "CWEN",
        "CWEN.A",
        "BRK.A",
        "BRK.B",
        "LBRDA",
        "LBRDK",
        "FWONA",
        "FWONK",
    ],
    "2022-04-01": ["DISCA", "DISCK"],
    "2024-09-01": ["LSXMA", "LSXMK"],
}
rows = []
for asof, syms in SPEC.items():
    for s in syms:
        rows += get([s], asof)
df = pd.DataFrame(rows)
df["t"] = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
df.to_parquet(DATA / "alpaca_extra.parquet")
print(df.groupby("sym").t.agg(["min", "max", "count"]))
