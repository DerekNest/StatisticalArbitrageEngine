"""Baselines so every agent can compare. Run: python -m strategies.example_baseline"""
import sys; sys.path.insert(0, ".")
import pandas as pd
from harness import evaluate, load

def buy_hold_spy(d, **p):
    w = pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)
    w["SPY"] = 1.0
    return w

def sixty_forty(d, **p):
    w = pd.DataFrame(0.0, index=d.close.index, columns=d.close.columns)
    w["SPY"], w["IEF"] = 0.6, 0.4
    return w

if __name__ == "__main__":
    evaluate(buy_hold_spy, [{}], name="spy_buy_hold", family="baseline", agent="lead",
             hypothesis="benchmark")
    evaluate(sixty_forty, [{}], name="60_40", family="baseline", agent="lead",
             hypothesis="benchmark")
