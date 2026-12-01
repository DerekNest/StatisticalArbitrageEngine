"""
Minimal Alpaca REST client — no SDK, plain requests, works on any Python version.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

log = logging.getLogger(__name__)

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL  = "https://api.alpaca.markets"
DATA_URL  = "https://data.alpaca.markets"


class AlpacaClient:
    def __init__(self, key: str, secret: str, base_url: str, data_url: str = DATA_URL):
        self.base = base_url.rstrip("/")
        self.data = data_url.rstrip("/")
        self.h    = {
            "APCA-API-KEY-ID":     key,
            "APCA-API-SECRET-KEY": secret,
            "Content-Type":        "application/json",
        }

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        r = requests.get(f"{self.base}{path}", headers=self.h,
                         params=params, timeout=10)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        r = requests.post(f"{self.base}{path}", headers=self.h,
                          json=body, timeout=10)
        r.raise_for_status()
        return r.json()

    def _delete(self, path: str) -> None:
        requests.delete(f"{self.base}{path}", headers=self.h,
                        timeout=10).raise_for_status()

    def get_account(self) -> dict[str, Any]:
        return dict(self._get("/v2/account"))

    def get_equity(self) -> float:
        return float(self.get_account()["equity"])

    def get_clock(self) -> dict[str, Any]:
        return dict(self._get("/v2/clock"))

    def is_market_open(self) -> bool:
        return bool(self.get_clock().get("is_open", False))

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self._get("/v2/positions"))

    def close_all_positions(self) -> None:
        self._delete("/v2/positions")

    def is_shortable(self, symbol: str) -> bool:
        try:
            a = self._get(f"/v2/assets/{symbol}")
            return bool(a.get("shortable", False) and a.get("easy_to_borrow", False))
        except Exception:
            return False

    def get_latest_price(self, symbol: str) -> float | None:
        try:
            r = requests.get(
                f"{self.data}/v2/stocks/{symbol}/trades/latest",
                headers=self.h, timeout=10,
            )
            r.raise_for_status()
            return float(r.json()["trade"]["p"])
        except Exception:
            return None

    def submit_moc_order(self, symbol: str, qty: float, side: str) -> dict[str, Any]:
        """Market-on-close order — fills at official closing price."""
        body = {
            "symbol":        symbol,
            "qty":           str(int(abs(qty))),
            "side":          side,            # "buy" or "sell"
            "type":          "market",
            "time_in_force": "cls",           # cls = closing session (MOC)
        }
        log.info(f"  ORDER: {side.upper()} {int(abs(qty))} {symbol} MOC")
        return dict(self._post("/v2/orders", body))

    def cancel_all_orders(self) -> None:
        self._delete("/v2/orders")
