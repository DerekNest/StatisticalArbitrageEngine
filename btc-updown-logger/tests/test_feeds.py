import json

from btcud.exchanges import CoinbaseBook, binance_records, coinbase_trade, iso_to_ns, okx_records
from btcud.markets import parse_market, parse_resolution, window_start
from btcud.pmevents import flatten
from btcud.polymarket import classify, compact_price_change, envelope, slim_book


def test_iso_to_ns_keeps_microseconds() -> None:
    assert iso_to_ns("2026-11-30T23:25:13.120948Z") == 1_796_081_113_120_948_000
    assert iso_to_ns("1970-01-01T00:00:01Z") == 1_000_000_000


def test_coinbase_book_and_trade() -> None:
    book = CoinbaseBook()
    book.snapshot([["100.0", "1"], ["99.5", "2"]], [["100.5", "3"], ["101", "1"]])
    assert book.top() == (100.0, 1.0, 100.5, 3.0)
    book.update([["buy", "100.0", "0"], ["sell", "100.2", "0.5"]])
    assert book.top() == (99.5, 2.0, 100.2, 0.5)
    trade = coinbase_trade(
        {
            "product_id": "BTC-USD",
            "price": "100.2",
            "size": "0.1",
            "side": "sell",
            "trade_id": 7,
            "time": "2026-11-30T23:25:13.120948Z",
        },
        rx=1,
    )
    assert trade["sd"] == "buy"  # maker side sell means the taker bought


def test_binance_and_okx_parsers() -> None:
    q = binance_records({"data": {"s": "BTCUSDT", "b": "10", "B": "1", "a": "11", "A": "2"}}, rx=5)[
        0
    ]
    assert (q["bid"], q["ask"], q["ets"]) == (10.0, 11.0, None)
    t = binance_records(
        {"data": {"e": "trade", "s": "BTCUSDT", "p": "10", "q": "1", "m": True, "t": 3, "T": 1000}},
        rx=5,
    )[0]
    assert t["sd"] == "sell" and t["ets"] == 1_000_000_000
    okx_q = okx_records(
        {
            "arg": {"channel": "bbo-tbt", "instId": "X"},
            "data": [{"bids": [["10", "100"]], "asks": [["11", "50"]], "ts": "2"}],
        },
        rx=1,
    )[0]
    assert okx_q["bsz"] == 1.0 and okx_q["asz"] == 0.5  # contracts converted to BTC


EVENT = [
    {
        "markets": [
            {
                "clobTokenIds": json.dumps(["111", "222"]),
                "outcomes": json.dumps(["Up", "Down"]),
                "conditionId": "0xabc",
                "feeSchedule": {"rate": 0.05, "exponent": 1},
                "orderPriceMinTickSize": 0.01,
                "outcomePrices": json.dumps(["1", "0"]),
                "closed": True,
            }
        ]
    }
]


def test_market_and_resolution_parsing() -> None:
    m = parse_market("5m", 1_800_000_000, EVENT)
    assert m is not None and (m.up_token, m.down_token, m.end) == ("111", "222", 1_800_000_300)
    assert parse_market("5m", 1, []) is None
    res = parse_resolution("s", EVENT)
    assert res is not None and res.winner == "up"
    open_event = [{"markets": [{**EVENT[0]["markets"][0], "closed": False}]}]
    pending = parse_resolution("s", open_event)
    assert pending is not None and pending.winner is None
    assert window_start("15m", 1_800_000_899.9) == 1_800_000_000


def test_compact_price_change_round_trip() -> None:
    raw = json.dumps(
        {
            "market": "0xm",
            "event_type": "price_change",
            "timestamp": "1796081493971",
            "price_changes": [
                {
                    "asset_id": "9" * 70 + "1234567890",
                    "price": "0.68",
                    "size": "684.21",
                    "side": "BUY",
                    "hash": "ab",
                    "best_bid": "0.78",
                    "best_ask": "0.79",
                }
            ],
        }
    )
    assert classify(raw) == "price_change"
    line = compact_price_change(raw, 42)
    assert line is not None
    events = list(flatten(json.loads(line)))
    assert events == [
        {
            "t": "pc",
            "rx": 42,
            "src": "ws",
            "ets": 1796081493971,
            "asset": "1234567890",
            "price": 0.68,
            "size": 684.21,
            "side": "BUY",
            "best_bid": 0.78,
            "best_ask": 0.79,
        }
    ]


def test_slim_book_keeps_touch_and_envelope_is_valid_json() -> None:
    book = {
        "asset_id": "1",
        "bids": [{"price": str(p / 100), "size": "1"} for p in range(1, 50)],
        "asks": [{"price": str(p / 100), "size": "1"} for p in range(51, 100)],
        "hash": "x",
    }
    slim = slim_book(book, 3)
    assert [b["price"] for b in slim["bids"]] == ["0.49", "0.48", "0.47"]
    assert [a["price"] for a in slim["asks"]] == ["0.51", "0.52", "0.53"]
    rec = json.loads(envelope(7, "ws", json.dumps(slim)))
    ev = next(flatten(rec))
    assert ev["t"] == "book" and ev["bids"][0] == (0.49, 1.0) and ev["trunc"] == 3
    assert json.loads(envelope(1, "ws", "INVALID OPERATION"))["txt"] == "INVALID OPERATION"
