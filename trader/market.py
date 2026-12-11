import csv
import json
import math
import time
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import urlopen


HOUR = 3600


@dataclass(frozen=True)
class Bar:
    ts: int
    open: float
    close: float
    volume: float

    def __post_init__(self):
        if self.ts < 0 or self.ts % HOUR:
            raise ValueError("Ожидалась часовая отметка UTC")
        if not all(math.isfinite(v) for v in (self.open, self.close, self.volume)):
            raise ValueError("Некорректное число в свече")
        if min(self.open, self.close) <= 0 or self.volume < 0:
            raise ValueError("Некорректная цена или объём в свече")


def kraken(method, **params):
    with urlopen(f"https://api.kraken.com/0/public/{method}?{urlencode(params)}", timeout=12) as response:
        body = json.load(response)
    if body["error"]:
        raise RuntimeError(f"Kraken {method}: {body['error']}")
    return next(value for key, value in body["result"].items() if key != "last")


PAIRS = {"BTC": "XBTUSD", "ETH": "ETHUSD", "SOL": "SOLUSD"}


def live_market(asset="BTC"):
    rows = kraken("OHLC", pair=PAIRS[asset], interval=60)
    bid_ask = kraken("Ticker", pair=PAIRS[asset])
    now = int(time.time())
    ask, bid = float(bid_ask["a"][0]), float(bid_ask["b"][0])
    if not 0 < bid <= ask < math.inf or (ask - bid) / bid > 0.02:
        raise RuntimeError(f"Некорректный или слишком широкий спред {asset}/USD")
    bars = sorted(
        (Bar(int(r[0]), float(r[1]), float(r[4]), float(r[6])) for r in rows[:-1]),
        key=lambda bar: bar.ts,
    )
    if not bars or bars[-1].ts + 2 * HOUR <= now or bars[-1].ts + HOUR > now:
        raise RuntimeError("Kraken не вернул свежую закрытую часовую свечу")
    return bars, bid, ask, now


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file)
        return [
            Bar(int(r[0]), float(r[1]), float(r[4]), float(r[5]))
            for r in rows if r and r[0].lower() not in ("time", "timestamp")
        ]
