import contextlib
import io
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from trader.__main__ import ROOT, connect, notify, run_tick
from trader.engine import Quote, Rules, account, decide, equity, trial_choice
from trader.experiments import experiment_tick, select_strategy
from trader.market import HOUR, Bar
from trader.model import fit


RULES = Rules(**json.loads((ROOT / "config.json").read_text(encoding="utf-8")))


def bars(count):
    return [Bar(i * HOUR, 100 + i / 10, 100 + i / 10 + math.sin(i), 50)
            for i in range(count)]


class TraderTest(unittest.TestCase):
    def test_lab_learns_from_closed_trades(self):
        state = {}
        for i in range(15):
            rows = [Bar(j*HOUR, 100+j, 100+j, 50) for j in range(i, i+5)]
            results, _ = experiment_tick(state, rows, Quote(100, 100, rows[-1].ts+HOUR), RULES)
            if i == 0:
                self.assertEqual(results["trend"]["action"], "buy")
                self.assertEqual(results["reverse"]["action"], "sell")
                self.assertEqual(state["lab"]["scores"]["trend"], [])
        scores = state["lab"]["scores"]
        self.assertTrue(all(len(v)==3 and max(v)<0 for v in scores.values()))
        self.assertEqual(select_strategy(scores), "wait")
        self.assertEqual(select_strategy({**scores, "reverse": [0.02]*3}), "reverse")

    def test_missed_exit_keeps_the_opening_strategy(self):
        state = {}
        experiment_tick(state, bars(5), Quote(100, 100, 5*HOUR), RULES)
        lab = state["lab"]
        lab["scores"] = {"trend": [-0.01]*3, "reverse": [0.02]*3}
        closed, _ = experiment_tick(state, bars(11), Quote(100, 100, 11*HOUR), RULES)
        self.assertIn("pnl", closed["learn"]["trade"])
        self.assertEqual(closed["learn"]["strategy"], "trend")
        opened, _ = experiment_tick(state, bars(12), Quote(100, 100, 12*HOUR), RULES)
        self.assertEqual(opened["learn"]["strategy"], "reverse")
        self.assertIsNotNone(opened["learn"]["trade"])

    def test_halted_rule_cannot_win_with_stale_profits(self):
        state = {}
        experiment_tick(state, bars(4), Quote(100, 100, 4*HOUR), RULES)
        lab = state["lab"]
        lab["scores"] = {"trend": [-0.01]*3, "reverse": [0.02]*3}
        lab["wallets"]["reverse"]["halted"] = True
        decisions, _ = experiment_tick(state, bars(5), Quote(100, 100, 5*HOUR), RULES)
        self.assertEqual(decisions["learn"]["strategy"], "wait")
        self.assertIsNone(decisions["learn"]["trade"])

    def test_minimum_training_interval_has_enough_labels(self):
        with self.assertRaises(ValueError):
            replace(RULES, train_hours=300)
        self.assertEqual(fit(bars(400), 304)["examples"], 300)

    def test_eth_separate_journal(self):
        db = connect(Path(":memory:"))
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                run_tick(db, RULES, bars(600), Quote(150, 151, 600*HOUR), "ETH")
        self.assertEqual(db.execute("SELECT count(*) FROM decisions").fetchone()[0], 4)
        self.assertIn("ETH/USD", db.execute("SELECT * FROM outbox").fetchone()[1])
        with self.assertRaises(ValueError):
            run_tick(db, RULES, bars(600), Quote(150, 151, 600*HOUR), "BTC")
        db.close()

    def test_virtual_fill_and_halt_after_gap(self):
        wallet = account(1000)
        buy = decide(wallet, 0.02, Quote(99.9, 100, HOUR), RULES, 0)
        self.assertEqual(buy["action"], "buy")
        self.assertAlmostEqual(wallet["cash"], 750)
        self.assertLess(buy["equity"], 1000)
        sell = decide(wallet, 0.02, Quote(48, 49, 5 * HOUR), RULES, 4 * HOUR)
        self.assertEqual(sell["action"], "sell")
        self.assertAlmostEqual(sell["trade"]["pnl"], sell["equity"] - 1000)
        self.assertTrue(sell["new_halt"])
        self.assertEqual(decide(wallet, 0.1, Quote(50, 51, 6 * HOUR), RULES, 5 * HOUR)["action"], "skip")

    def test_short_pays_both_fees_and_makes_money_when_btc_falls(self):
        wallet = account(1000)
        quotes = Quote(99, 100, HOUR)
        opened = decide(wallet, -0.02, quotes, RULES, 0)
        self.assertEqual(opened["trade"]["side"], "short")
        self.assertEqual(opened["action"], "sell")
        self.assertAlmostEqual(wallet["cash"], 750)
        self.assertLess(wallet["qty"], 0)
        self.assertLess(equity(wallet, quotes, RULES), 1000)
        closed = decide(wallet, 0.02, Quote(89, 90, 2 * HOUR), RULES, HOUR)
        self.assertEqual(closed["action"], "buy")
        self.assertEqual(closed["trade"]["side"], "short")
        entry = opened["trade"]
        exit_trade = closed["trade"]
        expected = entry["qty"] * (entry["fill"] - exit_trade["fill"]) - entry["fee"] - exit_trade["fee"]
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(exit_trade["pnl"], expected)
        self.assertAlmostEqual(wallet["cash"], 1000 + expected)
        self.assertEqual(wallet["qty"], 0)

    def test_small_negative_signal_waits_and_rising_price_hits_short_risk_limit(self):
        wallet = account(1000)
        quote = Quote(99.9, 100, HOUR)
        self.assertEqual(decide(wallet, -0.002, quote, RULES, 0)["action"], "skip")
        self.assertEqual(decide(wallet, -0.03, quote, replace(RULES, allow_short=False), 0)["action"], "skip")
        self.assertEqual(decide(wallet, -0.03, quote, RULES, 0)["action"], "sell")
        stop = decide(wallet, -0.03, Quote(160, 161, 2 * HOUR), RULES, HOUR)
        self.assertTrue(stop["new_halt"])
        self.assertEqual(stop["trade"]["side"], "short")
        self.assertLess(stop["trade"]["pnl"], 0)
        self.assertEqual(wallet["qty"], 0)

    def test_existing_long_survives_upgrade_and_closes_without_short_metadata(self):
        wallet = {**account(1000), "cash": 750, "qty": 2.5, "entry": {"ts": 0, "cost": 250}}
        closed = decide(wallet, -0.03, Quote(99.9, 100, 2 * HOUR), RULES, HOUR)
        self.assertEqual(closed["trade"]["side"], "long")
        self.assertEqual(closed["action"], "sell")
        self.assertIsNone(wallet["entry"])
        self.assertEqual(wallet["qty"], 0)

    def test_history_weight_uses_only_available_labels(self):
        history = bars(400)
        ordinary = fit(history, RULES.train_hours)
        model = fit(history, RULES.train_hours, [history[40].ts, history[-1].ts])
        self.assertEqual(model["loss_examples"], 1)
        self.assertNotEqual(model["coef"], ordinary["coef"])

    def test_candidate_requires_coverage_profit_and_risk(self):
        rules = replace(RULES, trial_hours=10, trial_min_closes=2)
        trial = {"start": 0, "observed": 10, "last": {"control": 1001, "market": 1008},
                 "accounts": {"market": {**account(1000), "closes": 2}}}
        self.assertIsNone(trial_choice(trial, 8 * HOUR, rules)[0])
        self.assertEqual(trial_choice(trial, 9 * HOUR, rules)[0], "market")
        for observed, value, halted in ((5, 1008, False), (10, 1002, False), (10, 1008, True)):
            trial["observed"] = observed
            trial["last"]["market"] = value
            trial["accounts"]["market"]["halted"] = halted
            self.assertIsNone(trial_choice(trial, 9 * HOUR, rules)[0])

    def test_restart_skips_duplicates_and_never_backfills_orders(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            path = Path(work) / "state.sqlite3"
            db = connect(path)
            run_tick(db, RULES, bars(400), Quote(139, 140, 400 * HOUR))
            db.close()
            db = connect(path)
            try:
                run_tick(db, RULES, bars(400), Quote(140, 141, 400 * HOUR))
                run_tick(db, RULES, bars(403), Quote(140, 141, 403 * HOUR))
                stamps = db.execute("SELECT ts FROM decisions WHERE arm='active' ORDER BY ts").fetchall()
                self.assertEqual([row[0] for row in stamps], [399 * HOUR, 402 * HOUR])
                latest = db.execute("SELECT body FROM outbox ORDER BY ts DESC LIMIT 1").fetchone()[0]
                self.assertIn("Пропущено часов · 2", latest)
            finally:
                db.close()

    def test_telegram_failure_preserves_pending_report(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            db = connect(Path(work) / "state.sqlite3")
            try:
                with db:
                    db.execute("INSERT INTO outbox VALUES (0, 'test')")
                with patch.dict("os.environ", {"TG_TOKEN": "test", "TG_CHAT_ID": "1"}):
                    with patch("trader.__main__.urlopen", side_effect=TimeoutError):
                        with self.assertRaises(RuntimeError):
                            notify(db)
                    self.assertEqual(db.execute("SELECT count(*) FROM outbox").fetchone()[0], 1)
                    with patch("trader.__main__.urlopen", return_value=io.BytesIO(b'{"ok":true}')):
                        notify(db)
                    self.assertEqual(db.execute("SELECT count(*) FROM outbox").fetchone()[0], 0)
            finally:
                db.close()

    def test_half_hour_report_reuses_candle_without_repeating_decision(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            path = Path(work) / "state.sqlite3"
            db = connect(path)
            history = bars(400)
            start = 400 * HOUR
            run_tick(db, RULES, history, Quote(139, 140, start + 120))
            db.close()
            db = connect(path)
            try:
                run_tick(db, RULES, history, Quote(139, 140, start + 15 * 60))
                run_tick(db, RULES, history, Quote(140, 141, start + 31 * 60))
                run_tick(db, RULES, history, Quote(140, 141, start + 36 * 60))
                reports = db.execute("SELECT ts, body FROM outbox ORDER BY ts").fetchall()
                self.assertEqual([row["ts"] for row in reports], [start + 120, start + 31 * 60])
                self.assertIn("Основной счёт", reports[1]["body"])
                self.assertIn("Эксперименты", reports[1]["body"])
                self.assertTrue(reports[1]["body"].endswith("19:31 · Минск"))
                self.assertNotIn("UTC", reports[1]["body"])
                self.assertEqual(db.execute("SELECT count(*) FROM decisions WHERE arm='active'").fetchone()[0], 1)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
