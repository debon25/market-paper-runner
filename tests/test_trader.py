import contextlib
import io
import json
import math
import tempfile
import unittest
from urllib.parse import parse_qs
from trader.reports import digest, queue_report
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from trader.__main__ import ROOT, connect, notify, run_tick
from trader.engine import active_decision, ARMS, compare_models, risk_decision, Quote, Rules, account, decide, equity, trial_choice
from trader.extended import EXTRA, extended_decision, extended_tick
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

    def test_hourly_learning_when_active_waits(self):
        db = connect(Path(":memory:"))
        self.addCleanup(db.close)
        def step(i, price):
            with contextlib.redirect_stdout(io.StringIO()):
                quiet = [Bar(j*HOUR, 100, 100 + 0.01*math.sin(j), 50) for j in range(400+i)]
                run_tick(db, RULES, quiet, Quote(price, price, (400+i)*HOUR), "SOL")
            return json.loads(db.execute("SELECT body FROM state").fetchone()[0])
        for i in range(4):
            self.assertEqual(step(i, 100)["learning"]["hours"], 0)
        s = step(4, 105)
        result = json.loads(db.execute("SELECT body FROM outcomes").fetchone()[0])
        self.assertEqual(result["best"], "long")
        self.assertEqual(result["returns"]["wait"], 0)
        self.assertTrue(result["missed"])
        self.assertEqual(len(result["lab"]), 3)
        for t in result["lab"].values():
            self.assertAlmostEqual(result["returns"][t["side"]], t["return"])
        first = s["trial"]["models"]
        self.assertEqual(first["experience"]["lab_examples"], 1)
        self.assertNotEqual(first["experience"]["coef"], first["market"]["coef"])
        self.assertEqual(s["learning"]["hours"], 1)
        self.assertEqual(s["active"]["closes"], 0)
        self.assertEqual(step(4, 90)["learning"]["hours"], 1)
        s = step(5, 95)
        self.assertEqual(s["trial"]["models"]["experience"]["outcomes"], 2)
        self.assertEqual(s["model"], first["control"])
        self.assertEqual(s["learning"]["accuracy"]["count"], 2)
        for i in range(6, 9):
            s = step(i, 100)
        self.assertEqual(s["learning"]["accuracy"]["count"], 5)
        self.assertEqual(s["learning"]["missed"], 3)
        self.assertEqual(s["learning"]["hours"], 5)

    def test_trial_winner_activates_only_on_next_bar(self):
        db = connect(Path(":memory:"))
        self.addCleanup(db.close)
        rules = replace(RULES, trial_hours=2, trial_min_closes=1)
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(5):
                run_tick(db, rules, bars(400+i), Quote(100, 100, (400+i)*HOUR))
            s = json.loads(db.execute("SELECT body FROM state").fetchone()[0])
            old = s["model"]
            # Supply a completed winning trade at the boundary of the trial.
            s["trial"]["accounts"]["experience"].update(cash=1050, closes=1, qty=0, entry=None)
            with db:
                db.execute("UPDATE state SET body=?", (json.dumps(s),))
            run_tick(db, rules, bars(405), Quote(100, 100, 405*HOUR))
            s = json.loads(db.execute("SELECT body FROM state").fetchone()[0])
            self.assertTrue(s["last_trial"]["promoted"])
            self.assertEqual(s["last_trial"]["winner"], "experience")
            self.assertNotEqual(s["model"], old)
            active = "SELECT body FROM decisions WHERE arm='active' ORDER BY ts DESC LIMIT 1"
            self.assertEqual(json.loads(db.execute(active).fetchone()[0])["model"], old)
            run_tick(db, rules, bars(406), Quote(100, 100, 406*HOUR))
            self.assertEqual(json.loads(db.execute(active).fetchone()[0])["model"], s["model"])

    def test_no_outcome_on_missing_or_stale_quote(self):
        db = connect(Path(":memory:"))
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()):
            for i, lag in [(0, 0), (4, 1800), (6, 0)]:
                run_tick(db, RULES, bars(400+i), Quote(100, 100, (400+i)*HOUR+lag))
        self.assertEqual(db.execute("SELECT count(*) FROM outcomes").fetchone()[0], 0)

    def test_costs_make_wait_best(self):
        db = connect(Path(":memory:"))
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(5):
                run_tick(db, RULES, bars(400+i), Quote(100, 100.1, (400+i)*HOUR))
        result = json.loads(db.execute("SELECT body FROM outcomes").fetchone()[0])
        self.assertEqual(result["best"], "wait")
        self.assertLess(result["returns"]["long"], 0)
        self.assertLess(result["returns"]["short"], 0)
        self.assertFalse(result["missed"])

    def test_all_seven_start_together_and_daily_refreshes_only_after_24_hours(self):
        state = {"model": fit(bars(400), 400)}
        for i in [0, 1, 23, 24]:
            history = bars(400+i)
            result, _ = compare_models(state, history, Quote(140, 140, (400+i)*HOUR),
                                       RULES, [], {})
            trial = state["trial"]
            self.assertEqual(tuple(result), ARMS)
            self.assertEqual(len({id(w) for w in trial["accounts"].values()}), 7)
            models = trial["models"]
            self.assertEqual(models["daily"]["trained_through"], (399+24*(i//24))*HOUR)
            self.assertEqual(models["control"]["trained_through"], 399*HOUR)
            self.assertEqual(models["market"]["trained_through"], (399+i)*HOUR)
            self.assertNotEqual(result["adaptive"]["signal"], result["experience"]["signal"])
            self.assertEqual(result["risk"]["signal"], result["experience"]["signal"])

    def test_balanced_does_not_overweight_missed_entries(self):
        sample = bars(400)
        event = {"move": 0.1, "best": "long", "lab": {}, "missed": False}
        outcomes = {sample[300].ts: event}
        normal = fit(sample, 400, outcomes=outcomes)
        equal = fit(sample, 400, outcomes=outcomes, equal=True)
        event["missed"] = True
        self.assertEqual(equal, fit(sample, 400, outcomes=outcomes, equal=True))
        self.assertNotEqual(normal, fit(sample, 400, outcomes=outcomes))

    def test_active_comparison_starts_once_and_preserves_old_trial(self):
        old = {"start": 0, "observed": 121, "accounts": {k: account(1000) for k in ARMS}}
        state = {"model": fit(bars(400),400), "trial":old}
        with patch("trader.engine.predict", return_value=.003):
            for i in range(5):
                decisions, _ = compare_models(state, bars(400+i), Quote(100,100,(400+i)*HOUR),
                                              RULES, [], {})
                self.assertEqual(state["trial"]["observed"], i+1)
                for key in ARMS:
                    d = decisions[key]
                    self.assertEqual(d["action"], "buy" if i==0 else "sell" if i==4 else "skip")
                    if i==0:
                        self.assertEqual(state["trial"]["accounts"][key]["cash"],950)
                    if i==4:
                        self.assertLess(d["trade"]["pnl"],0)
        self.assertEqual(state["previous_trial"],old)
        self.assertEqual(state["trial"]["start"],399*HOUR)

    def test_comparison_not_added_to_daily_balance(self):
        row = json.loads(self.daily_row("BTC"))
        row.update(trial_start=100, results=[1,-1,0,2,0,3,-4])
        msg = digest(0,[json.dumps(row)]*3)
        for part in ["A +3,00","B -3,00","G -12,00","$3 003,00","+$3,00"]:
            self.assertIn(part,msg)

    def test_extended_limits_and_exit_feedback(self):
        for key, hours in [("hold12",12),("hold24",24),("hold48",48)]:
            w = account(1000)
            for i in range(hours+1):
                d = extended_decision(key,w,.01,.001,Quote(100,100,(i+1)*HOUR),RULES,i*HOUR)
                self.assertEqual(d["action"], "buy" if not i else "sell" if i==hours else "skip")
            self.assertLess(d["trade"]["pnl"],0)
            after = extended_decision(key,w,None,0,Quote(105,105,(hours+2)*HOUR),RULES,(hours+1)*HOUR)
            self.assertAlmostEqual(after["feedback"]["hold_advantage"],.05)
            self.assertFalse(after["feedback"]["held"])
            self.assertGreater(w["exit_stats"]["bias"],0)

    def test_protective_and_learned_exits(self):
        for key in ["adaptive_exit", "trend"]:
            w=account(1000)
            extended_decision(key,w,-.01,0,Quote(100,100,HOUR),RULES,0)
            d = extended_decision(key,w,-.01, .01 if key=="trend" else 0,
                                  Quote(105,105,2*HOUR),RULES,HOUR)
            self.assertEqual(d["action"],"buy")
            self.assertLess(d["trade"]["pnl"],0)
            self.assertIsNone(d["feedback"])

    def test_extended_migration_and_cat_failure(self):
        series=bars(400)
        state={"model":fit(series,400)}
        q=Quote(140,140,400*HOUR)
        compare_models(state,series,q,RULES,[],{})
        trial=state["trial"]
        before=json.dumps(trial["accounts"])
        with patch("trader.extended.cat_signal",side_effect=ImportError), contextlib.redirect_stdout(io.StringIO()):
            result=extended_tick(trial,series,q,RULES,{})
        self.assertEqual(tuple(result),EXTRA)
        self.assertFalse(result["catboost"]["available"])
        self.assertEqual(extended_tick(trial,series,q,RULES,{}),{})
        self.assertEqual(before,json.dumps(trial["accounts"]))
        self.assertEqual(trial["extended"]["observed"],1)

    def test_extended_report(self):
        row=json.loads(self.daily_row("BTC"))
        row.update(trial_start=100,extra_start=100,results=list(range(15)))
        msg=digest(0,[json.dumps(row)]*3)
        for part in ["A +0,00","H +21,00","O +42,00","$3 003,00"]:
            self.assertIn(part,msg)
        self.assertLess(len(msg),500)

    def test_risk_exit_and_cooldown(self):
        w = account(1000)
        risk_decision(w, .03, Quote(100, 100, HOUR), RULES, 0)
        exit_ = risk_decision(w, .03, Quote(96, 96, 2*HOUR), RULES, HOUR)
        self.assertAlmostEqual(exit_["trade"]["pnl"], 50 * (Quote(96,96,0).sell(RULES)/Quote(100,100,0).buy(RULES)-1))
        self.assertIsNone(risk_decision(w, .03, Quote(97, 97, 4*HOUR), RULES, 3*HOUR)["trade"])
        self.assertEqual(risk_decision(w, -.03, Quote(97, 97, 6*HOUR), RULES, 5*HOUR)["action"], "sell")
        self.assertGreater(risk_decision(w, -.03, Quote(92, 92, 10*HOUR), RULES, 9*HOUR)["trade"]["pnl"], 0)

    def test_upgrade_does_not_repeat_existing_orders(self):
        db = connect(Path(":memory:"))
        self.addCleanup(db.close)
        with contextlib.redirect_stdout(io.StringIO()):
            history = bars(400)
            run_tick(db, RULES, history, Quote(140,140,400*HOUR))
            before = json.loads(db.execute("SELECT body FROM state").fetchone()[0])
            before.update(report_version=3, trial=None)
            with db:
                db.execute("DELETE FROM outbox")
                db.execute("DELETE FROM decisions WHERE arm!='active' AND arm NOT LIKE 'lab_%'")
                db.execute("UPDATE state SET body=?", (json.dumps(before),))
            for _ in range(2):
                run_tick(db, RULES, history, Quote(141,141,400*HOUR+300))
        after = json.loads(db.execute("SELECT body FROM state").fetchone()[0])
        self.assertEqual(after["lab"],before["lab"])
        self.assertEqual(after["active"],before["active"])
        self.assertEqual(after["trial"]["observed"],1)
        reports = db.execute("SELECT body FROM outbox").fetchall()
        self.assertEqual(len(reports),0)

    def test_eth_separate_journal(self):
        db = connect(Path(":memory:"))
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                run_tick(db, RULES, bars(600), Quote(150, 151, 600*HOUR), "ETH")
        self.assertEqual(db.execute("SELECT count(*) FROM decisions").fetchone()[0], 19)
        self.assertEqual(db.execute("SELECT count(*) FROM outbox").fetchone()[0],0)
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
                run_tick(db, RULES, bars(405), Quote(140, 141, 405 * HOUR))
                self.assertEqual(db.execute("SELECT count(*) FROM outbox").fetchone()[0], 1)
            finally:
                db.close()

    def daily_row(self, asset):
        return json.dumps(dict(asset=asset, balance=1001, pnl=1, closed=1, buy=0.1, sell=0.1,
                               position=0, halted=False, missing=0))

    def test_telegram_failure_preserves_pending_report(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            db = connect(Path(work) / "state.sqlite3")
            try:
                with db:
                    db.execute("INSERT INTO outbox VALUES (0, ?)", (self.daily_row("BTC"),))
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

    def test_half_hour_checks_do_not_queue_reports(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            path = Path(work) / "state.sqlite3"
            db = connect(path)
            history = bars(401)
            start = 401 * HOUR
            run_tick(db, RULES, history, Quote(139, 140, start + 120))
            db.close()
            db = connect(path)
            try:
                run_tick(db, RULES, history, Quote(139, 140, start + 15 * 60))
                run_tick(db, RULES, history, Quote(140, 141, start + 31 * 60))
                run_tick(db, RULES, history, Quote(140, 141, start + 36 * 60))
                reports = db.execute("SELECT ts, body FROM outbox ORDER BY ts").fetchall()
                self.assertEqual(reports, [])
                self.assertEqual(db.execute("SELECT count(*) FROM decisions WHERE arm='active'").fetchone()[0], 1)
            finally:
                db.close()


    def test_daily_minsk_only_and_short_cover(self):
        db = connect(Path(":memory:"))
        self.addCleanup(db.close)
        end = (24*20+16)*HOUR
        state = {"asset":"BTC", "active":account(1000)}
        for j in range(25):
            ts = end - (25-j)*HOUR
            t = {0:{"qty":4}, 5:{"qty":.02}, 24:{"qty":.02, "pnl":4}}.get(j)
            d = {"equity":1000+j, "trade":t, "action":"sell" if j==5 else "buy"}
            db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?)",
                       (ts,"active",ts+HOUR,100,100,json.dumps(d)))
            if j:
                for _ in range(2):
                    queue_report(db,state,RULES,Quote(100,100,ts+HOUR),ts)
        reports = list(db.execute("SELECT ts,body FROM outbox"))
        self.assertEqual([r[0] for r in reports],[end])
        msg = digest(end,[reports[0][1]])
        for part in ["19:00", "Куплено · 0,02 BTC", "Продано · 0,02 BTC",
                     "Закрыто сделок · 1", "+$24,00", "$1 024,00"]:
            self.assertIn(part,msg)
        self.assertLess(len(msg),350)

    def test_active_small_trades_keep_cost_benchmark_strict(self):
        w = account(1000)
        q = Quote(100,100,HOUR)
        self.assertIsNone(active_decision(w,.002,q,RULES,0)["trade"])
        self.assertEqual(active_decision(w,-.003,q,RULES,HOUR)["action"],"sell")
        self.assertAlmostEqual(w["cash"],950)
        self.assertEqual(decide(account(1000),-.003,q,RULES,0)["action"],"skip")
        close = active_decision(w,-.003,q,RULES,5*HOUR)
        self.assertEqual(close["action"],"buy")
        self.assertLess(close["trade"]["pnl"],0)
        self.assertEqual(close["signal"],-.003)

    def test_aggregate_waits_for_delayed_pair_and_sends_once(self):
        dbs = [connect(Path(":memory:")) for _ in range(3)]
        for db in dbs:
            self.addCleanup(db.close)
        for i in range(2):
            with dbs[i]:
                dbs[i].execute("INSERT INTO outbox VALUES (0, ?)", (self.daily_row(["BTC","ETH"][i]),))
        with patch.dict("os.environ", {"TG_TOKEN":"test","TG_CHAT_ID":"1"}), patch(
                "trader.__main__.time.time",return_value=301), patch(
                "trader.__main__.urlopen",return_value=io.BytesIO(b'{"ok":true}')) as send:
            with contextlib.redirect_stdout(io.StringIO()):
                notify(dbs[0],dbs[1:])
                send.assert_not_called()
                with dbs[2]:
                    dbs[2].execute("INSERT INTO outbox VALUES (0, ?)",(self.daily_row("SOL"),))
                notify(dbs[0],dbs[1:])
                notify(dbs[0],dbs[1:])
            send.assert_called_once()
            message = parse_qs(send.call_args.args[0].data.decode())["text"][0]
            self.assertIn("0,1 BTC · 0,1 ETH · 0,1 SOL",message)
            self.assertIn("+$3,00",message)
            self.assertIn("$3 003,00",message)
            self.assertTrue(message.endswith("Минск"))

if __name__ == "__main__":
    unittest.main()
