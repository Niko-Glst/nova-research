"""Stage 3b: the statement, weekly values, returns, M2 and the listing checks."""

from __future__ import annotations

import csv
import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from config.settings import load_pipeline_config
from portfolio import ecb, performance, run, run_index, stage
from portfolio.book import load_book
from portfolio.degiro import StatementError, read_statement

CONFIG = load_pipeline_config()
HEADER = ["Datum", "Tijd", "Valutadatum", "Product", "ISIN", "Omschrijving", "FX",
          "Mutatie", "", "Saldo", "", "Order Id"]


def _statement(path, rows):
    """`rows` as (date dd-mm-yyyy, isin, text, currency, amount), oldest first."""
    running, balance = 0.0, []
    for _, _, text, _, amount in rows:
        if not any(word in text for word in ("Cash Sweep", "Processed", "Overboeking")):
            running += float(amount.replace(".", "").replace(",", "."))
        balance.append(f"{running:.2f}".replace(".", ","))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        # newest first, as exported
        for (day, isin, text, currency, amount), saldo in reversed(list(zip(rows, balance,
                                                                           strict=True))):
            writer.writerow([day, "10:00", day, "X", isin, text, "", currency, amount,
                             "EUR", saldo, ""])
    return path


ROWS = [
    ("01-01-2026", "", "flatex Deposit", "EUR", "1.000,00"),
    ("01-01-2026", "", "Degiro Cash Sweep Transfer", "EUR", "1.000,00"),
    ("02-01-2026", "AA", "Koop 10 @ 50 EUR", "EUR", "-500,00"),
    ("07-01-2026", "", "flatex Deposit", "EUR", "700,00"),
    ("07-01-2026", "", "Processed Flatex Withdrawal", "EUR", "-3,00"),
    ("14-01-2026", "", "flatex terugstorting", "EUR", "-100,00"),
]


class TestStatement:
    def test_cash_flows_and_trades(self, tmp_path):
        trades, cash = read_statement(_statement(tmp_path / "s.csv", ROWS))
        assert trades[["isin", "quantity", "price"]].values.tolist() == [["AA", 10.0, 50.0]]
        assert cash["amount"].sum() == pytest.approx(1100.0)  # sweeps and bookkeeping left out
        assert cash.loc[cash["external"], "amount"].tolist() == [1000.0, 700.0, -100.0]

    def test_a_decimal_amount_stays_a_decimal(self, tmp_path):
        rows = [*ROWS, ("15-01-2026", "", "Dividend", "EUR", "12,5")]
        assert read_statement(_statement(tmp_path / "s.csv", rows))[1]["amount"].iloc[-1] == 12.5

    def test_an_unreadable_trade_stops(self, tmp_path):
        rows = [*ROWS, ("15-01-2026", "AA", "Iets @ vreemds", "EUR", "1,00")]
        with pytest.raises(StatementError, match="cannot read"):
            read_statement(_statement(tmp_path / "s.csv", rows))


def _series(values, start="2025-12-29"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


FRIDAYS = performance.fridays("2026-01-16", 3)  # 2, 9 and 16 January


class TestWeeks:
    def _book(self, tmp_path, closes, estimate=frozenset(), rows=ROWS):
        trades, cash = read_statement(_statement(tmp_path / "s.csv", rows))
        return performance.weekly_book(trades, cash, FRIDAYS, closes, {}, estimate)

    def test_deposits_and_withdrawals_are_not_performance(self, tmp_path):
        book = self._book(tmp_path, {"AA": ("EUR", _series([50.0] * 20))})
        assert book["value"].tolist() == [1000.0, 1700.0, 1600.0]
        assert book["flow"].tolist() == [0.0, 700.0, -100.0]
        # 700 arrived on Wednesday: in the book 2 of the 7 days.
        assert book["weighted_flow"].iloc[1] == pytest.approx(200.0)
        assert performance.weekly_returns(book).tolist() == [0.0, 0.0]

    def test_a_price_move_is_a_return_over_the_weighted_base(self, tmp_path):
        closes = _series([50.0] * 5 + [60.0] * 15)  # up from Monday 5 January
        returns = performance.weekly_returns(self._book(tmp_path, {"AA": ("EUR", closes)}))
        assert returns.iloc[0] == pytest.approx(100.0 / (1000.0 + 200.0))

    def test_no_price_and_no_consent_makes_the_week_unavailable(self, tmp_path):
        book = self._book(tmp_path, {})
        assert book["value"].isna().all() and book["unpriced"].tolist() == ["AA"] * 3
        assert performance.weekly_returns(book).empty

    def test_consent_carries_the_own_price_and_says_so(self, tmp_path):
        book = self._book(tmp_path, {}, frozenset({"AA"}))
        assert book["value"].iloc[0] == 1000.0 and book["estimated"].iloc[0] == 500.0

    def test_the_window_starts_after_the_last_unavailable_week(self):
        index = pd.date_range("2026-01-02", periods=4, freq="W-FRI")
        book = pd.DataFrame({"value": [100.0, np.nan, 100.0, 110.0], "flow": 0.0,
                             "weighted_flow": 0.0}, index=index)
        assert performance.weekly_returns(book).round(4).tolist() == [0.1]

    def test_empty_weeks_before_the_first_money_are_left_out(self):
        index = pd.date_range("2026-01-02", periods=4, freq="W-FRI")
        book = pd.DataFrame({"value": [0.0, 0.0, 100.0, 101.0], "flow": 0.0,
                             "weighted_flow": 0.0}, index=index)
        assert len(performance.weekly_returns(book)) == 1


def _weeks(values):
    return pd.Series(values, index=pd.date_range("2026-01-02", periods=len(values),
                                                  freq="W-FRI"), dtype=float)


class TestM2:
    def _m2(self, book, bench, rf=0.0):
        return performance.m2(_weeks(book), _weeks(bench), _weeks([rf] * len(book)), 104)

    def test_worked_example_above_the_risk_free_rate(self):
        result = self._m2([0.02, 0.0], [0.04, -0.04])
        # D = 0.02; sigma_D = 0.02/sqrt2; sigma_B = 0.08/sqrt2; ratio 4
        assert result.m2 == pytest.approx(0.08)

    def test_a_shortfall_is_never_shrunk_below_a_third(self):
        result = self._m2([-0.20, 0.0], [0.01, -0.01])
        # ratio 0.1, floor 1/3: -0.20 / 3
        assert result.m2 == pytest.approx(-0.20 / 3)

    def test_the_volatility_floor_binds(self):
        result = self._m2([0.01, 0.01], [0.02, -0.02])
        sigma_bench = 0.04 / math.sqrt(2)
        assert result.m2 == pytest.approx((1.01 ** 2 - 1) * sigma_bench / 0.002)

    def test_no_excess_return_gives_the_risk_free_return(self):
        assert self._m2([0.0, 0.0], [0.01, -0.01]).m2 == 0.0

    def test_estimates_in_the_window_are_stated(self):
        values = pd.DataFrame({"value": [100.0, 200.0], "estimated": [10.0, 0.0]},
                              index=_weeks([0, 0]).index)
        result = performance.m2(_weeks([0.01, 0.02]), _weeks([0.01, -0.01]), _weeks([0, 0]),
                                104, values)
        assert (result.estimated_weeks, result.max_estimated_share) == (1, 0.1)

    def test_the_rate_is_continuously_compounded(self):
        rate = pd.Series([5.2], index=[pd.Timestamp("2026-01-01")])
        got = performance.weekly_risk_free(rate, performance.fridays("2026-01-02", 1))
        assert got.iloc[0] == pytest.approx(math.exp(0.001) - 1)


class TestListing:
    def _check(self, tmp_path, price="50", splits=None, rows=()):
        statement = [("02-01-2026", "AA", f"Koop 10 @ {price} EUR", "EUR", "-1,00"), *rows]
        trades, _ = read_statement(_statement(tmp_path / "s.csv", statement))
        bars = pd.DataFrame({"Low": 49.0, "High": 51.0, "Close": 50.0},
                            index=pd.bdate_range("2025-12-29", periods=30))
        splits = pd.Series(0.0, index=bars.index) if splits is None else splits
        return performance.check_listing("AA", trades, bars, "EUR", splits,
                                         pd.Timestamp("2026-01-01"))

    def test_a_fitting_listing(self, tmp_path):
        assert self._check(tmp_path) == []

    def test_a_trade_far_from_the_days_range(self, tmp_path):
        assert "outside" in self._check(tmp_path, price="80")[0]

    def test_a_split_missing_from_the_statement(self, tmp_path):
        splits = pd.Series({pd.Timestamp("2026-01-12"): 2.0})
        assert "missing in the statement" in self._check(tmp_path, splits=splits)[0]

    def test_a_statement_split_the_prices_do_not_have(self, tmp_path):
        rows = [("12-01-2026", "AA", "SPLIT AANPASSING: 10 X@50 EUR", "EUR", "500,00"),
                ("12-01-2026", "AA", "SPLIT AANPASSING: 20 X@25 EUR", "EUR", "-500,00")]
        assert "the prices do not" in self._check(tmp_path, rows=rows)[0]

    def test_unadjust_restores_the_price_of_the_day(self):
        bars = pd.DataFrame({"Low": 1.0, "High": 1.0, "Close": [10.0, 11.0]},
                            index=pd.to_datetime(["2026-01-05", "2026-01-07"]))
        splits = pd.Series({pd.Timestamp("2026-01-06"): 4.0})
        assert performance.unadjust(bars, splits)["Close"].tolist() == [40.0, 11.0]


class TestStage:
    def _setup(self, tmp_path, cash=1100.0, symbol="AA.AS"):
        _statement(tmp_path / "s.csv", ROWS)
        book = {"as_of": "2026-01-16", "cash": {"EUR": cash},
                "source": str(tmp_path / "s.csv"),
                "positions": [{"symbol": "AA.AS", "symbol_verified": True, "type": "stock",
                               "quantity": 10.0, "currency": "EUR",
                               "entry_date": "2026-01-02", "average_price": 50.0}]}
        (tmp_path / "book.yaml").write_text(yaml.safe_dump(book), encoding="utf-8")
        (tmp_path / "map.yaml").write_text(
            yaml.safe_dump({"AA": {"symbol": symbol, "currency": "EUR"}}), encoding="utf-8")
        return load_book(tmp_path / "book.yaml")

    def _run(self, tmp_path, book, history=None, factor_test=None):
        def bars(symbol, start):
            index = pd.bdate_range(start, "2026-01-16")
            close = 50.0 + np.arange(len(index)) % 3 * 0.5
            return pd.DataFrame({"Low": 49.0, "High": 52.0, "Close": close,
                                 "Stock Splits": 0.0}, index=index)

        return stage.run(book, datetime(2026, 1, 17, 12, tzinfo=timezone.utc), CONFIG,
                         tmp_path / "map.yaml", bars=bars, currency_of=lambda s: "EUR",
                         rate=lambda start: pd.Series(2.0, index=pd.bdate_range(start, periods=900)),
                         correlate=None, history=history, factor_test=factor_test)

    def test_figures_from_a_statement(self, tmp_path):
        result = self._run(tmp_path, self._setup(tmp_path))
        assert result.summary["m2"][0]["weeks"] == 2
        assert result.summary["rules"]["cash not below zero now"]
        assert "weekly.csv" in result.files
        assert any("fewer than 104" in w for w in result.warnings)

    def test_a_failed_allocation_keeps_the_other_figures(self, tmp_path):
        def history(symbol, start):
            raise stage.StageError("no long history")

        result = self._run(tmp_path, self._setup(tmp_path), history)
        assert result.summary["allocation"]["status"].startswith("not computed")
        assert any(w.startswith("allocation not computed") for w in result.warnings)
        assert result.summary["m2"] and result.summary["rules"] and "weekly.csv" in result.files
        assert "allocation.csv" not in result.files

    def test_a_failed_factor_step_keeps_the_other_figures(self, tmp_path):
        def history(symbol, start):
            return pd.Series(50.0, index=pd.bdate_range(start, "2026-01-16"))

        def broken(*args):
            raise stage.StageError("no factor files")

        result = self._run(tmp_path, self._setup(tmp_path), history, broken)
        assert result.summary["factors"]["status"].startswith("not computed")
        assert result.summary["m2"] and "weekly.csv" in result.files
        assert "factors.csv" not in result.files

    def test_a_cash_difference_stops(self, tmp_path):
        with pytest.raises(stage.StageError, match="cash"):
            self._run(tmp_path, self._setup(tmp_path, cash=1105.0))

    def test_a_held_instrument_without_a_price_stops(self, tmp_path):
        # The statement's ISIN has no symbol, so the book cannot match it either.
        with pytest.raises(stage.StageError):
            self._run(tmp_path, self._setup(tmp_path, symbol=None))

    @pytest.mark.parametrize("now, friday", [
        (datetime(2026, 11, 27, 12, tzinfo=timezone.utc), "2026-11-20"),
        (datetime(2026, 11, 27, 21, 30, tzinfo=timezone.utc), "2026-11-27"),
    ])
    def test_a_friday_counts_after_the_us_close(self, now, friday):
        assert stage.last_finished_friday(now, date(2026, 12, 1)) == pd.Timestamp(friday)


class TestStatementGuards:
    def test_an_unknown_money_row_stops(self, tmp_path):
        rows = [*ROWS, ("15-01-2026", "", "iDEAL storting", "EUR", "5,00")]
        with pytest.raises(StatementError, match="unknown money row"):
            read_statement(_statement(tmp_path / "s.csv", rows))

    def test_cash_that_differs_from_the_brokers_balance_stops(self):
        day = pd.Timestamp("2026-01-02")
        cash = pd.DataFrame({"day": [day], "currency": ["EUR"], "amount": [10.0]})
        broker = pd.DataFrame({"day": [day], "currency": ["EUR"], "balance": [12.0]})
        with pytest.raises(stage.StageError, match="on the statement"):
            stage.check_balances(cash, broker, [day])
        with pytest.raises(stage.StageError, match="USD has no balance"):
            stage.check_balances(cash.assign(currency="USD"), broker, [day])
        # Cents left behind need no balance row.
        stage.check_balances(cash.assign(currency="USD", amount=0.01),
                             broker.iloc[:0], [day])

    @pytest.mark.parametrize("value, shown", [(0, "0"), (1, "1"), (True, "yes"), (False, "NO")])
    def test_a_count_is_not_a_yes_or_no(self, value, shown):
        assert run_index._rule(value) == shown


class TestPortfolioOnly:
    def _run(self, tmp_path, portfolio=None, source=True):
        TestStage()._setup(tmp_path)
        if not source:
            raw = yaml.safe_load((tmp_path / "book.yaml").read_text(encoding="utf-8"))
            del raw["source"]
            (tmp_path / "book.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")

        def check_data(holdings, cash, now, config):
            result = run.datacheck.DataCheck()
            for symbol, currency in holdings.items():
                result.quotes[symbol] = run.datacheck.Quote(symbol, currency,
                                                            date(2026, 1, 16), 50.0, 0)
            return result

        def analyze(symbol):
            raise AssertionError("no research in a portfolio-only run")

        def figures(book, now, config):
            return stage.Portfolio(summary={"m2": [], "rules": {}, "fx_note": ""},
                                   files={"weekly.csv": "friday\n"})

        return run.run(tmp_path / "book.yaml", tmp_path / "runs", tmp_path / "reports",
                       portfolio_only=True, now=datetime(2026, 1, 17, tzinfo=timezone.utc),
                       analyze=analyze, check_data=check_data, portfolio=portfolio or figures)

    def test_figures_without_research_or_history(self, tmp_path):
        result = self._run(tmp_path)
        assert result.ok and result.manifest["complete"]
        assert result.folder.name == "2026-01-17-portfolio"
        assert (result.folder / "weekly.csv").exists()
        assert not (tmp_path / "reports").exists() and not result.manifest["written"]

    def test_a_portfolio_failure_is_an_error(self, tmp_path):
        def broken(book, now, config):
            raise stage.StageError("no rate")

        result = self._run(tmp_path, broken)
        assert not result.manifest["complete"]
        assert "no rate" in result.manifest["errors"][0]

    def test_without_a_statement_it_is_an_error(self, tmp_path):
        result = self._run(tmp_path, source=False)
        assert not result.ok and not result.manifest["complete"]


class TestEcb:
    def test_the_csv_is_read_by_date(self):
        text = "KEY,TIME_PERIOD,OBS_VALUE\nx,2026-11-26,2.91\nx,2026-11-25,2.90\n"
        assert ecb.parse_csv(text).tolist() == [2.90, 2.91]

    def test_only_allowlisted_series(self):
        with pytest.raises(ValueError, match="allowlisted"):
            ecb.fetch_rate(date(2026, 1, 1), "OTHER")
