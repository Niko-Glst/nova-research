"""Single-symbol research orchestrator.

Runs the seven analysts for one ticker -- technical, fundamental (with niche peer
comparison), sentiment, insider activity, market flows, market breadth and macro --
and combines their stances into one weighted verdict with the reasoning behind it.
It also reads the S&P 500's last move against the move VIX implied
(agents/implied_move.py), shown but not scored, and the risk gate with a position
size (agents/risk_read.py), likewise.

The weights encode how much each leg deserves to be trusted:

- Fundamentals (1.0) carry the most, because they are measured rather than
  inferred, and the peer comparison makes valuation a relative judgment.
- Technicals (0.8) describe the current trend, which is real but shorter-lived.
- Insider activity (0.6) is a genuine signal but a noisy one -- routine selling
  dominates the data at large caps (see agents/insider_analyst.py).
- Sentiment (0.4) is the weakest, being a lexicon read over a thin sample.
- Flows (0.4, added 2026-10-21 at the owner's choice) read the conditions for
  buybacks and systematic-fund buying or selling. They are proxies with no
  tested history yet, hence the same weight as sentiment (agents/flow_analyst.py).
- Breadth (0.5, owner 2026-10-25) reads the equal- over cap-weight S&P 500
  regime; 0.8 at first, lowered after its backtest found no significant edge.

- Macro (0.4, owner 2026-11-30) reads rates, inflation and credit spreads by
  untested thresholds (agents/macro.py).

All weights live in config/scoring.yaml (`legs`).

A leg that could not be computed contributes nothing rather than counting as
neutral: absence of data is not evidence of balance.

This produces a research verdict, not advice, and places no orders.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from common import price_start
from agents import macro as macro_leg
from agents import breadth_analyst, currency, fa_analyst, flow_analyst, flow_evidence, implied_move
from agents import insider_analyst, position_strategy, risk_read, sentiment_analyst
from agents import track_record
from agents import strategy_agent
from agents import swot as swot_module
from agents import ta_analyst, thesis as thesis_module
from backtests import backtest_engine, monte_carlo, outcome_distribution
from common.replay import ReplayMiss
from config.settings import load_scoring_config

# How much each leg counts toward the combined score (config/scoring.yaml).
WEIGHTS = {str(k): float(v) for k, v in load_scoring_config()["legs"].items()}

# Version of the scoring model that produced a report (config/scoring.yaml).
MODEL_VERSION = str(load_scoring_config()["model_version"])

# Stance vocabulary differs per analyst; this maps each to a numeric direction.
_STANCE_VALUES = {
    "bullish": 1.0,
    "undervalued": 1.0,
    "neutral": 0.0,
    "fair": 0.0,
    "bearish": -1.0,
    "overvalued": -1.0,
    "favourable": 1.0,
    "unfavourable": -1.0,
}

# Score thresholds for the final verdict, on a -1..1 scale.
_POSITIVE_THRESHOLD = 0.25
_NEGATIVE_THRESHOLD = -0.25


@dataclass(frozen=True)
class ResearchReport:
    """The combined read across every analyst that produced a result."""

    symbol: str
    verdict: str  # "positive" / "negative" / "mixed" / "inconclusive"
    score: float  # -1.0 .. 1.0
    confidence: float  # 0.0 .. 1.0, share of total weight that reported
    technical: ta_analyst.TechnicalRead | None = None
    fundamental: fa_analyst.FundamentalRead | None = None
    sentiment: sentiment_analyst.SentimentRead | None = None
    insider: insider_analyst.InsiderRead | None = None
    flows: flow_analyst.FlowRead | None = None
    breadth: breadth_analyst.BreadthRead | None = None
    market_move: implied_move.MarketMove | None = None  # shown, not scored
    # The figures the macro leg read (agents/macro.read), and what the rules made of them.
    macro: list | None = None
    macro_read: macro_leg.MacroRead | None = None
    # Earlier verdicts on this ticker, settled against its local index (shown only).
    past_calls: list | None = None
    errors: dict[str, str] = field(default_factory=dict)
    summary: str = ""
    thesis: thesis_module.Thesis | None = None
    swot: swot_module.Swot | None = None
    backtest: backtest_engine.BacktestResult | None = None
    monte_carlo: monte_carlo.MonteCarloResult | None = None
    # Terminal returns from the simulation, kept for the histogram. Excluded
    # from repr: this is thousands of floats.
    simulated_returns: object = field(default=None, repr=False)
    buy_hold_equity: object = field(default=None, repr=False)
    outcomes: outcome_distribution.OutcomeDistribution | None = None
    # The position-trading rule (agents/position_strategy.py), with --simulate.
    position_backtest: object = None
    # The other rules, as (name, rationale, BacktestResult), with --simulate.
    other_rules: list = field(default_factory=list)
    # The risk gate and position size (agents/risk_read.py); shown, not scored.
    risk: risk_read.RiskRead | None = None
    model_version: str = ""


def _stance_value(stance: str | None) -> float | None:
    """Map an analyst stance to -1/0/+1, or None when it carries no direction."""
    if stance is None:
        return None
    return _STANCE_VALUES.get(stance.lower())


def analyze(
    symbol: str,
    period: str = "1y",
    include_peers: bool = True,
    insider_lookback_days: int = insider_analyst.DEFAULT_LOOKBACK_DAYS,
    strict_allowlist: bool = True,
    run_simulation: bool = False,
    backtest_period: str = "5y",
    num_simulations: int = 2000,
    on_progress: Callable[[str, str], None] | None = None,
    ask_peers: Callable[[str, str, list[str]], list[str] | None] | None = None,
    macro_figures: list[dict] | None = None,
) -> ResearchReport:
    """Run every analyst for a symbol and combine their verdicts.

    A failing analyst is recorded in `errors` and excluded from the score; one
    broken data source should not cost you the other three reads.

    `on_progress(stage, message)` is called as each stage starts and finishes,
    so a caller with a user waiting can show what is happening. A full run takes
    one to three minutes, almost all of it rate-limit sleeping, and silence for
    that long reads as a hang.

    `ask_peers` lets a caller with a user waiting supply peers for a company that
    has no group of its own (see fa_analyst.compare_to_peers).

    `macro_figures` lets a batch use one macro read (agents/macro.read) for all.
    """
    symbol = symbol.strip().upper()
    if not symbol:
        raise ValueError("symbol must be a non-empty string")

    def report_progress(stage: str, message: str) -> None:
        if on_progress is not None:
            # A failing progress callback must never take down the analysis.
            try:
                on_progress(stage, message)
            except Exception:
                pass

    errors: dict[str, str] = {}

    technical: ta_analyst.TechnicalRead | None = None
    report_progress("technical", "Fetching price history and computing indicators")
    try:
        technical = ta_analyst.analyze(symbol, period=period)
        report_progress("technical", f"Technical read: {technical.signal}")
    except Exception as exc:
        errors["technical"] = f"{type(exc).__name__}: {exc}"
        report_progress("technical", "Technical analysis unavailable")

    fundamental: fa_analyst.FundamentalRead | None = None
    report_progress(
        "fundamental",
        "Fetching fundamentals"
        + (" and comparing against niche peers" if include_peers else ""),
    )
    try:
        fundamental = fa_analyst.analyze(symbol, include_peers=include_peers, ask_peers=ask_peers)
        report_progress("fundamental", f"Fundamental read: {fundamental.signal}")
    except Exception as exc:
        errors["fundamental"] = f"{type(exc).__name__}: {exc}"
        report_progress("fundamental", "Fundamental analysis unavailable")

    sentiment: sentiment_analyst.SentimentRead | None = None
    report_progress("sentiment", "Reading news and Reddit sentiment")
    try:
        sentiment = sentiment_analyst.analyze(
            symbol,
            strict_allowlist=strict_allowlist,
            company_name=fundamental.name if fundamental else "",
        )
        report_progress("sentiment", f"Sentiment read: {sentiment.signal}")
    except Exception as exc:
        errors["sentiment"] = f"{type(exc).__name__}: {exc}"
        report_progress("sentiment", "Sentiment unavailable")

    insider: insider_analyst.InsiderRead | None = None
    report_progress("insider", "Classifying Form 4 insider filings")
    try:
        insider = insider_analyst.analyze(
            symbol, lookback_days=insider_lookback_days,
            company_name=fundamental.name if fundamental else "")
        report_progress("insider", f"Insider read: {insider.signal}")
    except Exception as exc:
        errors["insider"] = f"{type(exc).__name__}: {exc}"
        report_progress("insider", "Insider data unavailable")

    flows: flow_analyst.FlowRead | None = None
    report_progress("flows", "Reading buybacks, systematic-fund conditions and options")
    try:
        flows = flow_analyst.analyze(symbol)
        report_progress("flows", f"Flows read: {flows.signal}")
    except Exception as exc:
        errors["flows"] = f"{type(exc).__name__}: {exc}"
        report_progress("flows", "Flow data unavailable")

    breadth: breadth_analyst.BreadthRead | None = None
    report_progress("breadth", "Reading market breadth (equal- vs cap-weighted S&P 500)")
    try:
        breadth = breadth_analyst.analyze(
            symbol,
            sector=fundamental.sector if fundamental and fundamental.sector else None,
            market_cap=fundamental.metrics.get("market_cap_usd") if fundamental else None,
        )
        report_progress("breadth", f"Breadth read: {breadth.signal}")
    except Exception as exc:
        errors["breadth"] = f"{type(exc).__name__}: {exc}"
        report_progress("breadth", "Breadth data unavailable")

    market_move: implied_move.MarketMove | None = None
    report_progress("market", "Reading the S&P 500's last move against VIX/16")
    try:
        market_move = implied_move.analyze()
        report_progress("market", f"Market move: {market_move.tier}")
    except Exception as exc:
        errors["market"] = f"{type(exc).__name__}: {exc}"
        report_progress("market", "Market move unavailable")

    past_calls: list | None = None
    report_progress("history", "Settling earlier verdicts on this ticker")
    try:
        past_calls = track_record.for_symbol(symbol)
        report_progress("history", f"{len(past_calls)} earlier call(s) on {symbol}")
    except Exception as exc:
        errors["track_record"] = f"{type(exc).__name__}: {exc}"
        report_progress("history", "Track record unavailable")

    # --- Backtest and simulation (opt-in: it refetches a longer history) ---
    backtest_result = None
    simulation = None
    simulated = None
    buy_hold = None
    outcomes = None
    position_backtest = None
    other_rules: list = []
    if run_simulation:
        report_progress("simulation", "Running backtest and outcome simulation")
        try:
            history = price_start.usable(
                symbol, ta_analyst.fetch_price_history(symbol, period=backtest_period))
            signals = strategy_agent.moving_average_crossover(history, symbol=symbol)
            backtest_result = backtest_engine.run_backtest(
                history, signals.entries, signals.exits, fees_bps=10, symbol=symbol
            )

            import numpy as _np

            equity = backtest_result.equity_curve.to_numpy()
            closes = history["Close"].astype(float).to_numpy()
            buy_hold = closes / closes[0]

            try:
                outcomes = outcome_distribution.build_distribution(
                    symbol, history, num_simulations=5000, seed=42
                )
            except Exception as exc:
                errors["outcomes"] = f"{type(exc).__name__}: {exc}"

            strategy_returns = _np.diff(equity) / equity[:-1]
            if strategy_returns.size > 2 and strategy_returns.std() > 0:
                simulation = monte_carlo.run_monte_carlo(
                    symbol,
                    strategy_returns,
                    num_simulations=num_simulations,
                    observed_return_pct=backtest_result.annualized_return_pct,
                    seed=42,
                )
                paths = monte_carlo.resample_returns(
                    strategy_returns, num_simulations, 252, seed=42
                )
                simulated = (_np.cumprod(1.0 + paths, axis=1)[:, -1] - 1.0) * 100.0
            try:  # the position-trading rule, beside the crossover
                position_backtest = position_strategy.run(symbol, history, num_simulations)
            except Exception as exc:
                errors["position_backtest"] = f"{type(exc).__name__}: {exc}"
            try:  # the two other rules, on the same history and costs
                for name, rule in (("Trend and momentum", strategy_agent.thesis_signals),
                                   ("Donchian breakout", strategy_agent.donchian_breakout)):
                    rule_signals = rule(history, symbol=symbol)
                    other_rules.append((name, rule_signals.rationale, backtest_engine.run_backtest(
                        history, rule_signals.entries, rule_signals.exits, fees_bps=10,
                        symbol=symbol)))
            except Exception as exc:
                errors["other_rules"] = f"{type(exc).__name__}: {exc}"
            report_progress("simulation", "Simulation complete")
        except Exception as exc:
            errors["backtest"] = f"{type(exc).__name__}: {exc}"
            report_progress("simulation", "Simulation unavailable")

    macro_read: macro_leg.MacroRead | None = None
    report_progress("macro", "Reading rates, inflation and credit spreads")
    try:
        if macro_figures is None:
            macro_figures = macro_leg.read()
        macro_read = macro_leg.analyze(symbol, macro_figures)
        report_progress("macro", f"Macro read: {macro_read.signal}")
    except ReplayMiss:
        raise
    except Exception as exc:  # noqa: BLE001 -- one leg down must not cost the others
        errors["macro"] = f"{type(exc).__name__}: {exc}"
        report_progress("macro", "Macro unavailable")

    # --- Combine ----------------------------------------------------------
    legs = {
        "technical": technical.signal if technical else None,
        "fundamental": fundamental.signal if fundamental else None,
        "sentiment": sentiment.signal if sentiment else None,
        "insider": insider.signal if insider else None,
        "flows": flows.signal if flows else None,
        "breadth": breadth.signal if breadth else None,
        "macro": macro_read.signal if macro_read else None,
    }

    weighted_sum = 0.0
    reporting_weight = 0.0

    for leg, stance in legs.items():
        value = _stance_value(stance)
        if value is None:  # missing, or an "unknown" stance
            continue
        weight = WEIGHTS[leg]
        weighted_sum += value * weight
        reporting_weight += weight

    total_weight = sum(WEIGHTS.values())
    confidence = reporting_weight / total_weight if total_weight else 0.0
    score = weighted_sum / reporting_weight if reporting_weight else 0.0

    if reporting_weight == 0:
        verdict = "inconclusive"
    elif score >= _POSITIVE_THRESHOLD:
        verdict = "positive"
    elif score <= _NEGATIVE_THRESHOLD:
        verdict = "negative"
    else:
        verdict = "mixed"

    reported = [leg for leg, stance in legs.items() if _stance_value(stance) is not None]
    summary = (
        f"{symbol}: {verdict} (score {score:+.2f}, confidence {confidence:.0%} "
        f"from {len(reported)} of {len(WEIGHTS)} analysts)."
    )
    if price_start.warning(symbol):
        summary += " " + price_start.warning(symbol)

    risk: risk_read.RiskRead | None = None
    report_progress("risk", "Reading risk and position size against the local index")
    try:
        peers = fundamental.peer_comparison if fundamental else None
        risk = risk_read.analyze(symbol, score, peers.peers_used if peers else ())
        report_progress("risk", "Risk and position size read")
    except Exception as exc:
        errors["risk"] = f"{type(exc).__name__}: {exc}"
        report_progress("risk", "Risk read unavailable")

    evidence: list[str] = []
    if flows is not None:
        try:  # the rank needs the backfill; without it the lines say so
            reference = flow_evidence.issuance_reference()
        except Exception:
            reference = None
        evidence = flow_evidence.evidence_lines(flows, reference)
    if breadth is not None and breadth.regime is not None:
        evidence.append(flow_evidence.breadth_line(breadth))
    if market_move is not None:
        evidence.append(flow_evidence.market_move_line(market_move))

    report_progress("done", f"{verdict.capitalize()} (score {score:+.2f})")

    thesis = thesis_module.build_thesis(
        symbol, fundamental, technical, insider, sentiment, evidence
    )
    if macro_read is not None and macro_read.signal in ("favourable", "neutral"):
        thesis.breaks_if.append(
            f"The macro backdrop turns unfavourable (now {macro_read.signal}); it moves "
            f"every ticker at once."
        )

    return ResearchReport(
        symbol=symbol,
        verdict=verdict,
        score=score,
        confidence=confidence,
        technical=technical,
        fundamental=fundamental,
        sentiment=sentiment,
        insider=insider,
        flows=flows,
        breadth=breadth,
        market_move=market_move,
        past_calls=past_calls,
        errors=errors,
        summary=summary,
        thesis=thesis,
        macro=macro_figures,
        macro_read=macro_read,
        swot=swot_module.build_swot(
            symbol, fundamental, technical, insider, sentiment, evidence
        ),
        backtest=backtest_result,
        monte_carlo=simulation,
        simulated_returns=simulated,
        buy_hold_equity=buy_hold,
        outcomes=outcomes,
        position_backtest=position_backtest,
        other_rules=other_rules,
        risk=risk,
        model_version=MODEL_VERSION,
    )


def _format_money(value: float, code: str = "USD") -> str:
    """Render a currency amount compactly (1.2B rather than 1200000000); n/a when unknown."""
    return currency.money(value, code)


def market_cap_text(metrics: dict, quote: str) -> str:
    """The market cap in its own currency, with dollars alongside when they differ."""
    text = _format_money(metrics["market_cap"], quote)
    usd = metrics.get("market_cap_usd")
    return f"{text} (about {_format_money(usd)})" if usd is not None and quote != "USD" else text


def format_report(report: ResearchReport) -> str:
    """Render a report as readable plain text for terminal output."""
    width = 72
    lines: list[str] = [
        "=" * width,
        f"  RESEARCH REPORT: {report.symbol}",
        "=" * width,
        "",
        f"  VERDICT: {report.verdict.upper()}",
        f"  Score:      {report.score:+.2f}  (-1 bearish .. +1 bullish)",
        f"  Confidence: {report.confidence:.0%}  (share of analysts reporting)",
        f"  Model:      {report.model_version or 'unversioned'}",
        "",
    ]

    # --- Fundamentals -----------------------------------------------------
    if report.fundamental is not None:
        fundamental = report.fundamental
        lines += ["-" * width, f"  FUNDAMENTALS -> {fundamental.signal.upper()}", "-" * width]

        metrics = fundamental.metrics
        eps = metrics.get("trailing_eps")
        forward_eps = metrics.get("forward_eps")
        pe = metrics.get("trailing_pe")
        market_cap = metrics.get("market_cap")

        if eps is not None:
            row = f"  EPS (trailing):   {eps:>10.2f}"
            if forward_eps is not None:
                row += f"   forward: {forward_eps:.2f}"
            lines.append(row)
        if pe is not None:
            lines.append(f"  P/E (trailing):   {pe:>10.2f}")
        if metrics.get("earnings_yield_pct") is not None:
            lines.append(
                f"  Earnings yield:   {metrics['earnings_yield_pct']:>9.2f}%"
            )
        if market_cap is not None:
            lines.append(f"  Market cap:       "
                         f"{market_cap_text(metrics, fundamental.quote_currency):>10}")
        if metrics.get("profit_margin") is not None:
            lines.append(f"  Net margin:       {metrics['profit_margin'] * 100:>9.1f}%")
        if metrics.get("revenue_growth") is not None:
            lines.append(f"  Revenue growth:   {metrics['revenue_growth'] * 100:>9.1f}%")

        lines.append("")
        for reason in fundamental.reasons:
            lines.append(f"    - {reason}")

        # --- Peer comparison ---------------------------------------------
        peers = fundamental.peer_comparison
        if peers is not None and peers.peers_used:
            scope = ("CHOSEN PEER" if peers.is_custom
                     else "SECTOR" if peers.is_sector_fallback else "NICHE")
            lines += [
                "",
                f"  {scope} COMPARISON: {peers.niche} -> {peers.verdict.upper()}",
                f"  Peers: {', '.join(peers.peers_used)}",
                "",
                f"    {'metric':<20} {'this':>10} {'peer med':>10} {'vs peers':>10}",
                f"    {'-' * 20} {'-' * 10} {'-' * 10} {'-' * 10}",
            ]
            for name in sorted(peers.peer_medians):
                own = peers.symbol_metrics.get(name)
                med = peers.peer_medians.get(name)
                if own is None or med is None:
                    continue
                lines.append("    " + fa_analyst.peer_row(peers, name, own, med))
            lines.append(f"    A median of fewer than {fa_analyst.min_peers()} peers is "
                         f"not used in any judgement.")
        elif peers is not None:
            lines += ["", f"  PEER COMPARISON: {peers.notes}"]
        lines.append("")

    # --- Technicals -------------------------------------------------------
    if report.technical is not None:
        technical = report.technical
        lines += ["-" * width, f"  TECHNICALS -> {technical.signal.upper()}", "-" * width]
        for name, value in technical.indicators.items():
            lines.append(f"  {name:<18} {value:>12.2f}")
        lines.append("")
        for reason in technical.reasons:
            lines.append(f"    - {reason}")
        lines.append("")

    # --- Insider ----------------------------------------------------------
    if report.insider is not None:
        insider = report.insider
        lines += ["-" * width, f"  INSIDER ACTIVITY -> {insider.signal.upper()}", "-" * width]
        if insider.signal == "unknown":
            # No rows is not "no trades": show no counts or amounts.
            lines += [f"  Unknown: {insider.notes}", ""]
        else:
            lines += [
                f"  Window:           last {insider.lookback_days} days",
                f"  Open-market buys: {insider.buy_count:>4}   "
                f"{_format_money(insider.buy_value)}",
                f"  Open-market sells:{insider.sell_count:>4}   "
                f"{_format_money(insider.sell_value)}",
                f"  Net flow:         {_format_money(insider.net_value)}",
                f"  Senior leadership: {insider.senior_buy_count} buys, "
                f"{insider.senior_sell_count} sells",
                "",
            ]
        for reason in insider.reasons:
            lines.append(f"    - {reason}")
        trades = insider.open_market_trades
        if trades:
            lines += ["", "  Open-market trades:"]
        for trade in trades:
            when = trade.date.date() if trade.date else "date unknown"
            side = trade.category.removeprefix("open_market_")
            lines.append(f"    {when}  {side:<4} {_format_money(trade.value):>10}  "
                         f"{trade.insider} ({trade.position})")
        lines.append("")

    # --- Flows ------------------------------------------------------------
    if report.flows is not None:
        flows = report.flows
        lines += ["-" * width, f"  MARKET FLOWS -> {flows.signal.upper()}", "-" * width]
        for component in flows.components:
            mark = "n/a" if component.score is None else f"{component.score:+.2f}"
            flag = f"  [{component.flag}]" if component.flag else ""
            lines.append(f"  [{mark:>5}] {component.label}{flag}")
            lines.append(f"        {component.reason}")
        if flows.quarters:
            lines += ["", "  Buybacks by quarter (shown, not scored):"]
            for q in flows.quarters:
                move = "" if q.price_return is None else f"   stock {q.price_return:+.1%}"
                code = flows.report_currency
                lines.append(f"    {q.quarter_end}  bought back "
                             f"{_format_money(q.repurchased, code):>10}"
                             f"  issued {_format_money(q.issued, code):>10}{move}")
        options = flows.options
        if options is not None:
            lines += [
                "",
                f"  Options to {options.expirations[-1]} (shown, not scored):",
                f"    put/call open interest {options.put_call_ratio:.2f} "
                f"({options.put_open_interest:,} puts, {options.call_open_interest:,} calls)",
                "    busiest call strikes: " + ", ".join(
                    f"{k:g} ({v:,})" for k, v in options.top_call_strikes),
                "    busiest put strikes:  " + ", ".join(
                    f"{k:g} ({v:,})" for k, v in options.top_put_strikes),
            ]
            if options.atm_implied_vol == options.atm_implied_vol:  # not NaN
                lines.append(f"    at-the-money implied vol {options.atm_implied_vol:.0%} "
                             f"({options.atm_expiration}) vs {options.realised_vol:.0%} realised")
        elif flows.options_note:
            lines += ["", f"  Options: {flows.options_note}"]
        ownership = []
        if flows.institutions_pct is not None:
            ownership.append(f"institutions {flows.institutions_pct:.0%}")
        if flows.insiders_pct is not None:
            ownership.append(f"insiders {flows.insiders_pct:.0%}")
        if ownership:
            lines += ["", f"  Ownership (shown, not scored): {', '.join(ownership)}"]
        lines += ["", "  Proxies for conditions, not observed positions. Thresholds set by "
                      "judgement, not fitted.", ""]

    # --- Breadth ----------------------------------------------------------
    if report.breadth is not None:
        breadth = report.breadth
        lines += ["-" * width, f"  MARKET BREADTH -> {breadth.signal.upper()}", "-" * width]
        score = "n/a" if breadth.score is None else f"{breadth.score:+.2f}"
        lines.append(f"  Group: {breadth.group}   score {score}")
        for reason in breadth.reasons:
            lines.append(f"    - {reason}")
        lines.append("")

    # --- Market move vs implied ---------------------------------------------
    if report.market_move is not None:
        mm = report.market_move
        lines += ["-" * width, f"  MARKET MOVE VS IMPLIED (VIX/16) -> {mm.tier.upper()}",
                  "-" * width]
        lines.append(f"    - {mm.describe()}")
        if mm.next_day_implied is not None:
            lines.append(f"    - Next-day implied (VIX1D {mm.next_day_vol_prev:.2f}): "
                         f"±{mm.next_day_implied:.2%}, the move was "
                         f"{abs(mm.next_day_multiple):.2f}x that.")
        lines.append(f"    - {mm.recent_text()}")
        if mm.base_text():
            lines.append(f"    - {mm.base_text()}")
        lines += ["", "  Shown, not scored.", ""]

    # --- Position-trading rule ----------------------------------------------
    pb = report.position_backtest
    if pb is not None:
        bt = pb.backtest
        lines += ["-" * width, "  POSITION-TRADING RULE (pullback in an uptrend)", "-" * width]
        if pb.levels is not None:
            for name, ok in pb.levels.conditions_now.items():
                lines.append(f"    [{'x' if ok else ' '}] "
                             f"{position_strategy.CONDITION_TEXT[name]}")
        crossover = "" if report.backtest is None else \
            f", 50/200 crossover {report.backtest.total_return_pct:+.1f}%"
        lines.append(f"  Backtest: {bt.total_return_pct:+.1f}% over {bt.num_trades} trade(s) "
                     f"(win rate {bt.win_rate_pct:.0f}%, max drawdown "
                     f"{bt.max_drawdown_pct:.1f}%); buy & hold "
                     f"{bt.buy_and_hold_return_pct:+.1f}%{crossover}.")
        if pb.stop_in_force is not None:
            lines.append(f"  Open trade: stop in force at {pb.stop_in_force:,.2f}.")
        lines.append("")

    # --- Every rule, the simulation and the odds ------------------------------
    if report.backtest is not None:
        lines += ["-" * width, "  BACKTESTS (50/200 crossover, then the other rules)", "-" * width]
        lines.append(report.backtest.summary())
        for name, rationale, result in report.other_rules:
            lines += ["", f"  {name}: {rationale}",
                      f"    {result.total_return_pct:+.1f}% over {result.num_trades} trade(s), "
                      f"max drawdown {result.max_drawdown_pct:.1f}%, "
                      f"Sharpe {result.sharpe_ratio:.2f}"]
        if report.monte_carlo is not None:
            lines += ["", report.monte_carlo.summary()]
        if report.outcomes is not None:
            lines += ["", report.outcomes.summary()]
        lines.append("")

    # --- Risk and size ------------------------------------------------------
    if report.risk is not None:
        risk = report.risk
        lines += ["-" * width, "  RISK AND SIZE (shown, not scored)", "-" * width]
        lines.append(risk.assessment.summary())
        lines += ["", f"  No holdings are stored, so {risk.benchmark} stands in for the book. "
                      f"Returns since {risk.start}.",
                  f"  Size as % of equity, at conviction {risk.conviction:.0%} (the score when "
                  f"positive) and at full conviction:"]
        for size in risk.sizes:
            lines.append(f"    {size.method:<18} {size.at_score.position_size_pct:>6.2f}%  "
                         f"{size.at_full_conviction.position_size_pct:>6.2f}%")
        if risk.peers:
            lines += ["", "  Correlation with peers: " + ", ".join(
                f"{p.peer} {p.correlation:+.2f}" for p in risk.peers)]
        if risk.peers_unavailable:
            lines.append("  No price history for: " + ", ".join(risk.peers_unavailable))
        lines.append("")

    # --- Past calls -------------------------------------------------------
    if report.past_calls is not None:
        lines += ["-" * width, "  PAST CALLS ON THIS TICKER (vs its local index)", "-" * width]
        if not report.past_calls:
            lines.append("    No earlier run of this ticker is recorded yet.")
        for call in report.past_calls:
            score = "" if call.score != call.score else f" {call.score:+.2f}"
            lines.append(f"  {call.recorded_at[:10]}  {call.verdict.upper()}{score}  "
                         f"(model {call.model_version})  entry "
                         f"{call.entry_date or 'none yet'}")
            for outcome in call.outcomes:
                lines.append(f"      {outcome.label:<3} {track_record.outcome_text(call, outcome)}")
            if call.note:
                lines.append(f"      {call.note}")
        lines += ["", f"  {track_record.DIVIDEND_NOTE} Shown only, never scored.", ""]

    # --- Sentiment --------------------------------------------------------
    if report.sentiment is not None:
        sentiment = report.sentiment
        lines += ["-" * width, f"  SENTIMENT -> {sentiment.signal.upper()}", "-" * width]
        provider = f" via {sentiment.news_provider}" if sentiment.news_provider else ""
        lines += [
            f"  News score:       {sentiment.news_score:>+8.2f} "
            f"({sentiment.news_sample} articles{provider})",
            f"  Reddit score:     {sentiment.reddit_score:>+8.2f} "
            f"({sentiment.reddit_sample} posts)",
        ]

        # Every source that fed the score, so the number can be checked.
        for label, items in (
            ("REDDIT POSTS", sentiment.reddit_posts),
            ("NEWS ARTICLES", sentiment.news_articles),
        ):
            lines += ["", f"  {label} ({len(items)})"]
            if label == "REDDIT POSTS" and sentiment.reddit_query:
                lines.append(f"    search: {sentiment.reddit_query}, past month")
            for item in items:
                age = "" if item.age_days is None else f", {item.age_days:.0f}d ago"
                lines.append(f"    [{item.score:+.2f}] {item.title}")
                lines.append(f"            {item.source}{age}  {item.url}".rstrip())

        detail = sentiment.news_detail
        if detail is not None and detail.article_count:
            volume = detail.volume
            lines += [
                f"  Unweighted:       {detail.unweighted_score:>+8.2f} "
                f"(before recency weighting)",
                f"  Effective sample: {detail.effective_sample:>8.1f} "
                f"(weight-adjusted article count)",
                "",
                f"  COVERAGE VOLUME -> {volume.status.upper()}",
            ]
            if volume.status != "unknown":
                ratio = "inf" if volume.ratio == float("inf") else f"{volume.ratio:.2f}x"
                lines += [
                    f"    last {volume.recent_window_days}d:   "
                    f"{volume.recent_count:>3} articles "
                    f"({volume.recent_per_day:.2f}/day)",
                    f"    baseline:  {volume.baseline_count:>3} articles "
                    f"({volume.baseline_per_day:.2f}/day)",
                    f"    ratio:     {ratio}",
                ]
            if detail.top_positive:
                lines += ["", "    Most positive:"]
                for headline in detail.top_positive:
                    lines.append(f"      + {headline.title[:62]}")
                    if headline.url:
                        lines.append(f"        {headline.url}")
            if detail.top_negative:
                lines += ["", "    Most negative:"]
                for headline in detail.top_negative:
                    lines.append(f"      - {headline.title[:62]}")
                    if headline.url:
                        lines.append(f"        {headline.url}")

        lines.append("")
        for reason in sentiment.reasons:
            lines.append(f"    - {reason}")
        if sentiment.sources_unavailable:
            lines += ["", "    Sources not used:"]
            for entry in sentiment.sources_unavailable:
                name, _, detail = entry.partition(" (")
                reason = detail.rstrip(")").split(".")[0] if detail else "unavailable"
                lines.append(f"      {name}: {reason}")
        lines.append("")

    # --- Macro ------------------------------------------------------------
    if report.macro_read is not None:
        leg = report.macro_read
        area = "euro area" if leg.region == "euro" else "US"
        stated = (f"  {len(leg.rules)} of 4 rules have a figure; inflation is the {area} "
                  f"figure. Thresholds untested.")
        lines += ["-" * width, f"  MACRO -> {leg.signal.upper()}", "-" * width, stated]
        lines += [f"    {name.replace('_', ' '):<12} {value:+d}"
                  for name, value in leg.rules.items()]
        for figure in report.macro or []:
            value = "unknown" if figure["value"] is None else f"{figure['value']:.2f}%"
            note = f"  ({figure['note']})" if figure["note"] else ""
            lines.append(f"    {figure['label']:<36} {value:>8}  {figure['date'] or '-'}{note}")
        lines.append("")

    # --- Thesis -----------------------------------------------------------
    if report.thesis is not None and report.thesis.bull_case:
        thesis = report.thesis
        lines += ["-" * width, "  WHAT MUST BE TRUE", "-" * width]
        lines.append(f"  {thesis.summary}")
        lines.append("")
        for condition in thesis.bull_case:
            mark = {"met": "[x]", "unmet": "[ ]", "unknown": "[?]"}[condition.status]
            lines.append(f"  {mark} {condition.claim}")
            lines.append(f"      {condition.current}")
        if thesis.breaks_if:
            lines += ["", "  BREAKS IF:"]
            for item in thesis.breaks_if:
                lines.append(f"    - {item}")
        if thesis.evidence:
            lines += ["", "  FLOW EVIDENCE (inputs, not verdicts):"]
            for item in thesis.evidence:
                lines.append(f"    - {item}")
        lines.append("")

    # --- SWOT -------------------------------------------------------------
    if report.swot is not None and not report.swot.is_empty:
        lines += ["-" * width, "  SWOT", "-" * width]
        for title, items in (("Strengths", report.swot.strengths),
                             ("Weaknesses", report.swot.weaknesses),
                             ("Opportunities", report.swot.opportunities),
                             ("Threats", report.swot.threats)):
            for item in items:
                lines.append(f"  {title}: {item.text} ({item.metric}: {item.value})")
        lines.append("")

    # --- Errors -----------------------------------------------------------
    if report.errors:
        lines += ["-" * width, "  UNAVAILABLE", "-" * width]
        for leg, message in report.errors.items():
            lines.append(f"    {leg}: {message}")
        lines.append("")

    lines += [
        "=" * width,
        "  Research output only: not financial advice, no orders placed.",
        "  nova-research | Nikolay Gelshtein",
        "=" * width,
    ]
    return "\n".join(lines)
