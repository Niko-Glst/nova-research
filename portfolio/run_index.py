"""The index.html of one run folder, built from its manifest only."""

from __future__ import annotations

from html import escape

from agents import html_report, macro


def _e(value) -> str:
    return escape("" if value is None else str(value))


def _list(title: str, items: list[str]) -> str:
    if not items:
        return ""
    return f"<h2>{_e(title)}</h2><ul>{''.join(f'<li>{_e(i)}</li>' for i in items)}</ul>"


def _rows(manifest: dict) -> str:
    rows = []
    thesis = manifest.get("thesis_check", {})
    for p in manifest.get("valuation", {}).get("positions", []):
        symbol = p["symbol"]
        research = manifest["research"].get(symbol, {})
        name = _e(symbol)
        if research.get("report"):
            name = f'<a href="{_e(research["report"])}">{name}</a>'
        weight = "unknown" if p["weight"] is None else f"{p['weight']:.1%}"
        score = research.get("score")
        check = thesis.get(symbol, {})
        status = check.get("status", "")
        if check.get("fired"):
            status += ": " + "; ".join(check["fired"])
        stored = " | ".join(f"{k.replace('_', ' ')}: {check[k]}"
                            for k in ("catalysts", "proves_it_wrong") if check.get(k))
        current = (research.get("thesis_now") or {}).get("summary")
        rows.append(
            f"<tr><td>{name}<br><small>{_e(p['name'])}</small></td>"
            f"<td>{p['value_eur']:,.0f}</td><td>{weight}</td>"
            f"<td>{p['close']:,.2f} {_e(p['currency'])}<br><small>{_e(p['close_date'])}</small></td>"
            f"<td>{_e(research.get('verdict'))} "
            f"{'' if score is None else f'{score:+.2f}'}</td>"
            f"<td>{_e(status)}<br><small>at entry: {_e(stored or 'nothing stored')}</small>"
            f"<br><small>report now: {_e(current or 'unknown')}</small></td>"
            f"<td><small>{_e(research.get('snapshot', 'not written'))}</small></td></tr>")
    return "".join(rows)


def _rule(value) -> str:
    # A count of 0 or 1 must stay a number, not read as no or yes.
    if isinstance(value, bool):
        return "yes" if value else "NO"
    return str(value)


def _portfolio(summary: dict | None) -> str:
    if not summary:
        return ""
    rows = "".join(
        f"<tr><td>{m['requested']} weeks asked, {m['weeks']} used<br>"
        f"<small>{_e(m['start'])} to {_e(m['end'])}</small></td>"
        f"<td>{m['m2']:+.1%}</td><td>{m['book_return']:+.1%}</td>"
        f"<td>{m['benchmark_return']:+.1%}</td><td>{m['risk_free_return']:+.1%}</td>"
        f"<td>{m['book_volatility']:.2%} / {m['benchmark_volatility']:.2%}</td>"
        f"<td>{m['estimated_weeks']} week(s), at most {m['max_estimated_share']:.1%} "
        "of the value</td></tr>" for m in summary["m2"])
    rules = "".join(f"<li>{_e(k)}: {_e(_rule(v))}</li>" for k, v in summary["rules"].items())
    return (
        "<h2>Portfolio against the hedged world index</h2>"
        "<p>Returns are cumulative over the window; volatility is per week. "
        f"{_e(summary['fx_note'])} <a href=\"weekly.csv\">Weekly values</a>, "
        "<a href=\"correlations.html\">correlations</a>.</p>"
        "<table><thead><tr><th>Window</th><th>M2</th><th>Book</th><th>Index</th>"
        "<th>Risk free</th><th>Volatility book / index</th><th>Estimated</th></tr></thead>"
        f"<tbody>{rows}</tbody></table><h2>Checks on the book</h2><ul>{rules}</ul>")


def _versus(value) -> str:
    return "&ndash;" if value is None else f"{value:.2f}"


def _hidden(tested: dict) -> str:
    names = tested.get("not_shown") or []
    if not names:
        return ""
    return (f"Counted as tried but not shown, since applying it to the past would be "
            f"hindsight: {_e(', '.join(names))}. ")


def _allocation(tested: dict | None, fx_note: str) -> str:
    if not tested:
        return ""
    head = "<h2>Allocation rules, walked forward</h2>"
    if tested["status"] != "tested":
        weeks = tested.get("out_of_sample_weeks")
        extra = "" if weeks is None else f" ({weeks} out-of-sample weeks)"
        return f"{head}<p>{_e(tested['status'])}{extra}. No weight is recommended.</p>"

    def row(name, m, extra):
        return (f"<tr><td>{_e(name)}</td><td>{m['annual_return']:+.1%}</td>"
                f"<td>{m['volatility']:.1%}</td><td>{m['sharpe']:.2f}</td>"
                f"<td>{m['max_drawdown']:.1%}</td>{extra}</tr>")

    rows = "".join(row(
        name, m,
        f"<td>{m['turnover_per_year']:.1f}</td><td>{m['active_sharpe']:.2f}</td>"
        f"<td>{m['deflated_sharpe']:.2f}</td>"
        f"<td>{_versus(m['deflated_sharpe_vs_equal'])}</td><td>{m['p_value']:.2f}</td>")
        for name, m in tested["rules"].items())
    rows += row("100% hedged world index", tested["benchmark"], "<td></td>" * 5)
    if tested["weights"]:
        shown = "".join(
            f"<p>{_e(rule)} passes. Its weights at the rebalance of "
            f"{_e(tested['rebalanced'])}: "
            + ", ".join(f"{_e(s)} {w:.0%}" for s, w in sorted(
                weights.items(), key=lambda item: -item[1]) if w >= 0.005)
            + "</p>" for rule, weights in tested["weights"].items())
    else:
        shown = "<p><strong>No rule passes the test: no weight is recommended.</strong></p>"
    late = {s: d for s, d in tested["entered"].items() if d > tested["start"]}
    return (
        f"{head}<p>{tested['out_of_sample_weeks']} out-of-sample weeks, {_e(tested['start'])} "
        f"to {_e(tested['end'])}, {tested['negative_rate_weeks']} of them with a negative ECB "
        f"rate (this moves the Sharpe ratios). {tested['trials']} variants tried; with so few, "
        "alike ones, the deflation is weak. "
        f"{_hidden(tested)} The holdings tested are the ones held today, "
        f"chosen with hindsight. {_e(fx_note)}</p>"
        "<table><thead><tr><th>Rule</th><th>Return a year</th><th>Volatility</th>"
        "<th>Sharpe</th><th>Worst fall</th><th>Turnover a year</th><th>Sharpe above index</th>"
        "<th>Deflated Sharpe vs index</th><th>Deflated Sharpe vs equal weight</th>"
        f"<th>p (Sharpe difference)</th></tr></thead><tbody>{rows}"
        "</tbody></table>"
        f"{shown}<p>A weight is shown only if a rule passes both deflated Sharpe ratios; "
        "beating the index alone mostly reflects the hindsight in the list. Joined later: "
        f"{_e(', '.join(f'{s} {d}' for s, d in sorted(late.items())) or 'none')}. "
        '<a href="allocation.csv">Weekly returns</a>.</p>')


def _factors(result: dict | None) -> str:
    if not result:
        return ""
    head = "<h2>Factor decomposition (developed markets, USD)</h2>"
    if result["status"] != "ok":
        return f"{head}<p>{_e(result['status'])}</p>"

    def row(name, r):
        if r["status"] != "ok":
            return (f"<tr><td>{_e(name)}</td><td colspan=\"9\">{_e(r['status'])} "
                    f"({r.get('weeks', 0)} weeks)</td></tr>")
        betas = "".join(f"<td>{b['value']:+.2f}<br><small>p {b['p']:.3f}</small></td>"
                        for b in r["betas"].values())
        alpha = r["alpha"]
        shown = (f"{alpha['times_52']:+.1%} &plusmn; {alpha['standard_error_times_52']:.1%}"
                 f"<br><small>p {alpha['p']:.3f}</small>")
        short = " <small>(below the 52-week minimum)</small>" if r.get("below_minimum") else ""
        period = f"<br><small>{_e(r.get('start'))} to {_e(r.get('end'))}</small>"
        return (f"<tr><td>{_e(name)}</td><td>{r['weeks']}{short}{period}</td><td>{shown}</td>"
                f"{betas}<td>{r['adjusted_r_squared']:.2f} ({r['r_squared']:.2f})</td></tr>")

    rows = row("book (actual)", result["book"])
    rows += row("book without estimated weeks", result["book_without_estimates"])
    rows += "".join(row(s + (" (ETF)" if r.get("type") == "etf" else ""), r)
                    for s, r in result["holdings"].items())
    level = result["bonferroni_alpha"]
    bar = "" if level is None else (
        f" {result['holdings_tested']} holding alphas were tested: only a p below "
        f"{level:.4f} counts (Bonferroni).")
    return (
        f"{head}<p>Weekly returns, factors through {_e(result['factors_through'])}; "
        f"{result['book_weeks_after_factor_data']} later week(s) of the book are not in it. "
        f"The book has {result['book_estimated_weeks']} estimated week(s) in the window. "
        f"Weeks dropped for missing factor values: {result['weeks_dropped_missing']}.{bar} "
        " A rate missing on a holiday is carried for at most 7 days."
        " The book's EUR values use Yahoo exchange rates and are converted to USD with FRED's, "
        "which leaves a small error. European listings close before US ones. The risk-free rate "
        "here is French's US T-bill, not the ECB rate of M2.</p>"
        "<p>The &plusmn; is one standard error of the alpha a year: an alpha smaller than "
        "about twice it cannot be told from zero, and an effect needs about 2.8 times it to be "
        "found four times in five. The alpha of a sector or country ETF is a bet on that sector "
        "or country that these six factors do not capture, not skill in picking it.</p>"
        "<table><thead><tr><th>Subject</th><th>Weeks</th>"
        "<th>Alpha a year (x52) &plusmn; s.e.</th><th>Market</th><th>Size (small - big)</th>"
        "<th>Value (value - growth)</th><th>Profitability (robust - weak)</th>"
        "<th>Investment (careful - aggressive)</th><th>Momentum</th><th>Adj. R2 (R2)</th></tr></thead>"
        f"<tbody>{rows}</tbody></table><p><a href=\"factors.csv\">All figures</a>.</p>")


def _forward(result: dict | None) -> str:
    if not result:
        return ""
    head = "<h2>Today's weights, followed forward</h2>"
    if "frozen_close" not in result:
        return f"{head}<p>{_e(result['status'])}</p>"
    notes = []
    if result.get("book_changed"):
        notes.append("The book has changed since the weights were frozen.")
    if result.get("missing"):
        notes.append(f"No price for {', '.join(result['missing'])}: the return covers "
                     f"{result['covered_weight']:.0%} of the weight, renormalised.")
    if result["status"] == "ok":
        body = (f"From the close of {result['frozen_close']} to that of {result['end']}: "
                f"{result['weights_return']:+.1%}, against {result['benchmark_return']:+.1%} "
                f"for {result['benchmark']} (EUR-hedged; the weights are not).")
    else:
        body = f"Frozen on the close of {result['frozen_close']}: {result['status']}."
    return (f"{head}<p>{_e(body)} Bought once and held: no trades, cash or costs. "
            f"{_e(' '.join(notes))}</p>")


def _allocation_of(manifest: dict) -> str:
    figures = manifest.get("portfolio") or {}
    return _allocation(figures.get("allocation"), figures.get("fx_note", ""))


def _macro(figures: list | None) -> str:
    if not figures:
        return ""
    return "<h2>Macro backdrop</h2>" + macro.table_html(figures)


def render_index(manifest: dict) -> str:
    valuation = manifest.get("valuation")
    if manifest["errors"]:
        state = "Stopped: see the errors below."
    elif manifest["dry_run"]:
        state = "Dry run: no report or snapshot was written."
    else:
        state = "Complete." if manifest["complete"] else "Not complete."
        if manifest.get("portfolio_only"):
            state += " Portfolio figures only: no research was run."
    table = ""
    if valuation:
        table = (f"<p>Value including cash: EUR {valuation['total_eur']:,.0f} "
                 f"(cash EUR {valuation['cash_eur']:,.2f}), book as of "
                 f"{_e(manifest['book_as_of'])}.</p>"
                 "<table><thead><tr><th>Holding</th><th>Value EUR</th><th>Weight</th>"
                 "<th>Last close</th><th>Model verdict</th><th>Thesis check</th>"
                 f"<th>Snapshot</th></tr></thead><tbody>{_rows(manifest)}</tbody></table>")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Run {_e(manifest['run_date'])}</title><style>{html_report._STYLE}</style>"
        f"</head><body><main><h1>Run {_e(manifest['run_date'])}</h1><p>{_e(state)} "
        f"Model {_e(manifest['model_version'])}. Research output, not financial advice.</p>"
        f"{_list('Errors', manifest['errors'])}{_portfolio(manifest.get('portfolio'))}"
        f"{_allocation_of(manifest)}"
        f"{_factors((manifest.get('portfolio') or {}).get('factors'))}"
        f"{_forward((manifest.get('portfolio') or {}).get('forward'))}"
        f"{_macro(manifest.get('macro'))}{table}"
        f"{_list('Warnings', manifest['warnings'])}</main></body></html>")
