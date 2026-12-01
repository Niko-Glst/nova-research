"""HTML rendering of a research report.

Produces a single self-contained file: no external stylesheets, no CDN scripts,
no network calls at view time. Charts are inline SVG generated here rather than
by a charting library, which keeps the output readable offline and avoids
shipping a dependency for what amounts to a handful of bars.

The peer chart is the centrepiece. A table of ratios is hard to scan; the same
numbers as bars against a centre line make "expensive on every multiple, better
on every margin" visible at a glance, which is the actual finding.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from agents import breadth_analyst, currency, implied_move, macro, position_strategy, track_record
from agents.charts import (
    PeerBar,
    breadth_ratio_chart,
    equity_curve_chart,
    implied_move_chart,
    monte_carlo_histogram,
    outcome_fan_chart,
    peer_metric_chart,
    probability_ladder_chart,
)
from agents.fa_analyst import _PERCENT_METRICS
from agents.research_report import WEIGHTS, ResearchReport, market_cap_text

# Metric display names, so the page does not show raw snake_case keys.
_METRIC_LABELS = {
    "trailing_pe": "P/E (trailing)",
    "forward_pe": "P/E (forward)",
    "price_to_book": "Price / book",
    "price_to_sales": "Price / sales",
    "peg_ratio": "PEG ratio",
    "profit_margin": "Net margin",
    "operating_margin": "Operating margin",
    "revenue_growth": "Revenue growth",
    "earnings_growth": "Earnings growth",
    "return_on_equity": "Return on equity",
}

# Metrics where being below the peer median is the favourable reading.
_LOWER_IS_BETTER = {
    "trailing_pe", "forward_pe", "price_to_book", "price_to_sales", "peg_ratio",
}

_VERDICT_TONE = {
    "positive": "good",
    "negative": "bad",
    "mixed": "warn",
    "inconclusive": "muted",
}

_SIGNAL_TONE = {
    "bullish": "good", "undervalued": "good", "favourable": "good",
    "bearish": "bad", "overvalued": "bad", "unfavourable": "bad",
    "neutral": "warn", "fair": "warn",
    "unknown": "muted",
}


# Terms a reader may not know, linked to a definition on first use in a
# section. Kept to genuine jargon: linking "revenue" would be noise, while
# "Sortino ratio" and "expected shortfall" are worth one click.
_GLOSSARY = {
    "Sharpe": "https://www.investopedia.com/terms/s/sharperatio.asp",
    "Sortino": "https://www.investopedia.com/terms/s/sortinoratio.asp",
    "max drawdown": "https://www.investopedia.com/terms/m/maximum-drawdown-mdd.asp",
    "drawdown": "https://www.investopedia.com/terms/d/drawdown.asp",
    "Monte Carlo": "https://www.investopedia.com/terms/m/montecarlosimulation.asp",
    "block bootstrap": "https://www.investopedia.com/terms/b/bootstrapping.asp",
    "expected shortfall": "https://www.investopedia.com/terms/c/conditional_value_at_risk.asp",
    "CVaR": "https://www.investopedia.com/terms/c/conditional_value_at_risk.asp",
    "percentile": "https://www.investopedia.com/terms/p/percentile.asp",
    "realised volatility": "https://www.investopedia.com/terms/v/volatility.asp",
    "volatility": "https://www.investopedia.com/terms/v/volatility.asp",
    "buy-and-hold": "https://www.investopedia.com/terms/b/buyandhold.asp",
    "basis point": "https://www.investopedia.com/terms/b/basispoint.asp",
    "forward P/E": "https://www.investopedia.com/terms/f/forwardpe.asp",
    "P/E": "https://www.investopedia.com/terms/p/price-earningsratio.asp",
    "PEG ratio": "https://www.investopedia.com/terms/p/pegratio.asp",
    "EPS": "https://www.investopedia.com/terms/e/eps.asp",
    "free cash flow": "https://www.investopedia.com/terms/f/freecashflow.asp",
    "return on equity": "https://www.investopedia.com/terms/r/returnonequity.asp",
    "Form 4": "https://www.investopedia.com/terms/f/form4.asp",
    "10b5-1": "https://www.investopedia.com/terms/r/rule-10b5-1.asp",
    "Donchian": "https://www.investopedia.com/terms/d/donchianchannels.asp",
    "RSI": "https://www.investopedia.com/terms/r/rsi.asp",
    "MACD": "https://www.investopedia.com/terms/m/macd.asp",
    "moving average": "https://www.investopedia.com/terms/m/movingaverage.asp",
}


def _term(name: str, label: str | None = None) -> str:
    """Render a jargon term as a link to its definition."""
    url = _GLOSSARY.get(name)
    shown = _esc(label or name)
    if url is None:
        return shown
    return (
        f'<a class="term" href="{url}" target="_blank" rel="noopener noreferrer">'
        f"{shown}</a>"
    )


@dataclass(frozen=True)
class _Bar:
    label: str
    ratio: float
    favourable: bool
    own: float
    median: float
    peers: int = 0
    judged: bool = True  # enough peers to call it favourable or not


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _tone(mapping: dict[str, str], key: str | None) -> str:
    return mapping.get((key or "").lower(), "muted")


def _peer_bars(report: ResearchReport) -> list[_Bar]:
    """Build the peer comparison bars, ordered so valuation metrics lead."""
    fundamental = report.fundamental
    if fundamental is None or fundamental.peer_comparison is None:
        return []

    peers = fundamental.peer_comparison
    bars: list[_Bar] = []

    for metric, ratio in peers.relative.items():
        own = peers.symbol_metrics.get(metric)
        median = peers.peer_medians.get(metric)
        if own is None or median is None:
            continue
        # "Favourable" differs per metric: cheap is good for a multiple, high is
        # good for a margin.
        favourable = ratio < 1.0 if metric in _LOWER_IS_BETTER else ratio > 1.0
        bars.append(
            _Bar(
                label=_METRIC_LABELS.get(metric, metric.replace("_", " ")),
                peers=peers.count(metric),
                judged=peers.judged(metric) is not None,
                ratio=ratio,
                favourable=favourable,
                own=own,
                median=median,
            )
        )

    # Valuation multiples first, then quality metrics; alphabetical within each.
    bars.sort(key=lambda b: (b.label not in
                             {_METRIC_LABELS[m] for m in _LOWER_IS_BETTER}, b.label))
    return bars


def _peer_chart_svg(bars: list[_Bar]) -> str:
    """Render peer ratios as a diverging bar chart around a 1.0x centre line."""
    if not bars:
        return ""

    row_height = 34
    label_width = 150
    chart_width = 420
    height = len(bars) * row_height + 46
    centre = label_width + chart_width / 2

    # Clamp the drawn ratio: one 16x outlier would flatten every other bar.
    max_deviation = 2.5
    half = chart_width / 2

    parts = [
        f'<svg viewBox="0 0 {label_width + chart_width + 70} {height}" '
        f'role="img" aria-label="Peer comparison: each metric relative to the peer median" '
        f'class="peer-chart">',
        # Centre line and its label.
        f'<line x1="{centre}" y1="18" x2="{centre}" y2="{height - 22}" '
        f'class="axis"/>',
        f'<text x="{centre}" y="12" class="axis-label" text-anchor="middle">'
        f'peer median (1.0x)</text>',
    ]

    for index, bar in enumerate(bars):
        y = 26 + index * row_height
        # Log-ish compression so both 0.1x and 16x stay on the canvas.
        deviation = max(-max_deviation, min(max_deviation, bar.ratio - 1.0))
        width = abs(deviation) / max_deviation * half
        x = centre if deviation >= 0 else centre - width
        tone = ("good" if bar.favourable else "bad") if bar.judged else "unjudged"
        clipped = abs(bar.ratio - 1.0) > max_deviation

        parts.append(
            f'<text x="{label_width - 10}" y="{y + 15}" class="bar-label" '
            f'text-anchor="end">{_esc(bar.label)} (n={bar.peers})</text>'
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{y + 4}" width="{max(width, 1.5):.1f}" height="16" '
            f'class="bar {tone}" rx="2"/>'
        )
        marker = "&#8250;" if clipped else ""
        parts.append(
            f'<text x="{label_width + chart_width + 8}" y="{y + 16}" '
            f'class="bar-value {tone}">{bar.ratio:.2f}x{marker}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _score_gauge_svg(score: float) -> str:
    """A single bar showing where the score sits between -1 and +1."""
    width, height = 320, 44
    centre = width / 2
    clamped = max(-1.0, min(1.0, score))
    bar_width = abs(clamped) * (width / 2 - 10)
    x = centre if clamped >= 0 else centre - bar_width
    tone = "good" if clamped > 0.25 else "bad" if clamped < -0.25 else "warn"

    return (
        f'<svg viewBox="0 0 {width} {height}" class="gauge" role="img" '
        f'aria-label="Score {score:+.2f} on a scale from -1 to +1">'
        f'<line x1="10" y1="{height - 12}" x2="{width - 10}" y2="{height - 12}" class="axis"/>'
        f'<line x1="{centre}" y1="6" x2="{centre}" y2="{height - 8}" class="axis"/>'
        f'<rect x="{x:.1f}" y="10" width="{max(bar_width, 2):.1f}" height="14" '
        f'class="bar {tone}" rx="2"/>'
        f'<text x="10" y="{height - 1}" class="axis-label">-1 bearish</text>'
        f'<text x="{width - 10}" y="{height - 1}" class="axis-label" '
        f'text-anchor="end">+1 bullish</text>'
        f"</svg>"
    )


def _analyst_rows(report: ResearchReport) -> str:
    """One row per analyst: stance, weight, and whether it counted."""
    from agents.research_report import WEIGHTS, _stance_value

    legs = [
        ("Fundamental", report.fundamental.signal if report.fundamental else None, "fundamental"),
        ("Technical", report.technical.signal if report.technical else None, "technical"),
        ("Insider", report.insider.signal if report.insider else None, "insider"),
        ("Sentiment", report.sentiment.signal if report.sentiment else None, "sentiment"),
        ("Flows", report.flows.signal if report.flows else None, "flows"),
        ("Breadth", report.breadth.signal if report.breadth else None, "breadth"),
        ("Macro", report.macro_read.signal if report.macro_read else None, "macro"),
    ]

    rows = []
    for name, signal, key in legs:
        counted = _stance_value(signal) is not None
        tone = _tone(_SIGNAL_TONE, signal)
        label = (signal or "unavailable").upper()
        note = "counted" if counted else "excluded from score"
        rows.append(
            f"<tr><td>{_esc(name)}</td>"
            f'<td><span class="pill {tone}">{_esc(label)}</span></td>'
            f"<td class=\"num\">{WEIGHTS[key]:.1f}</td>"
            f'<td class="muted-text">{note}</td></tr>'
        )
    return "".join(rows)


def _thesis_section(report: ResearchReport) -> str:
    thesis = report.thesis
    if thesis is None or not thesis.bull_case:
        return ""

    items = []
    for condition in thesis.bull_case:
        tone = {"met": "good", "unmet": "bad", "unknown": "muted"}[condition.status]
        mark = {"met": "&#10003;", "unmet": "&#10007;", "unknown": "?"}[condition.status]
        items.append(
            f'<li class="condition {tone}">'
            f'<span class="mark">{mark}</span>'
            f"<div><strong>{_esc(condition.claim)}</strong>"
            f'<div class="muted-text">{_esc(condition.current)}</div></div></li>'
        )

    breaks = "".join(f"<li>{_esc(item)}</li>" for item in thesis.breaks_if)
    breaks_block = (
        f'<h3>What would break it</h3><ul class="breaks">{breaks}</ul>' if breaks else ""
    )

    return f"""
    <section class="card">
      <h2>Investment thesis</h2>
      <p class="lede">{_esc(thesis.summary)}</p>
      <p class="muted-text">Stance: <strong>{_esc(thesis.stance)}</strong>.
         {thesis.conditions_met} of {thesis.conditions_total} measurable conditions met.</p>
      <h3>What must be true</h3>
      <ul class="conditions">{"".join(items)}</ul>
      {breaks_block}
      {_evidence_list(thesis.evidence)}
    </section>"""


def _evidence_list(lines: list[str]) -> str:
    if not lines:
        return ""
    items = "".join(f"<li>{_esc(line)}</li>" for line in lines)
    return (f'<h3>Flow evidence <span class="pill muted">inputs, not verdicts</span></h3>'
            f'<ul class="reasons">{items}</ul>')


def _swot_section(report: ResearchReport) -> str:
    swot = report.swot
    if swot is None or swot.is_empty:
        return ""

    def quadrant(title: str, items, tone: str) -> str:
        if not items:
            body = '<p class="muted-text">Nothing flagged from the available figures.</p>'
        else:
            body = "".join(
                f"<li><span>{_esc(i.text)}</span>"
                f'<span class="metric-chip">{_esc(i.metric)}: '
                f"<strong>{_esc(i.value)}</strong></span></li>"
                for i in items
            )
            body = f"<ul>{body}</ul>"
        return f'<div class="quadrant {tone}"><h3>{title}</h3>{body}</div>'

    return f"""
    <section class="card">
      <h2>SWOT</h2>
      <p class="muted-text">Each entry is generated from a threshold on a
         measured figure and states that figure.</p>
      <div class="swot">
        {quadrant("Strengths", swot.strengths, "good")}
        {quadrant("Weaknesses", swot.weaknesses, "bad")}
        {quadrant("Opportunities", swot.opportunities, "good")}
        {quadrant("Threats", swot.threats, "bad")}
      </div>
      {_evidence_list(swot.evidence)}
    </section>"""


def _peer_section(report: ResearchReport) -> str:
    fundamental = report.fundamental
    if fundamental is None or fundamental.peer_comparison is None:
        return ""

    peers = fundamental.peer_comparison
    if not peers.peers_used:
        return (
            f'<section class="card"><h2>Peer comparison</h2>'
            f'<p class="muted-text">{_esc(peers.notes)}</p></section>'
        )

    bars = _peer_bars(report)
    rows = "".join(
        f"<tr><td>{_esc(bar.label)} (n={bar.peers})</td>"
        f'<td class="num">{bar.own:.2f}</td>'
        f'<td class="num">{bar.median:.2f}</td>'
        f'<td class="num {("good" if bar.favourable else "bad") if bar.judged else ""}">'
        f'{bar.ratio:.2f}x</td></tr>'
        for bar in bars
    )
    # No ratio between values that are not both positive: show the two values.
    for name, med in sorted(peers.peer_medians.items()):
        own = peers.symbol_metrics.get(name)
        if own is None or name in peers.relative:
            continue
        shape = ".1%" if name in _PERCENT_METRICS else ".2f"
        label = _METRIC_LABELS.get(name, name.replace("_", " "))
        rows += (f"<tr><td>{_esc(label)} (n={peers.count(name)})</td>"
                 f'<td class="num">{own:{shape}}</td><td class="num">{med:{shape}}</td>'
                 f'<td class="num">&ndash;</td></tr>')

    scope = "chosen" if peers.is_custom else "sector" if peers.is_sector_fallback else "niche"
    if peers.index_reference:
        scope = "reference"
    fallback_note = (
        '<p class="warn-note">No niche-level peer group is declared for this '
        "industry, so this is a broader sector comparison.</p>"
        if peers.is_sector_fallback
        else ""
    )

    return f"""
    <section class="card">
      <h2>Peer comparison: {_esc(peers.niche)}</h2>
      <p class="muted-text">{len(peers.peers_used)} {scope} peers:
         {_esc(", ".join(peers.peers_used))}. Each bar is this company's value
         divided by the peer median; n is how many peers that median rests on.
         Grey bars rest on too few to judge. Green marks the favourable direction, which
         inverts by metric type: lower is favourable for a valuation multiple,
         higher for a margin. Negative multiples are excluded from both sides. A value that is not
         positive gets no ratio; both values are shown instead.</p>
      {fallback_note}
      {_peer_chart_svg(bars)}
      <table>
        <thead><tr><th>Metric</th><th class="num">This</th>
        <th class="num">Peer median</th><th class="num">Relative</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </section>"""


def _fund_section(report: ResearchReport) -> str:
    """What is in a fund. Shown, not scored."""
    fundamental = report.fundamental
    profile = getattr(fundamental, "fund_profile", None)
    if profile is None:
        return ""
    holdings = "".join(
        f"<tr><td>{_esc(code)}</td><td>{_esc(name)}</td><td class=\"num\">{share:.1%}</td></tr>"
        for code, name, share in profile.top_holdings)
    sectors = "".join(
        f"<tr><td>{_esc(name.replace('_', ' '))}</td><td class=\"num\">{share:.1%}</td></tr>"
        for name, share in profile.sectors)
    cash = ""
    if profile.price_to_cashflow and profile.reference_cashflow:
        cash = (f"<p>Price / cash flow (not judged): {profile.price_to_cashflow:.1f} against "
                f"{profile.reference_cashflow:.1f} for the world index funds.</p>")
    return (
        '<section class="card"><h2>What is in the fund</h2>'
        '<p class="muted-text">The valuation above is of the shares in the fund. A fund of one '
        "sector or country measured against the world mostly shows what it holds: that is not "
        "by itself a sign it is cheap or dear.</p>" + cash
        + (f"<table><thead><tr><th>Holding</th><th>Name</th><th class=\"num\">Share</th></tr>"
           f"</thead><tbody>{holdings}</tbody></table>" if holdings else "<p>Holdings unknown.</p>")
        + (f"<table><thead><tr><th>Sector</th><th class=\"num\">Share</th></tr></thead>"
           f"<tbody>{sectors}</tbody></table>" if sectors else "<p>Sectors unknown.</p>")
        + "</section>")


def _macro_section(report: ResearchReport) -> str:
    if not report.macro:
        return ""
    return ('<section class="card"><h2>Macro backdrop</h2><p class="muted-text">'
            f"{_esc(_macro_line(report.macro_read))}</p>" + macro.table_html(report.macro)
            + "</section>")


def _macro_line(read) -> str:
    if read is None:
        return "The macro leg is unavailable."
    rules = ", ".join(f"{name.replace('_', ' ')} {value:+d}"
                      for name, value in read.rules.items()) or "no figures"
    area = "euro area" if read.region == "euro" else "US"
    return (f"Scored as {read.signal} from {len(read.rules)} of 4 rules ({rules}); inflation "
            f"is the {area} figure. The thresholds are untested and move every ticker alike.")


def _fundamentals_section(report: ResearchReport) -> str:
    fundamental = report.fundamental
    if fundamental is None:
        return ""

    metrics = fundamental.metrics
    display = [
        ("EPS (trailing)", "trailing_eps", "{:.2f}"),
        ("EPS (forward)", "forward_eps", "{:.2f}"),
        ("P/E (trailing)", "trailing_pe", "{:.1f}"),
        ("P/E (forward)", "forward_pe", "{:.1f}"),
        ("Earnings yield", "earnings_yield_pct", "{:.2f}%"),
        ("Net margin", "profit_margin", "{:.1%}"),
        ("Operating margin", "operating_margin", "{:.1%}"),
        ("Revenue growth", "revenue_growth", "{:.1%}"),
        ("Return on equity", "return_on_equity", "{:.1%}"),
        ("Debt / equity", "debt_to_equity", "{:.0f}%"),
        ("FCF yield", "fcf_yield_pct", "{:.2f}%"),
    ]

    cells = []
    for label, key, fmt in display:
        value = metrics.get(key)
        if value is None:
            continue
        cells.append(
            f'<div class="stat"><span class="stat-label">{_esc(label)}</span>'
            f'<span class="stat-value">{fmt.format(value)}</span></div>'
        )

    if metrics.get("market_cap"):
        cells.insert(
            0,
            f'<div class="stat"><span class="stat-label">Market cap</span>'
            f'<span class="stat-value">'
            f"{_esc(market_cap_text(metrics, fundamental.quote_currency))}</span></div>",
        )

    reasons = "".join(f"<li>{_esc(r)}</li>" for r in fundamental.reasons)
    tone = _tone(_SIGNAL_TONE, fundamental.signal)

    return f"""
    <section class="card">
      <h2>Fundamentals <span class="pill {tone}">{_esc(fundamental.signal.upper())}</span></h2>
      <div class="stats">{"".join(cells)}</div>
      <ul class="reasons">{reasons}</ul>
    </section>"""


def _technical_section(report: ResearchReport) -> str:
    technical = report.technical
    if technical is None:
        return ""

    cells = "".join(
        f'<div class="stat"><span class="stat-label">{_esc(name)}</span>'
        f'<span class="stat-value">{value:,.2f}</span></div>'
        for name, value in technical.indicators.items()
    )
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in technical.reasons)
    tone = _tone(_SIGNAL_TONE, technical.signal)

    return f"""
    <section class="card">
      <h2>Technicals <span class="pill {tone}">{_esc(technical.signal.upper())}</span></h2>
      <div class="stats">{cells}</div>
      <ul class="reasons">{reasons}</ul>
    </section>"""


def _flows_section(report: ResearchReport) -> str:
    flows = report.flows
    if flows is None:
        return ""
    tone = _tone(_SIGNAL_TONE, flows.signal)
    parts = "".join(
        f"<tr><td>{_esc(c.label)}</td><td class=\"num\">"
        f"{'n/a' if c.score is None else f'{c.score:+.2f}'}"
        f"{f' <span class=muted-text>({_esc(c.flag)})</span>' if c.flag else ''}</td>"
        f"<td>{_esc(c.reason)}</td></tr>"
        for c in flows.components
    )
    quarters = ""
    if flows.quarters:
        def millions(value: float) -> str:
            sign = currency.prefix(flows.report_currency)
            return "n/a" if value != value else f"{sign}{value / 1e6:,.0f}M"

        rows = "".join(
            f"<tr><td>{_esc(q.quarter_end)}</td><td class=\"num\">{millions(q.repurchased)}</td>"
            f"<td class=\"num\">{millions(q.issued)}</td><td class=\"num\">"
            f"{'' if q.price_return is None else f'{q.price_return:+.1%}'}</td></tr>"
            for q in flows.quarters
        )
        quarters = (
            "<h3>Buybacks by quarter (shown, not scored)</h3><table><thead><tr>"
            "<th>Quarter</th><th class=\"num\">Bought back</th><th class=\"num\">Issued</th>"
            f"<th class=\"num\">Stock that quarter</th></tr></thead><tbody>{rows}</tbody></table>"
        )
    options = flows.options
    if options is not None:
        def strikes(items) -> str:
            return ", ".join(f"{k:g} ({v:,})" for k, v in items) or "none"

        iv = (f"<li>At-the-money implied volatility {options.atm_implied_vol:.0%} "
              f"({_esc(options.atm_expiration)}) against {options.realised_vol:.0%} realised "
              f"over the last month.</li>" if options.atm_implied_vol == options.atm_implied_vol
              else "")
        options_html = (
            f"<h3>Options to {_esc(options.expirations[-1])} (shown, not scored)</h3>"
            f"<ul class=\"reasons\"><li>Put/call open interest {options.put_call_ratio:.2f} "
            f"({options.put_open_interest:,} puts, {options.call_open_interest:,} calls).</li>"
            f"<li>Busiest call strikes: {_esc(strikes(options.top_call_strikes))}.</li>"
            f"<li>Busiest put strikes: {_esc(strikes(options.top_put_strikes))}.</li>{iv}</ul>"
        )
    else:
        options_html = (f"<p class=\"muted-text\">Options: {_esc(flows.options_note)}</p>"
                        if flows.options_note else "")
    ownership = ", ".join(
        part for part in (
            f"institutions {flows.institutions_pct:.0%}" if flows.institutions_pct is not None
            else "",
            f"insiders {flows.insiders_pct:.0%}" if flows.insiders_pct is not None else "",
        ) if part
    )
    return f"""
    <section class="card">
      <h2>Market flows <span class="pill {tone}">{_esc(flows.signal.upper())}</span></h2>
      <p class="muted-text">Who is likely to be buying or selling: corporate buybacks and the
      conditions under which trend-following and volatility-targeting funds add or cut
      exposure. These are proxies for conditions, not observed positions; thresholds were set
      by judgement, not fitted.</p>
      <table><thead><tr><th>Part</th><th class="num">Score</th><th>Reading</th></tr></thead>
      <tbody>{parts}</tbody></table>
      {quarters}
      {options_html}
      {f'<p class="muted-text">Ownership (shown, not scored): {_esc(ownership)}.</p>'
       if ownership else ''}
    </section>"""


def _breadth_section(report: ResearchReport) -> str:
    breadth = report.breadth
    if breadth is None:
        return ""
    tone = _tone(_SIGNAL_TONE, breadth.signal)
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in breadth.reasons)
    regime = breadth.regime
    stats = ""
    if regime is not None:
        stats = "".join(
            f'<div class="stat"><span class="stat-label">{_esc(label)}</span>'
            f'<span class="stat-value">{_esc(value)}</span></div>'
            for label, value in (
                ("RSP/SPY", f"{regime.ratio:.4f}"),
                ("Position in 1-year range", f"{regime.position:.0%}"),
                ("Regime", f"{regime.regime:+.0f} ({regime.state.replace('_', ' ')})"),
                (breadth_analyst.TREND_LABEL, f"{regime.trend_change:+.1%}"),
                ("Stock group", breadth.group),
            ))
    chart = ""
    if regime is not None and len(breadth.history) > breadth_analyst.TREND_DAYS:
        _, fitted = breadth_analyst.trend_line(breadth.history)
        trend = dict(zip(breadth.history.index[-len(fitted):], fitted))
        chart = breadth_ratio_chart(breadth.history, regime.low, regime.high,
                                    breadth_analyst.ZONE, breadth_analyst.TURN_MA, trend,
                                    breadth_analyst.CHART_VIEWS, breadth_analyst.TREND_LABEL)
    return f"""
    <section class="card">
      <h2>Market breadth <span class="pill {tone}">{_esc(breadth.signal.upper())}</span></h2>
      <p class="muted-text">Equal-weight over cap-weight S&amp;P 500: rising means the average
      stock outruns the mega caps (broadening), falling means narrowing. A reading of
      conditions, weight {WEIGHTS["breadth"]:g} (its backtest found no significant edge);
      in a zone without a turn it makes no call and is left out.</p>
      <div class="stats">{stats}</div>
      {chart}
      <ul class="reasons">{reasons}</ul>
    </section>"""


def _market_move_section(report: ResearchReport) -> str:
    mm = report.market_move
    if mm is None:
        return ""
    if mm.tier == implied_move.BEYOND:
        tone = "bad" if mm.assumptions_changed else "good"
    else:
        tone = {implied_move.NOTABLE: "warn"}.get(mm.tier, "muted")
    label = ("assumptions may have changed" if mm.assumptions_changed
             else f"{mm.tier} {'(so far today)' if mm.partial else ''}".strip())
    cells = [
        (f"S&P 500 {'so far ' if mm.partial else ''}{mm.session:%d %b}", f"{mm.move:+.2%}"),
        (f"Implied (VIX {mm.vol_prev:.2f} / {implied_move.DIVISOR:.2f})",
         f"±{mm.implied:.2%}"),
        ("Move / implied", f"{abs(mm.multiple):.2f}x"),
    ]
    if mm.next_day_implied is not None:
        cells.append((f"Next-day implied (VIX1D {mm.next_day_vol_prev:.2f})",
                      f"±{mm.next_day_implied:.2%}"))
    cells.append((f"Drops beyond {implied_move.NOTABLE_MAX:g}x, last {len(mm.recent)} sessions",
                  str(len(mm.recent_beyond_drops))))
    stats = "".join(f'<div class="stat"><span class="stat-label">{_esc(k)}</span>'
                    f'<span class="stat-value">{_esc(v)}</span></div>' for k, v in cells)
    notes = [mm.describe(), mm.recent_text()]
    if mm.base_text():
        notes.append(mm.base_text())
    if mm.next_day_implied is not None:
        notes.append(f"VIX1D, CBOE's 1-day VIX, priced ±{mm.next_day_implied:.2%} for this "
                     f"session ({abs(mm.next_day_multiple):.2f}x). Its history starts in 2023, "
                     f"too short to set the tiers, so it is shown alongside.")
    chart = implied_move_chart(mm.recent, implied_move.NOISE_MAX, implied_move.NOTABLE_MAX,
                               mm.partial)
    return f"""
    <section class="card">
      <h2>Market move vs implied (VIX/16)
        <span class="pill {tone}">{_esc(label.upper())}</span></h2>
      <p class="muted-text">VIX is the S&amp;P 500's implied volatility per year; divided by
      {implied_move.DIVISOR:.2f} (&radic;{implied_move.TRADING_DAYS}, the "rule of 16") it is the
      one-day move the options market priced at the previous close. Within
      {implied_move.NOISE_MAX:g}x is noise; a drop beyond {implied_move.NOTABLE_MAX:g}x says the
      market's assumptions may have changed. Shown, not scored.</p>
      <div class="stats">{stats}</div>
      {chart}
      <ul class="reasons">{"".join(f"<li>{_esc(n)}</li>" for n in notes)}</ul>
    </section>"""


def _past_calls_section(report: ResearchReport) -> str:
    calls = report.past_calls
    if calls is None:
        return ""
    if not calls:
        body = '<p class="muted-text">No earlier run of this ticker is recorded yet.</p>'
    else:
        heads = "".join(f'<th>{_esc(label)}</th>' for label in track_record.HORIZONS)
        rows = []
        for call in reversed(calls):
            score = "" if call.score != call.score else f" {call.score:+.2f}"
            cells = "".join(
                f'<td>{_esc(track_record.outcome_text(call, o, track_record.HTML_MARKS))}</td>'
                for o in call.outcomes)
            entry = (f"{call.entry_date} at {call.entry_price:,.2f}" if call.entry_date
                     else call.note)
            rows.append(f"<tr><td>{_esc(call.recorded_at[:10])}</td>"
                        f"<td>{_esc(call.model_version)}</td>"
                        f"<td>{_esc(call.verdict)}{_esc(score)}</td><td>{_esc(entry)}</td>"
                        f"{cells}</tr>")
        body = (f"<table><thead><tr><th>Run</th><th>Model</th><th>Verdict</th><th>Entry</th>"
                f"{heads}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    benchmark = calls[0].benchmark if calls else None
    return f"""
    <section class="card">
      <h2>Past calls on this ticker</h2>
      <p class="muted-text">Earlier verdicts, settled from the first close after each run against
      {_esc(benchmark or "the local index")}: the stock's return minus the index's over 1 week,
      1, 3 and 6 months. A positive call is right (&#10003;) when the stock beat its index, a
      negative one when it trailed; mixed takes no side. {_esc(track_record.DIVIDEND_NOTE)}
      Shown only, never scored.</p>
      {body}
    </section>"""


def _insider_section(report: ResearchReport) -> str:
    insider = report.insider
    if insider is None:
        return ""

    tone = _tone(_SIGNAL_TONE, insider.signal)
    if insider.signal == "unknown":
        return f"""
    <section class="card">
      <h2>Insider activity <span class="pill {tone}">UNKNOWN</span></h2>
      <p>{_esc(insider.notes)}</p>
    </section>"""
    reasons = "".join(f"<li>{_esc(r)}</li>" for r in insider.reasons)

    stats = "".join(
        [
            f'<div class="stat"><span class="stat-label">Open-market buys</span>'
            f'<span class="stat-value">{insider.buy_count}</span></div>',
            f'<div class="stat"><span class="stat-label">Open-market sells</span>'
            f'<span class="stat-value">{insider.sell_count}</span></div>',
            f'<div class="stat"><span class="stat-label">Net flow</span>'
            f'<span class="stat-value">${insider.net_value:,.0f}</span></div>',
            f'<div class="stat"><span class="stat-label">Window</span>'
            f'<span class="stat-value">{insider.lookback_days}d</span></div>',
            f'<div class="stat"><span class="stat-label">Senior buys / sells</span>'
            f'<span class="stat-value">{insider.senior_buy_count} / '
            f'{insider.senior_sell_count}</span></div>',
        ]
    )

    rows = "".join(
        f"<tr><td>{t.date.strftime('%d %b %Y') if t.date else '&ndash;'}</td>"
        f"<td>{_esc(t.insider)}</td><td>{_esc(t.position)}</td><td>{_esc(t.category.removeprefix('open_market_'))}</td>"
        f"<td class='num'>{t.shares:,.0f}</td><td class='num'>${t.value:,.0f}</td></tr>"
        for t in insider.open_market_trades
    )
    trades = (
        "<h3>Open-market trades</h3><table><thead><tr><th>Date</th><th>Insider</th>"
        "<th>Position</th><th>Side</th><th class='num'>Shares</th><th class='num'>Value</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>"
    ) if rows else ""

    return f"""
    <section class="card">
      <h2>Insider activity <span class="pill {tone}">{_esc(insider.signal.upper())}</span></h2>
      <div class="stats">{stats}</div>
      <ul class="reasons">{reasons}</ul>
      {trades}
    </section>"""


def _sentiment_section(report: ResearchReport) -> str:
    sentiment = report.sentiment
    if sentiment is None:
        return ""

    tone = _tone(_SIGNAL_TONE, sentiment.signal)
    detail = sentiment.news_detail

    stats = [
        f'<div class="stat"><span class="stat-label">News score</span>'
        f'<span class="stat-value">{sentiment.news_score:+.2f}</span></div>',
        f'<div class="stat"><span class="stat-label">Articles</span>'
        f'<span class="stat-value">{sentiment.news_sample}</span></div>',
        f'<div class="stat"><span class="stat-label">Reddit score</span>'
        f'<span class="stat-value">{sentiment.reddit_score:+.2f}</span></div>',
        f'<div class="stat"><span class="stat-label">Reddit posts</span>'
        f'<span class="stat-value">{sentiment.reddit_sample}</span></div>',
    ]

    volume_block = ""
    if detail is not None and detail.volume.status != "unknown":
        volume = detail.volume
        ratio = "no baseline" if volume.ratio == float("inf") else f"{volume.ratio:.2f}x"
        volume_tone = {
            "spike": "warn", "elevated": "warn", "quiet": "muted", "normal": "good",
        }.get(volume.status, "muted")
        volume_block = f"""
        <h3>Coverage volume <span class="pill {volume_tone}">
            {_esc(volume.status.upper())}</span></h3>
        <div class="stats">
          <div class="stat"><span class="stat-label">Last {volume.recent_window_days}d</span>
            <span class="stat-value">{volume.recent_count} ({volume.recent_per_day:.1f}/day)</span></div>
          <div class="stat"><span class="stat-label">Baseline</span>
            <span class="stat-value">{volume.baseline_count} ({volume.baseline_per_day:.1f}/day)</span></div>
          <div class="stat"><span class="stat-label">Ratio</span>
            <span class="stat-value">{ratio}</span></div>
        </div>
        <p class="muted-text">{_esc(volume.notes)}</p>"""

    def _headline_item(headline) -> str:
        meta_parts = []
        if headline.source:
            meta_parts.append(_esc(headline.source))
        if headline.age_days is not None:
            meta_parts.append(
                "today" if headline.age_days < 1 else f"{headline.age_days:.0f}d ago"
            )
        meta_parts.append(
            f"score {headline.score:+.2f}" if headline.score else "no scored terms"
        )
        meta = f'<span class="headline-meta">{" &middot; ".join(meta_parts)}</span>'
        title = _esc(headline.title)
        # rel="noopener" keeps the opened tab from reaching back into this
        # page; noreferrer avoids leaking the local file path as a referrer.
        body = (
            f'<a href="{_esc(headline.url)}" target="_blank" '
            f'rel="noopener noreferrer">{title}</a>'
            if headline.url
            else title
        )
        tone = "good" if headline.score > 0 else "bad" if headline.score < 0 else ""
        return f'<li class="{tone}">{body}{meta}</li>'

    def _source_list(heading: str, items, empty: str) -> str:
        if not items:
            return f'<h3>{heading} (0)</h3><p class="muted-text">{_esc(empty)}</p>'
        rows = "".join(_headline_item(h) for h in items)
        return f'<h3>{heading} ({len(items)})</h3><ul class="headlines">{rows}</ul>'

    # Every source is listed, not just the extremes: with a handful of items
    # the reader needs to see whether they are even about this company.
    query_note = (
        f"Reddit search: {_esc(sentiment.reddit_query)}, past month."
        if sentiment.reddit_query
        else ""
    )
    headlines = (
        "<h3>Sources</h3>"
        f'<p class="muted-text">Every item that fed the sentiment score. {query_note}</p>'
        + _source_list(
            "Reddit posts", sentiment.reddit_posts, "No Reddit posts matched the search."
        )
        + _source_list(
            "News articles", sentiment.news_articles, "No news articles were available."
        )
    )

    reasons = "".join(f"<li>{_esc(r)}</li>" for r in sentiment.reasons)

    return f"""
    <section class="card">
      <h2>Sentiment <span class="pill {tone}">{_esc(sentiment.signal.upper())}</span></h2>
      <div class="stats">{"".join(stats)}</div>
      {volume_block}
      {headlines}
      <ul class="reasons">{reasons}</ul>
    </section>"""


def _eps_peer_section(report: ResearchReport) -> str:
    """Per-peer bars for EPS and the headline valuation multiples.

    The relative chart elsewhere shows this company against a median; this shows
    the individual peers, which is what reveals whether that median is a tight
    cluster or an average of extremes.
    """
    fundamental = report.fundamental
    if fundamental is None or fundamental.peer_comparison is None:
        return ""

    peers = fundamental.peer_comparison
    if not peers.peer_values:
        return ""

    charts: list[str] = []
    specs = [
        ("trailing_eps", "Trailing EPS", "{:.2f}"),
        ("forward_pe", "Forward P/E", "{:.1f}"),
        ("profit_margin", "Net margin", "{:.1%}"),
        ("revenue_growth", "Revenue growth", "{:.1%}"),
    ]

    for metric, title, fmt in specs:
        values = peers.peer_values.get(metric)
        own = peers.symbol_metrics.get(metric)
        if own is None:
            own = fundamental.metrics.get(metric)
        if not values or own is None:
            continue

        bars = [PeerBar(label=report.symbol, value=float(own), is_subject=True)]
        bars += [
            PeerBar(label=ticker, value=float(value), is_subject=False)
            for ticker, value in sorted(values.items(), key=lambda kv: -kv[1])
        ]
        charts.append(
            '<div class="chart-block">'
            + peer_metric_chart(bars, title, fmt, peers.peer_medians.get(metric))
            + "</div>"
        )

    if not charts:
        return ""

    return f"""
    <section class="card">
      <h2>Peer detail: {_esc(peers.niche)}</h2>
      <p class="muted-text">Per-peer values with {_esc(report.symbol)}
         highlighted. Shows the dispersion behind the median.</p>
      <div class="chart-grid">{"".join(charts)}</div>
    </section>"""


def _simulation_section(report: ResearchReport) -> str:
    """Backtest result, equity curve against buy-and-hold, and the MC histogram."""
    backtest = report.backtest
    if backtest is None:
        return ""

    verdict_tone = "good" if backtest.beats_buy_and_hold else "bad"
    verdict_text = (
        "beats buy &amp; hold" if backtest.beats_buy_and_hold else "trails buy &amp; hold"
    )

    stats = "".join(
        f'<div class="stat"><span class="stat-label">{label}</span>'
        f'<span class="stat-value">{value}</span></div>'
        for label, value in [
            ("Strategy", f"{backtest.total_return_pct:+.1f}%"),
            ("Buy &amp; hold", f"{backtest.buy_and_hold_return_pct:+.1f}%"),
            ("Annualized", f"{backtest.annualized_return_pct:+.1f}%"),
            ("Max drawdown", f"{backtest.max_drawdown_pct:.1f}%"),
            ("Sharpe", f"{backtest.sharpe_ratio:.2f}"),
            ("Trades", f"{backtest.num_trades}"),
            ("Win rate", f"{backtest.win_rate_pct:.0f}%"),
            ("In market", f"{backtest.time_in_market_pct:.0f}%"),
        ]
    )

    equity_block = ""
    if backtest.equity_curve is not None and report.buy_hold_equity is not None:
        equity_block = (
            "<h3>Strategy versus buy &amp; hold</h3>"
            + equity_curve_chart(
                backtest.equity_curve.to_numpy(), report.buy_hold_equity
            )
        )

    mc_block = ""
    simulation = report.monte_carlo
    if simulation is not None and report.simulated_returns is not None:
        percentile_note = ""
        if simulation.observed_percentile is not None:
            where = simulation.observed_percentile
            if where > 90:
                judgement = (
                    "top decile of the resampled distribution; the realised "
                    "path was a favourable draw, not an expected value"
                )
            elif where < 10:
                judgement = "bottom decile of the resampled distribution"
            else:
                judgement = "near the median of the resampled distribution"
            percentile_note = (
                '<p class="muted-text">The realised backtest sits at percentile '
                f"<strong>{where:.0f}</strong>: {judgement}.</p>"
            )

        mc_stats = "".join(
            f'<div class="stat"><span class="stat-label">{label}</span>'
            f'<span class="stat-value">{value}</span></div>'
            for label, value in [
                ("Median (p50)", f"{simulation.return_percentiles.get('p50', 0):+.1f}%"),
                ("p5", f"{simulation.return_percentiles.get('p5', 0):+.1f}%"),
                ("p95", f"{simulation.return_percentiles.get('p95', 0):+.1f}%"),
                ("P(loss)", f"{simulation.probability_of_loss:.0%}"),
                ("P(DD &gt; 20%)", f"{simulation.probability_of_drawdown_20pct:.0%}"),
                ("CVaR 5%", f"{simulation.conditional_var_5pct:.1f}%"),
                ("Median drawdown",
                 f"{simulation.max_drawdown_percentiles.get('p50', 0):.1f}%"),
                ("Bad-case drawdown (p5)",
                 f"{simulation.max_drawdown_percentiles.get('p5', 0):.1f}%"),
            ]
        )

        histogram = monte_carlo_histogram(
            report.simulated_returns,
            observed=simulation.observed_return_pct,
            percentiles=simulation.return_percentiles,
        )

        mc_block = f"""
        <h3>Monte Carlo: {simulation.num_simulations:,} resampled paths</h3>
        <p class="muted-text">{_term("Monte Carlo")} resampling of the
           strategy's realised daily returns via
           {_term("block bootstrap")}, which preserves volatility clustering.
           {simulation.num_simulations:,} paths over
           {simulation.horizon_days} trading days.</p>
        <div class="stats">{mc_stats}</div>
        {histogram}
        {percentile_note}"""

    return f"""
    <section class="card">
      <h2>Backtest <span class="pill {verdict_tone}">{verdict_text}</span></h2>
      <p class="muted-text">50/200-day {_term("moving average", "moving-average")}
         crossover. Costs: 10 {_term("basis point", "basis points")} per side.
         Each signal is traded at the close that produced it and earns only the
         moves after it, never the one that triggered it. Long-only, single
         position, no leverage.</p>
      <div class="stats">{stats}</div>
      {equity_block}
      {mc_block}
    </section>"""


def _stat_cells(pairs) -> str:
    return "".join(f'<div class="stat"><span class="stat-label">{label}</span>'
                   f'<span class="stat-value">{value}</span></div>' for label, value in pairs)


def _rules_section(report: ResearchReport) -> str:
    """Every backtested rule side by side, on the same history and costs."""
    if report.backtest is None:
        return ""
    rules = [("50/200 crossover", "Long while the 50-day average is above the 200-day average.",
              report.backtest)]
    if report.position_backtest is not None:
        pb = report.position_backtest
        rules.append(("Position-trading rule", "A pullback in an uptrend; see its section.",
                      pb.backtest))
    rules += report.other_rules
    rows = "".join(
        f"<tr><td><strong>{_esc(name)}</strong><br><span class='muted-text'>{_esc(why)}</span></td>"
        f"<td class='num {'good' if r.beats_buy_and_hold else 'bad'}'>"
        f"{r.total_return_pct:+.1f}%</td><td class='num'>{r.annualized_return_pct:+.1f}%</td>"
        f"<td class='num'>{r.max_drawdown_pct:.1f}%</td><td class='num'>{r.sharpe_ratio:.2f}</td>"
        f"<td class='num'>{r.num_trades}</td><td class='num'>{r.win_rate_pct:.0f}%</td></tr>"
        for name, why, r in rules)
    return f"""
    <section class="card">
      <h2>Every rule compared</h2>
      <p class="muted-text">The same history and costs for each rule, against buy &amp; hold at
      {report.backtest.buy_and_hold_return_pct:+.1f}%. Green beat it, red did not. Several rules
      on one history: the best of them is partly luck, so read this as a comparison.</p>
      <table><thead><tr><th>Rule</th><th class="num">Return</th><th class="num">Annualized</th>
      <th class="num">Max drawdown</th><th class="num">Sharpe</th><th class="num">Trades</th>
      <th class="num">Win rate</th></tr></thead><tbody>{rows}</tbody></table>
    </section>"""


def _risk_section(report: ResearchReport) -> str:
    """The risk gate and the position size, against the local index."""
    risk = report.risk
    if risk is None:
        return ""
    a = risk.assessment
    tone, verdict = ("good", "passes the gate") if a.approved else ("bad", "fails the gate")
    correlation = a.correlation_to_portfolio
    stats = _stat_cells([
        (f"Correlation to {_esc(risk.benchmark)}",
         "&ndash;" if correlation != correlation else f"{correlation:+.2f}"),
        ("Diversification benefit", f"{a.diversification_benefit:.2f}"),
        ("Sharpe", f"{a.sharpe_ratio:.2f}"),
        ("Sortino", f"{a.sortino_ratio:.2f}"),
        ("Annualized return", f"{a.annualized_return_pct:+.1f}%"),
        ("Volatility", f"{a.annualized_volatility_pct:.1f}%"),
        ("Max drawdown", f"{a.max_drawdown_pct:.1f}%"),
        ("Days", f"{a.observations:,}"),
    ])
    notes = "".join(f"<li>{_esc(w)}</li>" for w in (a.reason, *a.warnings))

    def cell(decision) -> str:
        if not decision.is_actionable:
            return "<td class='num'>no position</td>"
        return f"<td class='num'>{decision.position_size_pct:.2f}%</td>"

    def basis(decision) -> str:
        return _esc(" ".join([decision.rationale, *decision.constraints_applied]))

    rows = "".join(
        f"<tr><td>{_esc(s.method.replace('_', ' '))}</td>{cell(s.at_score)}"
        f"{cell(s.at_full_conviction)}<td>{basis(s.at_full_conviction)}</td></tr>"
        for s in risk.sizes)
    peers = ""
    if risk.peers or risk.peers_unavailable:
        cells = "".join(f"<tr><td>{_esc(p.peer)}</td><td class='num'>{p.correlation:+.2f}</td>"
                        f"<td class='num'>{p.observations:,}</td></tr>" for p in risk.peers)
        missing = (f'<p class="muted-text">No price history for '
                   f'{_esc(", ".join(risk.peers_unavailable))}.</p>'
                   if risk.peers_unavailable else "")
        peers = (f'<h3>Correlation with peers</h3><table><thead><tr><th>Peer</th>'
                 f'<th class="num">Correlation</th><th class="num">Days</th></tr></thead>'
                 f"<tbody>{cells}</tbody></table>{missing}")
    return f"""
    <section class="card">
      <h2>Risk and position size <span class="pill {tone}">{verdict}</span></h2>
      <p class="muted-text">Daily returns since {_esc(risk.start)}. No holdings are stored, so
      {_esc(risk.benchmark)} stands in for the book. Conviction is the score when positive, here
      {risk.conviction:.0%}. Sizes are percentages of equity, before any view of your own
      holdings. Shown here, never scored.</p>
      <div class="stats">{stats}</div>
      <ul class="reasons">{notes}</ul>
      <h3>Position size</h3>
      <table><thead><tr><th>Method</th><th class="num">At this score</th>
      <th class="num">At full conviction</th><th>Basis</th></tr></thead>
      <tbody>{rows}</tbody></table>
      {peers}
    </section>"""


def _position_section(report: ResearchReport) -> str:
    """The position-trading rule: today's conditions and levels, its backtest and trades."""
    pb = report.position_backtest
    if pb is None:
        return ""
    ps = position_strategy
    bt = pb.backtest
    tone = "good" if bt.beats_buy_and_hold else "bad"
    verdict = "beats buy &amp; hold" if bt.beats_buy_and_hold else "trails buy &amp; hold"
    if not bt.num_trades:
        tone, verdict = "muted", "no trades"
    lv = pb.levels
    checks = ""
    level_rows = ""
    if lv is not None:
        checks = "".join(
            f'<li class="condition {"good" if ok else "muted"}"><span class="mark">'
            f'{"&#10003;" if ok else "&ndash;"}</span><span>{_esc(ps.CONDITION_TEXT[name])}'
            f'</span></li>' for name, ok in lv.conditions_now.items())
        rows = [(f"{n}-day average", f"{v:,.2f}") for n, v in lv.moving_averages.items()]
        lo, mid, up = lv.bollinger
        rows.append((f"Bollinger {ps.BOLLINGER_DAYS}/{ps.BOLLINGER_SD:g} (lower / middle / upper)",
                     f"{lo:,.2f} / {mid:,.2f} / {up:,.2f}, %B {lv.percent_b:.2f}"))
        if lv.leg is not None:
            rows.append(("Last up-leg (weekly swings)",
                         f"{lv.leg.low:,.2f} ({lv.leg.low_week:%d %b %Y}) to {lv.leg.high:,.2f} "
                         f"({lv.leg.high_week:%d %b %Y}); now {lv.retracement:.0%} retraced"))
            rows += [(f"Fibonacci {label}", f"{value:,.2f}")
                     for label, value in lv.fib_levels().items()]
        rows.append(("Nearest support", "&ndash;" if lv.support is None else f"{lv.support:,.2f}"))
        rows.append(("Nearest resistance (weekly)",
                     "&ndash;" if lv.resistance is None else f"{lv.resistance:,.2f}"))
        if pb.stop_in_force is not None:
            rows.append(("Open trade: stop in force", f"{pb.stop_in_force:,.2f}"))
        level_rows = "".join(f"<tr><td>{_esc(k)}</td><td class='num'>{v}</td></tr>"
                             for k, v in rows)
    crossover = report.backtest
    stats = _stat_cells([
        ("This rule", f"{bt.total_return_pct:+.1f}%"),
        ("50/200 crossover", "&ndash;" if crossover is None
         else f"{crossover.total_return_pct:+.1f}%"),
        ("Buy &amp; hold", f"{bt.buy_and_hold_return_pct:+.1f}%"),
        ("Max drawdown", f"{bt.max_drawdown_pct:.1f}%"),
        ("Trades", f"{bt.num_trades}"),
        ("Win rate", f"{bt.win_rate_pct:.0f}%"),
        ("In market", f"{bt.time_in_market_pct:.0f}%"),
        ("Sharpe", f"{bt.sharpe_ratio:.2f}"),
    ])
    days = pb.signals.condition_days()
    held = "".join(
        f"<tr><td>{_esc(ps.CONDITION_TEXT[name])}</td><td class='num'>{days[name]:,}</td>"
        f"<td class='num'>{days[name] / days['days']:.0%}</td></tr>"
        for name in ps.CONDITIONS) if days["days"] else ""
    index = bt.equity_curve.index if bt.equity_curve is not None else None
    trade_rows = []
    for k, t in enumerate(bt.trades if index is not None else []):
        still_open = k == len(bt.trades) - 1 and pb.signals.open_at_end
        exit_cell = (f"open (marked {index[t.exit_index]:%d %b})" if still_open
                     else f"{index[t.exit_index]:%d %b %Y}")
        trade_rows.append(
            f"<tr><td>{index[t.entry_index]:%d %b %Y}</td><td>{exit_cell}</td>"
            f"<td class='num'>{t.entry_price:,.2f}</td><td class='num'>{t.exit_price:,.2f}</td>"
            f"<td class='num {'good' if t.return_pct > 0 else 'bad'}'>{t.return_pct:+.1f}%</td>"
            f"<td class='num'>{t.bars_held}</td></tr>")
    trades = "".join(trade_rows)
    equity = ""
    if bt.equity_curve is not None and report.buy_hold_equity is not None and bt.num_trades:
        equity = ("<h3>This rule versus buy &amp; hold</h3>"
                  + equity_curve_chart(bt.equity_curve.to_numpy(), report.buy_hold_equity))
    mc = ""
    sim = pb.monte_carlo
    if sim is not None and pb.simulated_returns is not None:
        mc = (f"<h3>Monte Carlo: {sim.num_simulations:,} resampled paths, one year</h3>"
              + '<div class="stats">' + _stat_cells([
                  ("Median (p50)", f"{sim.return_percentiles.get('p50', 0):+.1f}%"),
                  ("p5", f"{sim.return_percentiles.get('p5', 0):+.1f}%"),
                  ("p95", f"{sim.return_percentiles.get('p95', 0):+.1f}%"),
                  ("P(loss)", f"{sim.probability_of_loss:.0%}"),
                  ("P(DD &gt; 20%)", f"{sim.probability_of_drawdown_20pct:.0%}"),
              ]) + "</div>"
              + monte_carlo_histogram(pb.simulated_returns, observed=sim.observed_return_pct,
                                      percentiles=sim.return_percentiles))
    return f"""
    <section class="card">
      <h2>Position-trading rule <span class="pill {tone}">{verdict}</span></h2>
      <p class="muted-text">A pullback in an uptrend, after ThinkMarkets' position-trading
      guide: every condition must hold before a trade is taken. {_esc(pb.signals.signals.rationale)}
      Weekly swings count only once the weeks confirming them have closed; each signal is
      traded at the close that produced it and earns only the moves after it;
      {ps.FEES_BPS:g} basis points per side. Fundamentals, central
      to the guide, have no point-in-time history and are not in the rule.</p>
      <h3>Conditions today</h3>
      <ul class="conditions">{checks}</ul>
      <table><tbody>{level_rows}</tbody></table>
      <h3>Backtest</h3>
      <div class="stats">{stats}</div>
      {equity}
      <h3>How often each condition held</h3>
      <table><thead><tr><th>Condition</th><th class="num">Days</th><th class="num">Share
      </th></tr></thead><tbody>{held}</tbody></table>
      <h3>Trades</h3>
      <table><thead><tr><th>Entry</th><th>Exit</th><th class="num">In</th><th class="num">Out
      </th><th class="num">Return</th><th class="num">Days</th></tr></thead>
      <tbody>{trades or '<tr><td colspan="6">No trade: the conditions never all held.</td></tr>'}
      </tbody></table>
      {mc}
    </section>"""


def _outcome_section(report: ResearchReport) -> str:
    """Forward outcome probabilities, split by volatility regime.

    This is the part of the report that answers "what could happen and how
    likely is it", as distinct from the backtest's "would this rule have
    worked". The two are kept visually separate for that reason.
    """
    outcomes = report.outcomes
    if outcomes is None or not outcomes.regimes:
        return ""

    from backtests.outcome_distribution import (
        DRAWDOWN_THRESHOLDS,
        RETURN_THRESHOLDS,
    )

    names = [n for n in ("calm", "volatile", "all") if n in outcomes.regimes]
    current = outcomes.current

    headline = ""
    if current is not None:
        headline = (
            '<div class="stats">'
            f'<div class="stat"><span class="stat-label">Median outcome</span>'
            f'<span class="stat-value">{current.median_return_pct:+.0f}%</span></div>'
            f'<div class="stat"><span class="stat-label">P(any gain)</span>'
            f'<span class="stat-value">'
            f'{current.probability_of_return_above[0.0]:.0%}</span></div>'
            f'<div class="stat"><span class="stat-label">P(20%+ drawdown on the way)</span>'
            f'<span class="stat-value">'
            f'{current.probability_of_drawdown_beyond[20.0]:.0%}</span></div>'
            f'<div class="stat"><span class="stat-label">Worst-5% mean</span>'
            f'<span class="stat-value">{current.expected_shortfall_pct:.0f}%</span></div>'
            "</div>"
        )

    fan = outcome_fan_chart(
        {n: outcomes.regimes[n].return_percentiles for n in names},
        outcomes.horizon_days,
    )

    gains = probability_ladder_chart(
        [t for t in RETURN_THRESHOLDS if t >= 0],
        {
            n: [
                outcomes.regimes[n].probability_of_return_above[t]
                for t in RETURN_THRESHOLDS
                if t >= 0
            ]
            for n in names
        },
        "P(return exceeds threshold)",
    )

    drawdowns = probability_ladder_chart(
        list(DRAWDOWN_THRESHOLDS),
        {
            n: [
                outcomes.regimes[n].probability_of_drawdown_beyond[t]
                for t in DRAWDOWN_THRESHOLDS
            ]
            for n in names
        },
        "P(peak-to-trough decline exceeds)",
        positive_is_good=False,
    )

    caveats = "".join(f"<li>{_esc(c)}</li>" for c in outcomes.caveats)

    return f"""
    <section class="card">
      <h2>Outcome probabilities
        <span class="pill muted">{outcomes.horizon_days}-day horizon</span></h2>
      <p class="muted-text">{_term("block bootstrap")} of this stock's own
         daily returns, partitioned by trailing 21-day
         {_term("realised volatility")} at the 67th
         {_term("percentile")}. Current state:
         <strong>{_esc(outcomes.current_regime)}</strong> at
         {outcomes.current_volatility_pct:.0f}% annualised against a
         {outcomes.regime_threshold_pct:.0f}% split. The threshold is
         symbol-specific, so the labels are not comparable across tickers.</p>
      {headline}
      <h3>Return distribution</h3>
      {fan}
      <div class="chart-grid">
        <div class="chart-block">{gains}</div>
        <div class="chart-block">{drawdowns}</div>
      </div>
      <h3>Model limitations</h3>
      <ul class="reasons">{caveats}</ul>
    </section>"""


_STYLE = """
:root {
  --bg: #f6f7f9; --card: #ffffff; --ink: #1a1d21; --muted: #6b7280;
  --line: #e3e6ea; --good: #1a7f4b; --good-bg: #e6f4ec;
  --bad: #b3261e; --bad-bg: #fbeae9; --warn: #8a6100; --warn-bg: #fdf3e0;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.wrap { max-width: 900px; margin: 0 auto; padding: 28px 20px 60px; }
header { margin-bottom: 22px; }
h1 { font-size: 30px; margin: 0 0 4px; letter-spacing: -0.5px; }
h2 { font-size: 17px; margin: 0 0 14px; display: flex; align-items: center; gap: 10px; }
h3 { font-size: 14px; margin: 20px 0 8px; text-transform: uppercase;
  letter-spacing: 0.6px; color: var(--muted); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 20px 22px; margin-bottom: 16px; }
.verdict-head { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
.verdict { font-size: 26px; font-weight: 700; letter-spacing: -0.3px; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 99px;
  font-size: 11px; font-weight: 700; letter-spacing: 0.5px; }
.pill.good, .num.good, li.good, .bar-value.good { color: var(--good); }
.pill.good { background: var(--good-bg); }
.pill.bad, .num.bad, li.bad, .bar-value.bad { color: var(--bad); }
.pill.bad { background: var(--bad-bg); }
.pill.warn { background: var(--warn-bg); color: var(--warn); }
.pill.muted { background: #eceef1; color: var(--muted); }
.lede { font-size: 16px; margin: 0 0 10px; }
.muted-text { color: var(--muted); font-size: 13px; }
.warn-note { background: var(--warn-bg); color: var(--warn); padding: 8px 12px;
  border-radius: 6px; font-size: 13px; }
table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 14px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); }
th { font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px;
  color: var(--muted); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.stats { display: flex; flex-wrap: wrap; gap: 10px; }
.stat { background: #fafbfc; border: 1px solid var(--line); border-radius: 7px;
  padding: 8px 12px; min-width: 118px; flex: 1 1 118px; }
.stat-label { display: block; font-size: 11px; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.4px; }
.stat-value { display: block; font-size: 17px; font-weight: 600;
  font-variant-numeric: tabular-nums; margin-top: 2px; }
.reasons, .breaks, .headlines { margin: 14px 0 0; padding-left: 18px; font-size: 14px; }
.reasons li, .breaks li, .headlines li { margin-bottom: 5px; }
.conditions { list-style: none; margin: 0; padding: 0; }
.condition { display: flex; gap: 11px; padding: 10px 0;
  border-bottom: 1px solid var(--line); }
.condition:last-child { border-bottom: none; }
.condition .mark { font-weight: 700; font-size: 15px; flex-shrink: 0; width: 16px; }
.condition.good .mark { color: var(--good); }
.condition.bad .mark { color: var(--bad); }
.condition.muted .mark { color: var(--muted); }
.swot { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.quadrant { border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.quadrant.good { background: var(--good-bg); border-color: #cfe6da; }
.quadrant.bad { background: var(--bad-bg); border-color: #f0d4d2; }
.quadrant h3 { margin-top: 0; color: inherit; }
.quadrant ul { margin: 0; padding-left: 16px; font-size: 13px; }
.quadrant li { margin-bottom: 7px; }
.metric-chip { display: block; font-size: 11px; color: var(--muted); }
.peer-chart, .gauge { width: 100%; height: auto; max-width: 640px; margin: 8px 0 4px; }
.axis { stroke: #c6cad0; stroke-width: 1; }
.axis-label { font-size: 10px; fill: var(--muted); }
.bar-label { font-size: 12px; fill: var(--ink); }
.bar-value { font-size: 11px; font-variant-numeric: tabular-nums; }
.bar.good { fill: var(--good); }
.bar.bad { fill: var(--bad); }
.bar.unjudged { fill: #9aa0a6; }
.bar.warn { fill: #d09000; }
footer { color: var(--muted); font-size: 12px; text-align: center; margin-top: 26px; }
.brand { font-size: 10px; font-weight: 700; letter-spacing: 2.2px;
  color: var(--muted); margin-bottom: 6px; }
.brand-footer { margin-top: 10px; font-size: 11px; font-weight: 600;
  letter-spacing: 1.6px; color: var(--muted); opacity: 0.85; }
.headlines a { color: inherit; text-decoration: none;
  border-bottom: 1px solid currentColor; }
.headlines a:hover { opacity: 0.75; }
.headline-meta { display: block; font-size: 11px; color: var(--muted);
  letter-spacing: 0.2px; margin-top: 1px; }
@media (max-width: 620px) { .swot { grid-template-columns: 1fr; } }
.chart-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.chart-block { min-width: 0; }
.chart-title { font-size: 12px; font-weight: 600; fill: var(--ink); }
.median-line { stroke: #9aa0a6; stroke-width: 1; stroke-dasharray: 3 3; }
.bar.subject { fill: #1f4fd8; }
.bar.pos { fill: #7c9cc4; }
.bar.neg { fill: #d09a96; }
.bar-label.subject { font-weight: 700; fill: #1f4fd8; }
.mc-chart, .equity-chart { width: 100%; height: auto; margin: 10px 0; }
.hist.pos { fill: var(--good); opacity: 0.72; }
.hist.neg { fill: var(--bad); opacity: 0.72; }
.marker { stroke-width: 1.5; }
.marker.zero { stroke: #6b7280; stroke-dasharray: 3 3; }
.marker.p5 { stroke: var(--bad); }
.marker.observed { stroke: #1f4fd8; }
.marker-label { font-size: 10px; font-weight: 600; }
.marker-label.zero { fill: #6b7280; }
.marker-label.p5 { fill: var(--bad); }
.marker-label.observed { fill: #1f4fd8; }
.curve { fill: none; stroke-width: 1.8; }
.curve.strategy { stroke: #1f4fd8; }
.curve.buyhold { stroke: #9aa0a6; stroke-dasharray: 4 3; }
.curve-label { font-size: 11px; font-weight: 600; }
.curve-label.strategy { fill: #1f4fd8; }
.curve-label.buyhold { fill: #6b7280; }
/* Market breadth chart: zoom tabs are radio inputs, so no script is needed. */
.bz { margin: 10px 0 4px; }
.bz-radio { position: absolute; opacity: 0; pointer-events: none; }
.bz-tab { display: inline-block; padding: 3px 12px; margin-right: 6px; border-radius: 999px;
  border: 1px solid var(--line); font-size: 12px; cursor: pointer; color: var(--muted); }
.bz-radio:checked + .bz-tab { background: var(--ink); color: var(--card); border-color: var(--ink); }
.bz-radio:focus-visible + .bz-tab { outline: 2px solid #2a78d6; outline-offset: 2px; }
.bz-view { display: none; }
.bz-legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted);
  margin: 8px 0 2px; }
.bz-key { display: inline-block; width: 18px; height: 0; vertical-align: middle; margin-right: 6px;
  border-top: 2px solid; }
.bz-key-ratio { border-color: #2a78d6; }
.bz-key-ma { border-color: #6b7280; border-top-style: dashed; }
.bz-key-trend { border-color: #eb6834; }
.bz-key-zone { height: 10px; border: 0; background: #eceef1; }
.bz-ratio { fill: none; stroke: #2a78d6; stroke-width: 2; stroke-linejoin: round; }
.bz-ma { fill: none; stroke: #6b7280; stroke-width: 1.5; stroke-dasharray: 4 3; }
.bz-trend { fill: none; stroke: #eb6834; stroke-width: 2; }
.bz-zone { fill: #eceef1; }
.bz-range { stroke: #c6cad0; stroke-width: 1; stroke-dasharray: 2 3; }
.bz-grid { stroke: #f0f1f3; stroke-width: 1; }
.bz-dot { fill: #2a78d6; stroke: var(--card); stroke-width: 2; }
.bz-end { fill: var(--ink); }
.bz-hover { fill: transparent; }
.bz-hover:hover { fill: #1a1d21; fill-opacity: 0.06; }
/* Market move vs implied (VIX/16): bars against each session's implied bands. */
.im-chart { width: 100%; height: auto; margin: 4px 0; }
.im-band1 { fill: #e4ebf4; }
.im-band2 { fill: #eceef2; }
.im-bar.noise { fill: #8a8f98; }
.im-bar.notable { fill: #d09000; }
.im-bar.beyond.down { fill: var(--bad); }
.im-bar.beyond.up { fill: var(--good); }
.im-bar.partial { fill-opacity: 0.55; }
.im-key-band1 { height: 10px; border: 0; background: #e4ebf4; }
.im-key-band2 { height: 10px; border: 0; background: #eceef2; }
.im-key-notable { height: 10px; border: 0; background: #d09000; width: 10px; }
.im-key-beyond { height: 10px; border: 0; background: var(--bad); width: 10px; }
@media (max-width: 620px) { .chart-grid { grid-template-columns: 1fr; } }
.ladder-chart, .fan-chart { width: 100%; height: auto; margin: 10px 0 4px; }
.gridline { stroke: var(--line); stroke-width: 1; }
.zero-line { stroke: #9aa0a6; stroke-width: 1; stroke-dasharray: 2 2; }
.row-label { font-size: 11px; font-weight: 600; fill: var(--ink); }
.bar-inline { font-size: 10px; font-weight: 600; fill: #fff; }
a.term { color: inherit; text-decoration: none;
  border-bottom: 1px dotted var(--muted); }
a.term:hover { border-bottom-style: solid; }
.bar.calm { fill: #4a7fb5; }
.bar.volatile { fill: #c26b4a; }
.bar.blend { fill: #8a8f98; }
.band { opacity: 0.35; }
.band.inner { opacity: 0.75; }
.band.calm { fill: #4a7fb5; }
.band.volatile { fill: #c26b4a; }
.band.blend { fill: #8a8f98; }
.median-mark { stroke: var(--ink); stroke-width: 1.8; }
.axis-label.bold { font-weight: 700; fill: var(--ink); }
"""


def render_report(report: ResearchReport, generated_at: str = "") -> str:
    """Render one research report as a standalone HTML document."""
    tone = _tone(_VERDICT_TONE, report.verdict)
    stamp = f"<p class=\"muted-text\">Generated {_esc(generated_at)}</p>" if generated_at else ""

    errors_block = ""
    if report.errors:
        rows = "".join(
            f"<li><strong>{_esc(k)}</strong>: {_esc(v)}</li>"
            for k, v in report.errors.items()
        )
        errors_block = (
            f'<section class="card"><h2>Unavailable data</h2>'
            f'<ul class="reasons">{rows}</ul></section>'
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(report.symbol)} research report &middot; Nikolay Gelshtein</title>
<style>{_STYLE}</style></head>
<body><div class="wrap">
<header>
  <div class="brand">NIKOLAY GELSHTEIN</div>
  <h1>{_esc(report.symbol)}</h1>
  {stamp}
</header>

<section class="card">
  <div class="verdict-head">
    <span class="verdict">{_esc(report.verdict.upper())}</span>
    <span class="pill {tone}">score {report.score:+.2f}</span>
    <span class="pill muted">confidence {report.confidence:.0%}</span>
    <span class="pill muted model-version">model {_esc(report.model_version or 'unversioned')}</span>
  </div>
  {_score_gauge_svg(report.score)}
  <table>
    <thead><tr><th>Analyst</th><th>Stance</th><th class="num">Weight</th><th></th></tr></thead>
    <tbody>{_analyst_rows(report)}</tbody>
  </table>
</section>

{_thesis_section(report)}
{_past_calls_section(report)}
{_swot_section(report)}
{_peer_section(report)}
{_eps_peer_section(report)}
{_outcome_section(report)}
{_simulation_section(report)}
{_position_section(report)}
{_rules_section(report)}
{_risk_section(report)}
{_fundamentals_section(report)}
{_fund_section(report)}
{_technical_section(report)}
{_insider_section(report)}
{_flows_section(report)}
{_breadth_section(report)}
{_market_move_section(report)}
{_macro_section(report)}
{_sentiment_section(report)}
{errors_block}

<footer>
  Research output. Not investment advice. No orders are placed.<br>
  Figures are point-in-time reads from public data sources and may be stale or incorrect.
  <div class="brand-footer">nova-research &middot; Nikolay Gelshtein</div>
</footer>
</div></body></html>"""
