"""The desk note: one run folder written up for readers, conclusion last.

Percentages only. Every number comes from the run folder. The conclusion follows
fixed rules; nothing in it is free judgement. The self-check at the end is the
generator's own, not an independent grade.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from html import escape
from pathlib import Path

import numpy as np

from agents import macro
from backtests import walk_forward as stats
from backtests.regression import _student_t_sf
from common.files import atomic_write_text
from portfolio import factors, note_data
from portfolio.note_data import NoteError, RunData, scrub

HTML_NAME = "desk_note.html"
PDF_NAME = "desk_note.pdf"
NOISE = "cannot be told from noise"
PERIODS = 52
LEVEL = 0.05
NOT_ADVICE = "Research output, not financial advice."
FACTOR_NAMES = {"Mkt-RF": "Market", "SMB": "Size (small - big)",
                "HML": "Value (value - growth)", "RMW": "Profitability (robust - weak)",
                "CMA": "Investment (careful - aggressive)", "WML": "Momentum"}
_EDGE = ("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
         "C:/Program Files/Microsoft/Edge/Application/msedge.exe")
_STYLE = """
body{font-family:Segoe UI,Arial,sans-serif;font-size:11pt;line-height:1.4;color:#111;
     max-width:17cm;margin:1cm auto}
h1{font-size:18pt;margin-bottom:2pt} h2{font-size:13pt;margin-top:18pt;border-bottom:1px solid #999}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:6pt 0}
th,td{border:1px solid #bbb;padding:2pt 4pt;text-align:right}
th:first-child,td:first-child{text-align:left} tr{page-break-inside:avoid}
small{color:#555} @page{size:A4;margin:1.5cm}
"""


def _e(value) -> str:
    return escape("" if value is None else str(value))


def _pct(value, signed: bool = True) -> str:
    if value is None or not math.isfinite(value):
        return "unknown"
    return f"{value:+.1%}" if signed else f"{value:.1%}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
            + "</tbody></table>")


def difference_tests(data: RunData) -> list[dict]:
    """For each M2 window: is the book's return or Sharpe ratio unlike the index's?"""
    out = []
    for window in data.portfolio["m2"]:
        rows = [r for r in data.weekly
                if window["start"] <= r["friday"][:10] <= window["end"]
                and all(r[k] not in ("", None) for k in ("book_return", "benchmark_return",
                                                         "risk_free"))]
        book, bench, rate = (np.array([float(r[k]) for r in rows])
                             for k in ("book_return", "benchmark_return", "risk_free"))
        n = len(rows)
        difference = book - bench
        if n < 3:
            raise NoteError(f"only {n} usable week(s) in the {window['weeks']}-week window")
        lag = int(4 * (n / 100) ** (2 / 9))
        ones = np.ones((n, 1))
        error = math.sqrt(factors.newey_west(ones, difference - difference.mean(), lag)[0, 0])
        t = difference.mean() / error if error > 0 else float("nan")
        out.append({
            "window": window, "n": n, "lag": lag,
            "difference_a_year": float(difference.mean() * PERIODS),
            "error_a_year": error * PERIODS,
            "p": float(_student_t_sf(abs(t), n - 1)) if math.isfinite(t) else float("nan"),
            "sharpe_p": stats.sharpe_difference_test(book - rate, bench - rate, PERIODS).p_value,
            "negative_rate_weeks": int((rate < 0).sum())})
    return out


def _in_noise(p: float) -> bool:
    return not math.isfinite(p) or p >= LEVEL


def _judge(p: float) -> str:
    if _in_noise(p):
        return NOISE
    return "unlikely to be chance alone on this one test; not called a signal"


def _verdict(p: float) -> str:
    """_judge as the rest of a sentence about a difference."""
    return _judge(p) if _in_noise(p) else f"is {_judge(p)}"


def loadings_that_differ(result: dict) -> list[str]:
    """Betas more than two combined standard errors apart: all weeks against the
    weeks without estimates. The samples overlap, so this is a rough screen."""
    full, clean = result["book"], result["book_without_estimates"]
    if full.get("status") != "ok" or clean.get("status") != "ok":
        return []
    out = []
    for name, a in full["betas"].items():
        b = clean["betas"][name]
        if abs(a["value"] - b["value"]) > 2 * math.hypot(a["standard_error"],
                                                         b["standard_error"]):
            out.append(FACTOR_NAMES[name])
    return out


def _compared(data: RunData) -> str:
    bench = f"{data.benchmark['symbol']} ({data.benchmark['name']})"
    return (
        "<h2>What is compared, and how</h2>"
        f"<p>The book, rebuilt on each Friday from the broker statement (as of "
        f"{_e(data.book_as_of)}), against 100% {_e(bench)}. Deposits and withdrawals are taken "
        "out of the returns. Returns are in EUR unless stated. The benchmark is hedged to EUR "
        "and the book is not, so currency moves are part of every difference.</p>")


def _performance(data: RunData, tests: list[dict]) -> str:
    rows, notes = [], []
    for test in tests:
        w = test["window"]
        label = f"{w['weeks']} weeks ({w['start']} to {w['end']})"
        rows.append([label, _pct(w["m2"]), _pct(w["book_return"]), _pct(w["benchmark_return"]),
                     _pct(w["risk_free_return"]),
                     f"{w['book_volatility']:.2%} / {w['benchmark_volatility']:.2%}",
                     (f"{w['estimated_weeks']} weeks, at most "
                     f"{w['max_estimated_share']:.1%} of the value")])
        notes.append(
            f"<li>{_e(label)}: the mean weekly return difference is "
            f"{_pct(test['difference_a_year'])} a year &plusmn; "
            f"{_pct(test['error_a_year'], False)} (Newey-West, {test['lag']} lags, "
            f"{test['n']} weekly observations, p {test['p']:.2f}): {_judge(test['p'])}. "
            f"The gap in risk-adjusted return, and so in M2, tested on the Sharpe ratios "
            f"(p {test['sharpe_p']:.2f}): {_judge(test['sharpe_p'])}. Weeks with a negative "
            f"risk-free rate in this window: {test['negative_rate_weeks']}.</li>")
    short = [w for w in data.portfolio["m2"] if w["weeks"] < w["requested"]]
    return (
        "<h2>Return and risk</h2>"
        + _table(["Window", "M2", "Book", "Index", "Risk free",
                  "Weekly volatility book / index", "Estimated"], rows)
        + "<p><small>Returns and M2 are cumulative over the window, not a year.</small></p>"
        + (f"<p>Fewer weeks than asked in {len(short)} window(s).</p>" if short else "")
        + "<h2>Signal or noise</h2><ul>" + "".join(notes) + "</ul>"
        "<p>The windows overlap, so they are not independent evidence.</p>")


def _factor_section(data: RunData) -> str:
    result = data.portfolio.get("factors")
    head = "<h2>Factor exposure</h2>"
    if not result or result.get("status") != "ok":
        status = (result or {}).get("status", "not computed")
        return f"{head}<p>{_e(scrub(status, data.amounts))}</p>"
    rows = []
    for label, key in (("All weeks", "book"), ("Without estimated weeks", "book_without_estimates")):
        r = result[key]
        if r["status"] != "ok":
            rows.append([label, f"{r['status']} ({r.get('weeks', 0)} weeks)"] + [""] * 8)
            continue
        short = " (below the 52-week minimum)" if r.get("below_minimum") else ""
        alpha = r["alpha"]
        rows.append([f"{label}<br><small>{r['start']} to {r['end']}</small>",
                     f"{r['weeks']}{short}",
                     (f"{_pct(alpha['times_52'])} &plusmn; "
                     f"{_pct(alpha['standard_error_times_52'], False)}<br>p {alpha['p']:.2f}")]
                    + [f"{b['value']:+.2f} &plusmn; {b['standard_error']:.2f}"
                       for b in r["betas"].values()] + [f"{r['adjusted_r_squared']:.2f}"])
    text = (
        f"<p>Weekly USD returns on Kenneth French's developed-market factors, through "
        f"{_e(result['factors_through'])}; {result['book_weeks_after_factor_data']} later "
        f"week(s) of the book are not covered. {result['book_estimated_weeks']} weeks of the "
        "window rest partly on estimates. The two rows cover different periods, so a difference "
        "between them can come from the period as well as from the estimates.</p>")
    table = _table(["Sample", "Weeks", "Alpha a year (x52) &plusmn; s.e."]
                   + list(FACTOR_NAMES.values()) + ["Adj. R2"], rows)
    differ = loadings_that_differ(result)
    stable = (f"<p>Loadings more than two combined standard errors apart between the two rows: "
              f"{_e(', '.join(differ) or 'none')}.</p>")
    level = result.get("bonferroni_alpha")
    passed = [f"{s} ({h['type']}): {_pct(h['alpha']['times_52'])} &plusmn; "
              f"{_pct(h['alpha']['standard_error_times_52'], False)}"
              for s, h in result["holdings"].items()
              if h["status"] == "ok" and level and h["alpha"]["p"] < level]
    holdings = (
        f"<p>Holdings: {result['holdings_tested']} alphas tested, so only a p below "
        f"{level:.4f} counts. Passing: {'; '.join(passed) or 'none'}.</p>" if level else "")
    skipped = [f"{s}: {h['status'].removeprefix('not computed: ')}"
               for s, h in result["holdings"].items() if h["status"] != "ok"]
    if skipped:
        holdings += (f"<p>Holdings without a factor test: "
                     f"{_e(scrub('; '.join(skipped), data.amounts))}.</p>")
    return (head + text + table + stable + holdings
            + "<p>The alpha of a sector or country fund (an ETF) is a bet on that sector or "
            "country which these six factors do not capture; it is not skill in selection. The "
            "risk-free rate here is French's US T-bill, not the ECB rate of M2.</p>")


def _allocation_section(data: RunData) -> str:
    tested = data.portfolio.get("allocation")
    head = "<h2>Allocation rules, walked forward</h2>"
    if not tested or tested.get("status") != "tested":
        status = (tested or {}).get("status", "not computed")
        return (f"{head}<p>{_e(scrub(status, data.amounts))}. No weight is recommended.</p>")

    def row(name, m, extra):
        return [_e(name), _pct(m["annual_return"]), _pct(m["volatility"], False),
                f"{m['sharpe']:.2f}", _pct(m["max_drawdown"], False)] + extra

    rows = []
    for name, m in tested["rules"].items():
        against = m["deflated_sharpe_vs_equal"]
        rows.append(row(name, m, [f"{m['deflated_sharpe']:.0%}",
                                  "-" if against is None else f"{against:.0%}"]))
    rows.append(row("100% " + data.benchmark["symbol"], tested["benchmark"], ["-", "-"]))
    if tested["weights"]:
        verdict = "".join(
            f"<p>{_e(rule)} passes both tests. Weights at the rebalance of "
            f"{_e(tested['rebalanced'])} (sum {sum(w.values()):.0%}, rounded): "
            + ", ".join(f"{_e(s)} {v:.1%}" for s, v in sorted(w.items(), key=lambda i: -i[1]))
            + "</p>" for rule, w in tested["weights"].items())
    else:
        verdict = "<p><strong>No rule passes: no weight is recommended.</strong></p>"
    return (
        f"{head}<p>{tested['out_of_sample_weeks']} out-of-sample weeks, {_e(tested['start'])} to "
        f"{_e(tested['end'])}, of which {tested['negative_rate_weeks']} with a negative ECB rate, "
        f"which moves the Sharpe ratios. {tested['trials']} variants tried; one built from "
        "today's weights is counted but not reported, being hindsight. The holdings tested are "
        "those held today, chosen with hindsight, so beating the index says little about a "
        "weighting rule.</p>"
        + _table(["Rule", "Return a year", "Volatility", "Sharpe", "Worst fall",
                  "Probability it beats the index (deflated Sharpe)",
                  "Probability it beats equal weight (deflated Sharpe)"], rows) + verdict)


def _forward_section(data: RunData) -> str:
    result = data.portfolio.get("forward")
    head = "<h2>Today's weights, followed forward</h2>"
    if not result:
        return f"{head}<p>Not frozen before this run: nothing to follow yet.</p>"
    if "frozen_close" not in result:
        return f"{head}<p>{_e(scrub(result['status'], data.amounts))}</p>"
    status = scrub(result["status"], data.amounts)
    if result["status"] == "ok":
        body = (f"From the close of {result['frozen_close']} to that of {result['end']}: "
                f"{_pct(result['weights_return'])} against {_pct(result['benchmark_return'])} "
                f"for {data.benchmark['symbol']}. Too short to judge.")
    else:
        body = f"Frozen on the close of {result['frozen_close']}: {status}."
    notes = []
    if result.get("book_changed"):
        notes.append("The book has changed since.")
    if result.get("missing"):
        notes.append(f"No price for {', '.join(result['missing'])}; the figure covers "
                     f"{result['covered_weight']:.0%} of the weight.")
    return f"{head}<p>{_e(body)} {_e(' '.join(notes))}</p>"


def _holdings_section(data: RunData) -> str:
    if data.portfolio_only or not data.holdings:
        return ("<h2>Holdings</h2><p>This run held no research, so no holdings table is "
                "given.</p>")
    rows = [[f"{_e(h['symbol'])}<br><small>{_e(h['name'])}</small>", f"{h['weight']:.1%}",
             "unknown" if h["verdict"] is None else f"{_e(h['verdict'])} {h['score']:+.2f}",
             _e(scrub(h["thesis"] or "unknown", data.amounts))] for h in data.holdings]
    if data.cash_weight is not None:
        rows.append(["Cash", f"{data.cash_weight:.1%}", "-", "-"])
    total = sum(h["weight"] for h in data.holdings) + (data.cash_weight or 0.0)
    rows.append(["Total (rounded)", f"{total:.1%}", "", ""])
    return (
        "<h2>Holdings</h2><p>Current weights, not a recommendation. Model verdicts are readings "
        "of a scoring model (-1 to +1), not recommendations; their predictive value is not "
        "established.</p>"
        + _table(["Holding", "Current weight", "Model verdict", "Thesis check"], rows))


def _caveats(data: RunData) -> str:
    portfolio = data.portfolio
    items = [
        "Fundamentals come from Yahoo as they are today, so a run cannot be backdated.",
        (f"{len(portfolio.get('estimated', []))} instrument(s) have no price history and are "
        "carried at the owner's own last trade price, which can be long out of date."),
        (f"{len(portfolio.get('unavailable', []))} instrument(s) without a price and without "
        "an estimate."),
    ]
    for name, value in portfolio.get("rules", {}).items():
        shown = ("yes" if value else "NO") if isinstance(value, bool) else str(value)
        items.append(f"Check - {name}: {shown}.")
    items += [f"Run warning: {scrub(w, data.amounts)}" for w in data.warnings]
    return "<h2>Caveats</h2><ul>" + "".join(f"<li>{_e(i)}</li>" for i in items) + "</ul>"


def conclusion(data: RunData, tests: list[dict]) -> list[str]:
    """Fixed rules, condition by condition. The sign of M2 alone decides nothing."""
    out = []
    for test in tests:
        out.append(f"Over {test['window']['weeks']} weeks the book's return against the index "
                   f"{_verdict(test['p'])}; the risk-adjusted difference "
                   f"{_verdict(test['sharpe_p'])}.")
    result = data.portfolio.get("factors") or {}
    if result.get("status") == "ok" and result["book"].get("status") == "ok":
        alpha = result["book"]["alpha"]
        findable = 2.8 * alpha["standard_error_times_52"]
        if alpha["p"] >= LEVEL:
            out.append("No return beyond the six factors can be shown. The test would have "
                       f"found, four times in five, only about {_pct(findable, False)} a year.")
        else:
            out.append(f"A return beyond the factors of {_pct(alpha['times_52'])} a year passes "
                       "one test; it is not proof of skill.")
        differ = loadings_that_differ(result)
        if differ:
            out.append(f"The factor profile is not stable: {', '.join(differ)} differ(s) between "
                       "all weeks and the weeks without estimates.")
    else:
        out.append("The factor exposure was not computed.")
    tested = data.portfolio.get("allocation") or {}
    if tested.get("status") == "tested" and tested["weights"]:
        out.append(f"Passing both allocation tests: {', '.join(tested['weights'])}.")
    else:
        out.append("No allocation rule is shown to be better: no weight is recommended.")
    share = tests[0]["window"]
    out.append(f"{share['estimated_weeks']} of {share['weeks']} weeks rest partly on estimated "
               "values; read the history with that in mind.")
    return out


def self_check(data: RunData, tests: list[dict], body: str) -> list[tuple[str, str, str]]:
    """(criterion, PASS/FAIL/NOT GRADED, reason) over the note's own text."""
    def grade(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    inside = sum(_in_noise(t["p"]) + _in_noise(t["sharpe_p"]) for t in tests)
    # Judged where the differences are tested, not by the words anywhere in the note.
    tested_part = body.partition("<h2>Signal or noise</h2>")[2].partition("<h2>")[0]
    tested = data.portfolio.get("allocation") or {}
    sums = [sum(w.values()) for w in (tested.get("weights") or {}).values()]
    if data.holdings and not data.portfolio_only:
        sums.append(sum(h["weight"] for h in data.holdings) + (data.cash_weight or 0.0))
    probabilities = [v for m in (tested.get("rules") or {}).values()
                     for v in (m["deflated_sharpe"], m["deflated_sharpe_vs_equal"])
                     if v is not None]
    headings = re.findall(r"<h2>(.*?)</h2>", body)
    return [
        ("Every weight or pick comes from a walk-forward", "NOT GRADED",
         "rule weights come from the walk-forward by construction; holdings are facts"),
        ("Differences inside the noise are called noise",
         grade(tested_part.count(NOISE) == inside), f"{inside} such difference(s)"),
        ("Probabilities and weights add up",
         grade(all(abs(s - 1) < 0.01 for s in sums)
               and all(0 <= v <= 1 for v in probabilities)),
         f"{len(sums)} weight total(s), {len(probabilities)} probabilities"),
        ("Negative rates are flagged when they move a Sharpe ratio",
         grade(body.count("negative risk-free rate in this window") == len(tests)),
         "counted for every window"),
        ("The conclusion is last", grade(bool(headings) and headings[-1] == "Conclusion"),
         "by section order"),
        ("No amounts", grade(not note_data.find_amounts(re.sub(r"<[^>]+>", " ", body),
                                                       data.amounts)),
         "currency amounts, the run's amounts and local paths searched"),
    ]


def _appendix(data: RunData, checks: list[tuple[str, str, str]]) -> str:
    rows = [[_e(c), g, _e(r)] for c, g, r in checks]
    evals = data.evals
    if evals:
        other = "" if evals["commit"] == data.git_commit else (
            f" The run used code at {data.git_commit}, so these grades are of other code.")
        latest = (
            f"<p>Latest evals ({_e(evals['date'])}, code at {_e(evals['commit'])}): "
            f"{_e(evals['result'])} {_e('; '.join(evals['criteria']))}. They grade stock "
            f"reports, not this note or the portfolio figures.{_e(other)}</p>")
    else:
        latest = "<p>No eval results were found.</p>"
    return (
        "<h2>Appendix: checks</h2><p>A self-check by the generator against criteria that are "
        "still drafts, not an independent grade.</p>"
        + _table(["Criterion", "Grade", "Reason"], rows) + latest)


def _macro_section(data: RunData) -> str:
    if not data.macro:
        return "<h2>Macro backdrop</h2><p>This run held no macro figures.</p>"
    return ("<h2>Macro backdrop</h2><p>Part of each verdict since model 7.0.0, with weight "
            "0.4 and untested thresholds; it moves every holding the same way.</p>"
            + macro.table_html(data.macro))


def render(data: RunData) -> str:
    tests = difference_tests(data)
    title = f"The book vs 100% {data.benchmark['symbol']} ({data.benchmark['name']})"
    sections = (_compared(data) + _performance(data, tests) + _macro_section(data)
                + _factor_section(data)
                + _allocation_section(data) + _forward_section(data) + _holdings_section(data)
                + _caveats(data))
    ending = "<h2>Conclusion</h2><ul>" + "".join(
        f"<li>{_e(line)}</li>" for line in conclusion(data, tests)) + "</ul>"
    checks = self_check(data, tests, sections + ending)
    failed = [c for c, grade, _ in checks if grade == "FAIL"]
    if failed:
        raise NoteError(f"the note fails its own check: {', '.join(failed)}")
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{_e(title)}</title><style>{_STYLE}</style></head><body>"
        f"<h1>{_e(title)}</h1><p><small>Run of {_e(data.run_date)}, model "
        f"{_e(data.model_version)}. Private: for the owner and invited analysts. "
        f"Percentages only. {NOT_ADVICE}</small></p>"
        # The appendix comes before the conclusion: the conclusion is last.
        + sections + _appendix(data, checks) + ending + "</body></html>")
    text = re.sub(r"<style>.*?</style>", " ", page, flags=re.DOTALL)
    leaked = note_data.find_amounts(re.sub(r"<[^>]+>", " ", text), data.amounts)
    if leaked:
        raise NoteError(f"the note would show {len(leaked)} amount(s) or path(s); not written")
    return page


def edge_pdf(page: Path, target: Path) -> None:
    """Print with headless Microsoft Edge. No header or footer: the footer would
    print the local path."""
    edge = next((p for p in _EDGE if Path(p).exists()), None) or shutil.which("msedge")
    if not edge:
        raise NoteError("Microsoft Edge was not found; the HTML is written, no PDF")
    with tempfile.TemporaryDirectory(prefix="nova-edge-", ignore_cleanup_errors=True) as profile:
        printed = Path(profile) / PDF_NAME
        subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={printed}",
                        page.resolve().as_uri()],
                       check=True, timeout=120, capture_output=True)
        if not printed.exists() or printed.stat().st_size == 0:
            raise NoteError("Edge produced no PDF; the HTML is written")
        shutil.copyfile(printed, target)


def write(folder: str | Path, printer: Callable[[Path, Path], None] = edge_pdf,
          evals_dir: Path | None = None) -> tuple[Path, Path]:
    folder = Path(folder)
    data = note_data.load(folder)  # nothing is written into a folder that is refused
    if evals_dir is not None:
        note_data.copy_evals(folder, Path(evals_dir))
        data = note_data.load(folder)
    page = render(data)
    html_path, pdf_path = folder / HTML_NAME, folder / PDF_NAME
    # An old PDF must not sit beside a new page if printing fails.
    if pdf_path.exists():
        os.remove(pdf_path)
    atomic_write_text(html_path, page)
    printer(html_path, pdf_path)
    return html_path, pdf_path
