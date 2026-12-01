"""What-if simulations, on request only. Private: written under data/book/.

Never called by the pipeline, the desk note or the evals: applying today's
weights to the past is hindsight, which those must not show. The first scenario
(the same deposits into the index) picks nothing with hindsight; the others do.

Pure functions here; prices and files are handled by whatif.py (the CLI).
"""

from __future__ import annotations

import math
from html import escape

import numpy as np
import pandas as pd

from backtests import monte_carlo

BLOCK_WEEKS = 6
HORIZON_WEEKS = 52
MIN_WEEKS = 104
PATHS = 20_000
SEED = 7
PERCENTILES = (5, 25, 50, 75, 95)


class WhatIfError(ValueError):
    """The simulation cannot be run without inventing something."""


def _price(series: pd.Series, day: pd.Timestamp) -> float:
    """The first close on or after `day` (money buys at the next close), else the last."""
    later = series[day:]
    return float(later.iloc[0] if len(later) else series.iloc[-1])


def replay_flows(flows: list[tuple[pd.Timestamp, float]], index: pd.Series,
                 end: pd.Timestamp) -> dict:
    """Every deposit buys units of `index` (a daily EUR value series) at once;
    a withdrawal sells them. More than is there is taken out only as far as it
    goes, and reported."""
    units, short = 0.0, 0.0
    for day, amount in sorted(flows):
        if day > end:
            continue
        if day < index.index[0]:
            raise WhatIfError(f"no value on {day.date()}: the series starts later")
        price = _price(index, day)
        change = amount / price
        if units + change < 0:
            short += -(units + change) * price
            change = -units
        units += change
    return {"end_value": units * _price(index[:end], end), "short": short}


def money_weighted_return(flows: list[tuple[pd.Timestamp, float]], end_value: float,
                          end: pd.Timestamp) -> float:
    """The yearly rate at which the dated flows grow to `end_value` (XIRR)."""
    dated = [(day, amount) for day, amount in flows if day <= end]
    if not dated or end_value <= 0:
        return float("nan")

    def gap(rate: float) -> float:
        return sum(a * (1 + rate) ** ((end - d).days / 365.25) for d, a in dated) - end_value

    low, high = -0.99, 10.0
    if gap(low) * gap(high) > 0:
        return float("nan")
    for _ in range(200):
        middle = (low + high) / 2
        if gap(low) * gap(middle) <= 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def weekly_mix(returns: pd.DataFrame, weights: dict[str, float]) -> tuple[pd.Series, pd.Series]:
    """Weekly return of the weights rebalanced each week, and the share of the
    weight that had a price; a missing holding's share is spread over the rest."""
    held = pd.Series(weights, dtype=float).reindex(returns.columns).fillna(0.0)
    present = returns.notna().mul(held, axis=1)
    coverage = present.sum(axis=1) / held.sum()
    total = present.sum(axis=1)
    mix = (returns.fillna(0.0) * present).sum(axis=1) / total.where(total > 0)
    return mix.dropna(), coverage


def bought_and_held(prices: pd.DataFrame, weights: dict[str, float], start: pd.Timestamp,
                    end: pd.Timestamp) -> dict:
    """The weights bought once at `start` and left to drift. `prices` are daily or
    weekly EUR values. A holding without a price at the start: not available."""
    window = prices[list(weights)].loc[:end]
    before = window.loc[:start]
    missing = sorted(s for s in weights if before[s].dropna().empty)
    if missing:
        return {"status": "niet beschikbaar", "missing": missing}
    base = before.ffill().iloc[-1]
    path = window.loc[start:].ffill() / base
    share = pd.Series(weights, dtype=float)
    value = path.mul(share / share.sum(), axis=1).sum(axis=1)
    value = pd.concat([pd.Series([1.0], index=[before.index[-1]]), value[value.index > start]])
    return {"status": "ok", "return": float(value.iloc[-1] - 1),
            "worst_fall": float((value / value.cummax() - 1).min())}


def shift_mean(returns: pd.Series, target_mean_log: float) -> pd.Series:
    """The same weeks with their mean log return replaced."""
    logs = np.log1p(returns)
    return np.expm1(logs - logs.mean() + target_mean_log)


def _years(returns: pd.Series, paths: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Drawn years: each one's return at the end and its deepest fall on the way."""
    sample = returns.dropna()
    if len(sample) < MIN_WEEKS:
        raise WhatIfError(f"only {len(sample)} weeks with every holding; {MIN_WEEKS} needed")
    drawn = monte_carlo.resample_returns(sample.to_numpy(), paths, HORIZON_WEEKS,
                                         block_size=BLOCK_WEEKS, seed=seed)
    wealth = np.cumprod(1 + drawn, axis=1)
    falls = (wealth / np.maximum.accumulate(np.maximum(wealth, 1.0), axis=1) - 1).min(axis=1)
    return wealth[:, -1] - 1, falls


def year_ahead(returns: pd.Series, paths: int = PATHS, seed: int = SEED) -> dict:
    """Block bootstrap of the weekly returns of the mix over 52 weeks. It can
    never draw a week worse than the sample holds."""
    final, falls = _years(returns, paths, seed)
    return {"percentiles": {p: float(np.percentile(final, p)) for p in PERCENTILES},
            "chance_of_loss": float((final < 0).mean()),
            "chance_of_fall_20": float((falls <= -0.20).mean())}


def limit_odds(returns: pd.Series, max_fall: float, paths: int = PATHS,
               seed: int = SEED) -> dict:
    """How often a drawn year breaks the limit, read both ways: a fall that deep
    at any point from the highest value so far, or the year ending that far down.
    Weekly steps, so a fall inside a week is missed."""
    final, falls = _years(returns, paths, seed)
    return {"on_the_way": float((falls <= -max_fall).mean()),
            "at_the_end": float((final <= -max_fall).mean())}


def risk_shares(returns: pd.DataFrame, weights: dict[str, float]) -> dict:
    """Each holding's part of the mix's variance: weight x covariance with the mix
    / variance of the mix. The parts add to one; a hedge has a negative part."""
    sample = returns[list(weights)].dropna()
    share = pd.Series(weights, dtype=float)
    share = share / share.sum()
    cov = sample.cov()
    with_mix = cov.dot(share)
    variance = float(share.dot(with_mix))
    if len(sample) < 2 or not variance > 0:
        raise WhatIfError("the mix has no measurable risk")
    return {"volatility": math.sqrt(variance * 52), "weeks": len(sample),
            "holdings": {s: {"weight": float(share[s]),
                             "volatility": float(math.sqrt(cov.loc[s, s] * 52)),
                             "risk_share": float(share[s] * with_mix[s] / variance)}
                         for s in weights},
            "correlations": sample.corr()}


def daily_returns(levels: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close returns on the union of trading days. A market that was
    closed shows 0 that day and the whole move the next."""
    return levels.sort_index().ffill().pct_change(fill_method=None)


def on_days(returns: pd.Series, days: pd.Index) -> pd.Series:
    """Daily returns laid on a wider calendar. An added day after the first
    figure is a closed market, so 0; before it there is still nothing."""
    out = returns.reindex(days)
    first = returns.first_valid_index()
    if first is not None:
        out[(out.index > first) & ~out.index.isin(returns.index)] = 0.0
    return out


def day_limits(returns: pd.DataFrame, weights: dict[str, float], max_day_loss: float) -> dict:
    """Days on which today's mix, or one holding, lost the limit or more. The
    closes are of different hours, so the figures for the mix are approximate."""
    complete = returns[list(weights)].dropna()
    if complete.empty:
        raise WhatIfError("no day on which every holding has a price")
    share = pd.Series(weights, dtype=float)
    mix = complete.dot(share / share.sum())
    wealth = np.concatenate([[1.0], np.cumprod(1 + mix.to_numpy())])
    return {
        "start": str(complete.index[0].date()), "end": str(complete.index[-1].date()),
        "days": len(mix), "breaches": int((mix <= -max_day_loss).sum()),
        "worst_day": float(mix.min()), "worst_day_on": str(mix.idxmin().date()),
        "worst_fall": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
        "holdings": {s: {"breaches": int((complete[s] <= -max_day_loss).sum()),
                         "worst_day": float(complete[s].min())} for s in weights},
    }


def splice(own: pd.Series, proxy: pd.Series, switch: pd.Timestamp) -> pd.Series:
    """Weekly returns: the proxy's before `switch`, the holding's own from then on.
    Returns are joined, never prices."""
    return pd.concat([proxy[proxy.index < switch], own[own.index >= switch]]).sort_index()


# --------------------------------------------------------------------------
# The page (Dutch, for the owner only)
# --------------------------------------------------------------------------

_STYLE = """body{font-family:Segoe UI,Arial,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;margin:.5rem 0}th,td{border:1px solid #bbb;padding:.3rem .6rem;text-align:right}
th:first-child,td:first-child{text-align:left}.warn{border:2px solid #b45309;padding:.7rem}"""


def _pct(value) -> str:
    return "onbekend" if value is None or not math.isfinite(value) else f"{value:+.1%}"


def _share(value: float) -> str:
    return f"{value:.0%}" if math.isfinite(value) else "onbekend"


def _eur(value) -> str:
    return f"&euro; {value:,.0f}".replace(",", ".")


def _table(head: list[str], rows: list[list[str]]) -> str:
    return ("<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
            + "</table>")


def _risk_section(result: dict) -> str:
    risk = result.get("risk")
    if risk is None:
        return ""
    parts = risk["holdings"]
    order = sorted(parts, key=lambda s: parts[s]["risk_share"], reverse=True)
    rows = [[escape(s), f"{parts[s]['weight']:.1%}", f"{parts[s]['volatility']:.0%}",
             f"{parts[s]['risk_share']:.1%}"] for s in order]
    matrix = risk["correlations"]
    grid = [[escape(a)] + ["-" if a == b else _two(matrix.loc[a, b]) for b in order]
            for a in order]
    return (
        "<h2>5. Waar zit het risico</h2>"
        f"<p>{risk['weeks']} weken waarin elke positie een koers had, in euro. Je mix van "
        f"vandaag schommelde {risk['volatility']:.0%} per jaar. &quot;Deel van het risico&quot; "
        "telt op tot 100%: is het groter dan het gewicht, dan voegt die positie meer risico toe "
        "dan haar omvang doet vermoeden.</p>"
        + _table(["Positie", "Gewicht", "Schommeling per jaar", "Deel van het risico"], rows)
        + "<p>Samenhang tussen weekrendementen: 1 is altijd samen, 0 los van elkaar.</p>"
        + '<div style="overflow-x:auto">' + _table([""] + [escape(s) for s in order], grid)
        + "</div>")


def _limit_section(result: dict) -> str:
    limits = result.get("limits")
    if limits is None:
        return ("<h2>6. Je grenzen</h2><p>Geen grenzen ingesteld "
                "(data/book/risk_limits.yaml).</p>")
    out = [("<h2>6. Je grenzen</h2><p><b>Achteraf gekozen mix:</b> dit zegt hoe je mix van "
            "vandaag zich gedroeg, niet wat jij echt hebt meegemaakt.</p>")]
    day = limits.get("day")
    if day:
        out.append(
            f"<p>Grens per dag: {day['limit']:.0%}. Van {day['start']} tot {day['end']} "
            f"({day['days']} dagen) verloor de hele mix dat of meer op {day['breaches']} dag(en). "
            f"Ergste dag: {_pct(day['worst_day'])} op {day['worst_day_on']}. Ergste daling vanaf "
            f"een top: {_pct(day['worst_fall'])}. Bij benadering: de beurzen sluiten op "
            "verschillende uren.</p>")
        rows = [[escape(s), str(h["breaches"]), _pct(h["worst_day"])]
                for s, h in sorted(day["holdings"].items(),
                                   key=lambda item: item[1]["worst_day"])]
        out.append(_table(["Losse positie", "Dagen over de grens", "Ergste dag"], rows))
    odds = limits.get("year")
    if odds:
        rows = [[escape(name), f"{o['on_the_way']:.1%}", f"{o['at_the_end']:.1%}"]
                for name, o in odds["odds"].items()]
        out.append(
            f"<p>Grens voor de daling: {odds['limit']:.0%}, een jaar vooruit (zelfde methode als "
            "deel 4, weekstappen, dus eerder te laag dan te hoog).</p>"
            + _table(["Aangenomen gemiddelde", "Ergens in het jaar zo ver onder de top",
                      "Aan het eind zo veel lager dan nu"], rows))
    return "".join(out)


def _two(value: float) -> str:
    return f"{value:.2f}" if math.isfinite(value) else "onbekend"


def page(result: dict) -> str:
    real, flows = result["real"], result["flows"]
    rows = [["Wat er echt gebeurde", _eur(real["end_value"]), _pct(real["xirr"])]]
    rows += [[escape(name), _eur(r["end_value"]), _pct(r["xirr"])] for name, r in flows.items()]
    shortfalls = [f"{name}: opname groter dan de waarde, {_eur(r['short'])} niet opgenomen"
                  for name, r in flows.items() if r["short"] > 0.5]
    held = [[f"{years} jaar geleden"] + (
        [_pct(r["return"]), _pct(r["worst_fall"]), _pct(b["return"]), _pct(b["worst_fall"])]
        if r["status"] == "ok" else
        [f"niet beschikbaar ({escape(', '.join(r['missing']))})", "", "", ""])
        for years, (r, b) in result["held"].items()]
    ahead = [[escape(name)] + [_pct(v["percentiles"][p]) for p in PERCENTILES]
             + [f"{v['chance_of_loss']:.0%}", f"{v['chance_of_fall_20']:.0%}"]
             for name, v in result["ahead"].items()]
    proxies = "".join(f"<li>{escape(p)}</li>" for p in result["proxies"]) or "<li>geen</li>"
    return (
        '<!doctype html><html lang="nl"><head><meta charset="utf-8"><title>Wat als</title>'
        f"<style>{_STYLE}</style></head><body><h1>Wat als: simulaties van je portefeuille</h1>"
        '<p class="warn"><b>Let op: dit is achteraf kijken.</b> Je huidige aandelen koos je met '
        "kennis van wat er al gebeurd was. Alles wat je huidige mix op het verleden toepast, "
        "ziet er daardoor te mooi uit. Alleen &quot;dezelfde stortingen in de index&quot; heeft "
        "dat probleem niet. Geen advies, en niet bedoeld om te delen.</p>"
        f"<p>Koersen tot {escape(result['end'])}. Mix: je gewichten van die dag. Zonder kosten, "
        "belasting en wisselkoersopslag.</p>"
        "<h2>1 en 2. Dezelfde stortingen en opnames, op dezelfde dagen</h2>"
        "<p>De simulatie belegt elke storting meteen; bij de index op het volgende dagslot, bij "
        "de mix op de weekkoers van de vrijdag, dus de timing verschilt iets. Je echte portefeuille hield soms cash aan "
        "(die zit in de echte eindwaarde). Rendement per jaar is gewogen naar je geldstromen. "
        f"De mix wordt wekelijks teruggezet naar de gewichten, zonder kosten. Laagste dekking: "
        f"{_share(result['coverage_min'])} van de mix had in die week een koers.</p>"
        + _table(["Scenario", "Eindwaarde", "Rendement per jaar"], rows)
        + "".join(f"<p>{s}</p>" for s in shortfalls)
        + "<h2>3. Je mix van vandaag, toen in een keer gekocht en vastgehouden</h2>"
        "<p>Achteraf gekozen. De gewichten verschuiven mee met de koersen. De ergste daling is "
        "gemeten op weekslot en dus kleiner dan het echte dieptepunt.</p>"
        + _table(["Gekocht", "Rendement mix", "Ergste daling mix", "Rendement index",
                  "Ergste daling index"], held)
        + "<h2>4. Een jaar vooruit</h2>"
        f"<p>{PATHS:,} mogelijke jaren, getrokken uit {result['sample_weeks']} weken waarin "
        "elke positie een koers had, in blokken van zes weken. Doordat hele weken van de mix "
        "worden getrokken, zit de samenhang tussen je posities erin. Een week slechter dan de "
        "ergste uit die periode kan niet voorkomen. Het gemiddelde bepaalt de uitkomst sterk: "
        "dat uit je eigen mix is achteraf te rooskleurig, ook dat van de index komt uit een "
        "mogelijk gunstige periode.</p>"
        + _table(["Aangenomen gemiddelde", "Slecht (5%)", "25%", "Midden", "75%", "Goed (95%)",
                  "Kans op verlies", "Kans op daling van 20%"], ahead)
        + _risk_section(result) + _limit_section(result)
        + f"<h2>Vervangende noteringen</h2><ul>{proxies}</ul></body></html>")
