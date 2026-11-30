# The Nova research pipeline

How the separate tools in this repo become one weekly pipeline for Nova's
portfolio, and how its output is graded. This file is the contract: each stage
lists what it reads and what it writes. Code follows it phase by phase; a
phase starts only after the owner's OK on the previous one.

Status (2026-11-29): P0, P1a, P1b and P3a-e built; P2 done; shortened
sessions are in the calendars for NYSE and LSE (not Euronext, and not in the
scoring model's volume rule); P4 deferred. Nothing exists as code unless marked
**built** or listed here.

## 1. Why a pipeline

Today each part runs on its own:

| Part | Command | Output | Status |
|---|---|---|---|
| Per-stock research and score | `research.py` | `reports/<SYM>.html`, snapshot row | **built** |
| Correlation, rolling statistics, tests | `correlation.py` | `correlation_reports/*.html` | **built** |
| Walk-forward of signal weights | `optimize.py` | terminal text only | **built** |
| Track record, rescore, backtests | `history.py` | `reports/*.csv/html` | **built** |
| Local web UI | `serve.py` | same as `research.py` | **built** |
| Desk note (PDF) | none in the repo | made by hand-run scripts | missing |
| Capped M2 against the competition rules | none | none | missing |
| Holdings, entry thesis, exit triggers | none | none | missing |
| Grading of the output itself | none (tests check strings only) | none | missing |

The pipeline runs these in one order on one book, writes one folder per run,
and grades what it produced.

## 2. The rules it works under

### The book (owner, 2026-11-28)

The pipeline runs on the owner's own broker book. It is **not** the competition
portfolio; that one comes later, and the competition rules below do not bind
this book.

- **M2** (formula below) is used as this book's own risk-adjusted measure:
  weekly returns on the Friday close, the last 104 weeks (60 also shown),
  sample standard deviation (ddof=1). With fewer usable weeks the number of
  weeks is shown with the result; nothing is extrapolated.
- **Checks on the book:** only stocks and ETFs, no negative quantity, cash not
  below zero.
- **No watchlist** for now.
- A holding traded on an exchange Yahoo does not quote is priced from another
  listing of the same ISIN, noted in the private book.
- **One snapshot per symbol, date of the close used and model version**, for
  `research.py`, `serve.py` and `pipeline.py` alike: the first stays, and another
  model version is a series of its own. While a session is open nothing is
  recorded for that exchange, since there is no close yet.
- **One stale price stops the run.** A price is stale when more than one
  finished session of its exchange is missing (`config/pipeline.yaml`: closing
  times and holidays per exchange). A single missing session is a warning.
- **P4 is deferred:** it needs the owner's hand labels and an external LLM
  provider, which would receive private portfolio data.

### Competition rules (for the later competition portfolio)

Source: B&R Beurs, Flow Traders Investment Competition rules,
https://bnrbeurs.nl/investment-competition/competition-rules (read 2026-11-27;
the board may change them).

- **Period:** Monday 2 Nov 2026 to Thursday 5 Jul 2027. First investment before
  11 Dec 2026 (rule 6).
- **Ranking:** weekly, computed at the weekend after US close, on the capped M2
  (rules 7, 8.1):

  `M2 = Rf_cml,T + D_T * max( sigma_dB / max(sigma_dD, f), (1/c) * (-D_T / |D_T|) )`

  - `D_T = R_T - Rf_cml,T`: cumulative portfolio return minus the cumulative
    risk-free return, rolled over weekly.
  - `sigma_dB`, `sigma_dD`: standard deviation of the weekly excess returns of
    the benchmark and of the portfolio.
  - `f = 0.002` (volatility floor), `c = 3` (cap).
  - Read: when `D_T > 0` the second term (-1/3) never wins, so the excess
    return is rescaled to the benchmark's volatility. When `D_T < 0` the
    multiplier is `max(sigma_dB / max(sigma_dD, f), 1/3)`: the shortfall is
    scaled by the same volatility ratio, so a book calmer than the benchmark
    has its shortfall amplified, and 1/3 is only the floor. `f` floors the
    portfolio's weekly volatility at 0.002, so a near-cash book cannot blow up
    the ratio.
  - `D_T = 0` makes `-D_T/|D_T|` 0/0; the term it multiplies is then 0, so
    `M2 = Rf_cml,T`. The calculator handles this case explicitly.
- **Benchmark:** iShares MSCI World EUR Hedged UCITS ETF (rule 8.2), Yahoo
  `IWDE.AS`.
- **Risk-free rate:** German government yield matching 9 months (rule 8.3). No
  exact German 9-month series was found in the vetted sources; the owner chose
  the ECB 9-month AAA euro-area spot rate (`ecb` in
  `config/allowed_sources.yaml`, 2026-11-10).
- **Weekly return:** chained, with deposits and withdrawals taken out (rule 9).
  Broker trading-cost credits do not count (rule 12).
- **Instruments:** buying stocks, ETFs, turbos, calls and puts (rule 17). Never
  writing options, no CFDs, no more than 100% of capital: no leverage, no naked
  shorts, no credit line (rules 16.3, 17).
- **Not stated in the rules:** position or concentration limits, a minimum
  number of holdings. Nova's own limits, if any, come from the owner; none are
  assumed here.
- **Open for the competition portfolio:** whether the board measures
  volatility the same way as above (the lookback and sample or population
  standard deviation).
- **Penalty:** a late weekly portfolio update costs 1.5 points of M2 (rule 19).

## 3. Stages

One command, `pipeline.py`, runs the stages in order. A stage that fails
stops the run with a clear message; it never fills in a guess.

### 3a. Book, data check, per-stock research (phase P3a)

- **Reads** `config/nova_book.yaml` (private, gitignored): per position the
  symbol, instrument type, quantity, currency, entry date and price, and the
  entry thesis (catalysts, what would prove it wrong, exit levels `below` and
  `above` in the position's currency). Also cash, deposits and withdrawals per
  date. An unverified symbol, a duplicate or a non-positive quantity stops.
- **Data check:** prices are fresh (rule in section 2); an FX rate exists and is
  fresh for every non-EUR currency (pence, `GBp`, handled explicitly); the
  currency Yahoo reports equals the book's; a non-positive price stops. Gaps and
  large daily moves are listed. Sources are named in the manifest.
- **Per-stock research:** `agents.research_report.analyze` for every holding,
  saved through `report_archive.save_report`. `common/locking.py` is the
  cross-process lock on the snapshot store and the report files; every writer
  takes it. A holding without a peer comparison (ETFs) gets a report but no
  snapshot, and is listed as such.
- **Order of a run.** Phase A, inside the capture: data check and every
  analysis; no history is written. Phase B, only if all of A succeeded: save
  reports and snapshots, then write the manifest with `complete: true`. An
  analyst that fails inside a report counts as a failure of A. Any
  failure leaves `complete: false` with a list of what was written. An existing
  snapshot of the day is named as such, never claimed by the run.
- **Thesis check:** exit levels are tested against the last close. Free-text
  catalysts and "proves it wrong" are shown as not machine-checkable; a missing
  thesis reads "no thesis stored". The stored thesis is shown next to the
  current report's, never over it.
- **Writes** `runs/YYYY-MM-DD/` (`-2`, `-3` for later runs; never overwritten)
  with `manifest.json`, `inputs/`, `index.html` and links to the dated archive
  copies of the reports. `--dry-run` does phase A only, into
  `runs/YYYY-MM-DD-dry/`.

### 3b. Portfolio (phase P3b)

- Reads the broker statement named in the book and
  `config/nova_instruments.yaml` (private): per ISIN the Yahoo listing and its
  currency. The statement's quantities and cash must match the book (cash within
  0.05: DEGIRO leaves cents between its own account and flatex).
- Every run checks each listing against the owner's own trades (within 5% of
  the day's range, in the same currency) and splits. A mismatch stops.
- Weekly values on the last 105 Fridays closed by 22:00 Amsterdam and covered by
  the book. Deposits and withdrawals are external flows (modified Dietz);
  dividends, fees, interest and currency conversions are returns.
- **No price.** An instrument held now without a price stops the run. A sold one
  is carried at the owner's own last trade price only with consent
  (`estimate: true` for that ISIN in the private map). Without it those weeks
  are unavailable and the window starts after the last of them. Each M2 states
  its estimated weeks and the largest estimated share of the value.
- M2 as in section 2, over 104 and 60 weeks, with `exp(r/52) - 1` as the weekly
  risk-free return (`r`, the ECB 9-month AAA spot rate, is continuously
  compounded). `r` is the rate published up to the Friday that ends the week.
  Benchmark `IWDE.AS`.
- Correlations of the holdings against `IWDE.AS` in EUR
  (`correlations.run_analysis`, weekly, no stale cache). USD holdings carry
  currency risk that the hedged benchmark does not.
- Cash built from the rows must equal the statement's own balance on every
  Friday, and a money row with an unknown wording stops.
- Rule check: the checks of section 2; Fridays with negative cash are counted.
- `risk_read` on the real book: deferred.
- `--portfolio-only` runs the data check and this stage, writes no history, into
  `runs/YYYY-MM-DD-portfolio/`.

### 3c. Allocation rules (phase P3c, correlation plan phase 2)

Equal weight, inverse volatility, Sharpe-weighted (weight in proportion to the
positive part of the trailing Sharpe; equal when none is positive) and today's
weights, each walked forward point in time against 100% `IWDE.AS`. Long only.
**Today's weights are counted as a variant tried but never reported**: applied
to the past they are hindsight. No historical return of today's weights appears
anywhere.
Settings in `config/pipeline.yaml`, section `allocation`.

- **Point in time:** weights set on the first Friday of a month use the 104
  weekly returns up to that Friday and earn from the next week. A holding joins
  once it has 104 weeks. Returns are dividend-adjusted, in EUR.
- **Costs:** 10 bps of the value traded, including the first purchase, which the
  benchmark pays too.
- **Test:** the deflated Sharpe ratio (Bailey and Lopez de Prado 2014) of the
  weekly returns above the benchmark, with the same measure for the trials. The
  trial count includes every variant tried and is declared in config. A p-value
  of the Sharpe difference is reported beside it and is not the gate.
- **No weight is recommended** unless a rule reaches 0.95 both above the
  benchmark and above equal weight on the same holdings: the list was picked with
  hindsight, so beating the index alone says little about the weighting. Equal
  weight is therefore never recommended. Below 52 out-of-sample
  weeks the result is "not enough history".
- The output states the number of weeks, how many had a negative ECB rate, that
  the holdings tested were chosen with hindsight, and that with four alike
  variants the deflation is weak.
- A failure of this stage is shown as "not computed" with the reason; the values,
  M2 and correlations of 3b stand.

**Today's weights, followed forward** (owner, 2026-11-29). The weights of a
complete live run are frozen once, on their close, in a private file
(`data/book/forward_weights.yaml`; delete it by hand to freeze again). Each run
then shows what those weights, bought once and held, have returned since, in EUR
and dividend-adjusted, beside `IWDE.AS`. Nothing before the freeze is shown.

### 3d. Factor decomposition (phase P3d, correlation plan phase 3)

Kenneth French's developed-market factors (market, size, value, profitability,
investment, momentum), in USD, from the two daily files on the allowlist.

- **Weekly:** daily factors and risk-free rate compounded over the days after
  the previous Friday up to and including this one; only complete weeks, a week
  with a missing value is dropped and counted. The rebuilt book is too short
  for monthly returns.
- **Subjects:** the book's actual weekly returns and each holding over up to 5
  years of dividend-adjusted closes. At least 52 weeks, else "not enough
  history". Today's mix is not regressed: that would be its hindsight history.
  A holding whose adjusted history cannot be had is "not computed", named in a
  warning and left out of the family of tests; the others stand. (A holding with
  no price bars at all still stops the portfolio stage.)
- **Estimates:** the book is also regressed without the weeks whose value rests
  on an estimate (either end of the week), shown beside it even below 52 weeks
  (20 at least) and marked so.
- Each alpha is shown with its standard error a year. An ETF's alpha is a sector
  or country bet the factors do not capture, not selection skill.
- **FX:** FRED daily series (Yahoo FX was rejected, see the allowlist); USD
  listings need none; a currency without a series is "not computed". The book's
  EUR values use Yahoo rates, which leaves a small error after conversion.
- **Statistics:** OLS with Newey-West errors (lag `floor(4 (n/100)^(2/9))`),
  Student-t p-values with n-7 degrees of freedom, R2 and adjusted R2, alpha per
  week and times 52. Holding alphas are judged at 0.05 divided by their number
  (Bonferroni); the book is outside that family.
- The output states the last factor week, the weeks lost after it and the
  book's estimated weeks; the manifest records download time, last factor date
  and the hash of each zip. A failure is "not computed"; the rest stands.

### 3e. Desk note (phase P3e)

`desk_note.py <run folder>` writes `desk_note.html` and, with headless Microsoft
Edge, `desk_note.pdf` into that folder. For the owner and invited analysts;
kept local.

- **Percentages only.** The loader hands the renderer no values, quantities,
  prices or thesis levels; currency amounts, the run's amounts and local paths
  in warnings are named as withheld, and a note that would still show one is
  not written.
- **Order:** title "X vs Y", what is compared, return and risk, signal or noise
  (Newey-West p-value and observations; a Sharpe test for the M2 gap), factors,
  allocation rules, followed weights, holdings (research runs only), caveats,
  appendix, and the conclusion last, written by fixed rules.
- Every number comes from the run folder; the latest eval results are copied
  into it first. They grade stock reports, not the note.
- The appendix holds a self-check against the draft desk-note criteria of
  section 4; a failed check stops the note.
- Only a complete run without errors is written up; not a dry run.

### 3f. What-if simulations (owner, 2026-11-29)

It also shows correlations, each holding's share of the mix's variance and, with
private limits (`data/book/risk_limits.yaml`), how often today's mix broke a
daily loss limit and how often a drawn year breaks a fall limit, read both as
a fall on the way and as the year's end. Daily figures mix closing hours, so
they are approximate. A book older than 31 days is refused.

`whatif.py`, run by hand, never by the pipeline, desk note or evals. It writes a
private page under `data/book/simulations/`: the same deposits put into
`IWDE.AS` or into today's mix, that mix bought 1, 3 and 5 years ago, and a year
ahead by block bootstrap. Because it applies today's weights to the past, which
no report may do, it says on the page that this is hindsight.

## 4. Evals: grading the output

Unit tests check that code runs; evals check that the output is research Nova
can act on. The method:

1. **Start from real failures.** Each case is a past mistake or edge case,
   with its origin: *captured* (raw inputs saved at the time) or
   *reconstructed* (a small fixture that reproduces it, origin noted). A case is
   never rebuilt from memory.
2. **Explicit criteria.** Three to five per output type, each a yes/no
   question about something observable.
3. **Binary grades.** PASS or FAIL, each with a one-line reason. No 1-5 scales.
   A check that cannot run is not a grade: NOT GRADED (code cannot judge it),
   ERROR (the replay or check failed) and SKIPPED (the capture is not on this
   machine) are listed apart and left out of the pass rate.
4. **Graders.** Code-based checks first. An LLM judge comes later (owner's
   choice, 2026-11-27). It is used only after it agrees with the owner's own
   PASS/FAIL on a hand-labelled set. Its provider is then added to the
   allowlist like any external source.
5. **Failures first.** The first run is expected to fail on the known bugs.
   That is the baseline. Fix the biggest recurring miss before adding cases.
   A pass rate of 100% means the cases are too easy.

Bugs in one pure function (a misread ratio, a misclassified transaction) are
regression tests in `tests/`, as section 8 of `docs/PROJECT_CONTEXT.md` says.
`evals/` grades whole outputs.

### What exists (phase P1b)

`python -m evals.run` replays each case in `evals/cases/` offline and writes a
results page to `evals/results/` (gitignored). A case is a base capture in
`evals/fixtures/` (gitignored), a committed `case.yaml` naming its origin,
source and expected grades, and optionally an `override.py` that rewrites some
recorded answers.

| Case | Criterion beside "what would change it" |
|---|---|
| `twl_company_buyback` | numbers match |
| `mp_two_peer_forward_pe` | peer count is stated |
| `mp_partial_day_volume` | missing reads as unknown |
| `mp_no_insider_rows` | missing reads as unknown |

Two seed cases fit no confirmed criterion and become regression tests in
`tests/` together with their fix in P2: the "ORD 1P" news search (the report
already says unknown; the search term is wrong) and the MP margin ratio of two
negatives (the owner still has to approve the wording). VMW stays open: no run
shows it. Desk-note and portfolio cases are not graded yet.

The "what would change it" check only looks for listed BREAKS IF conditions,
not for whether they are good ones. The current report template always lists
them, so it passes everywhere; read the pass rate per criterion.

### Output types and criteria

The owner confirmed the stock-report criteria on 2026-11-28; the other two
lists are drafts.

- **Stock report:**
  - Every number in the text matches the computed data.
  - Missing data reads as unknown, never as neutral or as "no activity".
  - Peer comparisons say how many peers they rest on.
  - The verdict states what would change it.
- **Portfolio report:**
  - Statistics are rolling, with the window stated, not a single number.
  - Tests report a p-value and the effective sample size.
  - The book is compared with 100% `IWDE.AS`.
- **Desk note:**
  - Every weight or pick comes from a walk-forward, never from hindsight.
  - Differences inside the noise are called noise.
  - Probabilities and weights add up.
  - Periods of negative rates are flagged when they move a Sharpe ratio.
  - The conclusion is last.

### Seed cases (from past runs and reviews)

| Case | Output | Origin |
|---|---|---|
| TW.L company buybacks counted as insider buys | stock report | run 2026-11-11 |
| News search on the share-class name "ORD 1P" | stock report | run 2026-11-11 |
| MP margin ratio of two negatives read as "less profitable" | stock report | run 2026-11-25 |
| MP forward P/E median from two peers | stock report | run 2026-11-25 |
| Partial intraday volume read as a full day | stock report | run 2026-11-25 |
| No insider rows from yfinance read as no insider activity | stock report | run 2026-11-25 |
| Stale peer VMW | stock report | open question |
| 5/20/70 mix chosen in hindsight; walk-forward never picked it | desk note | review of the 2026-11-11 note |
| Sharpe gaps of 0.02 presented as meaningful (SE about 0.29) | desk note | review of the 2026-11-11 note |
| Negative ECB rates 2015-2022 inflating a cash Sharpe | desk note | review of the 2026-11-11 note |
| Probabilities over 100% | desk note | review of the 2026-11-11 note |
| Single numbers instead of rolling statistics | portfolio report | feedback 2026-11-13 |
| Hardcoded mix instead of an allocation rule | desk note | feedback 2026-11-13 |
| No comparison with a control portfolio | desk note | feedback 2026-11-13 |

The three desk notes in `reports/desk_notes/` are the first graded desk-note
outputs. The list grows to 20-30 cases with misses the owner and Nova members
report.

## 5. Reproducibility and integrity

- **Capture and replay (phase P1a).** Today only prices and earnings are
  cached (`backtests/market_data.py`). Fundamentals, insider rows and news are
  not, so a past run cannot be replayed. A record/replay layer around those
  fetchers saves the raw responses to `runs/DATE/inputs/` or
  `evals/fixtures/`.
- **No fake history.** A replay or eval run never writes persistent history:
  `signal_snapshots`, `snapshot_store`, the report archives, custom peers and
  the study outputs all refuse (`common/run_mode.py`); a test guards this (the
  problem commit f43f6a1 fixed for tests).
- **Manifest per run:** git commit, model version, hashes of the config files,
  and the time of the data per source.
- **Point in time.** yfinance fundamentals are as of today, so a run cannot be
  backdated. The note says so.
- `runs/` is gitignored. The repo sits in OneDrive, which can lock a file
  while syncing; writes retry and then fail with a clear message.

## 6. Phases

Each phase ends with tests, a summary and the owner's OK.

| Phase | Content |
|---|---|
| P0 | Commit correlation phase 1 and this file, staged by name (`.claude/` holds agent worktrees and stays out); add `runs/` to `.gitignore`. |
| P1a | Capture and replay of raw inputs; the no-record guard. |
| P1b | `evals/`: cases, criteria, runner, results page; baseline run. |
| P2 | Fix the failing stock-report cases; owner OKs each rule and threshold; one model bump with a changelog. |
| P3a-e | The stages in section 3, one phase each. |
| P4 | LLM judge, calibrated on the owner's labels. |
