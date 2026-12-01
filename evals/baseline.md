# Eval results 2026-12-01 13:52

Commit: `f2ad87b`

**10 of 10 graded checks pass.** Not counted: 0 NOT GRADED, 0 ERROR, 0 SKIPPED.

- numbers_match: 2 of 2 pass
- missing_is_unknown: 2 of 2 pass
- peer_count: 1 of 1 pass
- verdict_change: 5 of 5 pass

| Case | Criterion | Grade | Expected | Reason |
|---|---|---|---|---|
| mp_macro_leg | numbers_match | PASS | PASS | 5 labelled value(s) match |
| mp_macro_leg | verdict_change | PASS | PASS | the report lists what would break the case |
| mp_no_insider_rows | missing_is_unknown | PASS | PASS | insider reads as unknown |
| mp_no_insider_rows | verdict_change | PASS | PASS | the report lists what would break the case |
| mp_partial_day_volume | missing_is_unknown | PASS | PASS | volume reads as unknown |
| mp_partial_day_volume | verdict_change | PASS | PASS | the report lists what would break the case |
| mp_two_peer_forward_pe | peer_count | PASS | PASS | every forward_pe comparison states 2 peer(s) |
| mp_two_peer_forward_pe | verdict_change | PASS | PASS | the report lists what would break the case |
| twl_company_buyback | numbers_match | PASS | PASS | 1 labelled value(s) match |
| twl_company_buyback | verdict_change | PASS | PASS | the report lists what would break the case |

Model 8.0.0. `mp_macro_leg` rests on a capture that records the macro answers;
captures are local and not in the repository, so the case is SKIPPED elsewhere.
The older captures hold no macro figures and show that leg as unknown. One macro
read applies to every ticker, so it moves all verdicts together.
