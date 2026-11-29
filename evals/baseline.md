# Eval results 2026-11-28 15:34

Commit: `a8965dc`

**8 of 8 graded checks pass.** Not counted: 0 NOT GRADED, 0 ERROR, 0 SKIPPED.

- numbers_match: 1 of 1 pass
- missing_is_unknown: 2 of 2 pass
- peer_count: 1 of 1 pass
- verdict_change: 4 of 4 pass

| Case | Criterion | Grade | Expected | Reason |
|---|---|---|---|---|
| mp_no_insider_rows | missing_is_unknown | PASS | PASS | insider reads as unknown |
| mp_no_insider_rows | verdict_change | PASS | PASS | the report lists what would break the case |
| mp_partial_day_volume | missing_is_unknown | PASS | PASS | volume reads as unknown |
| mp_partial_day_volume | verdict_change | PASS | PASS | the report lists what would break the case |
| mp_two_peer_forward_pe | peer_count | PASS | PASS | every forward_pe comparison states 2 peer(s) |
| mp_two_peer_forward_pe | verdict_change | PASS | PASS | the report lists what would break the case |
| twl_company_buyback | numbers_match | PASS | PASS | 1 labelled value(s) match |
| twl_company_buyback | verdict_change | PASS | PASS | the report lists what would break the case |
