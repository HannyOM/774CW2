# Data card

| | |
|---|---|
| Source | UCI "Incident management process enriched event log" (ServiceNow), cleaned in Coursework 1 |
| Rows | 19,317 incidents, one row each |
| Period | Opened 29 Feb to 13 May 2016 |
| Target | `resolution_hours` (median 24.7, mean 188, max 8,070) |
| Lineage | SHA-256 of the input and every split in `data/processed/manifest.json` |

## Splits (time-ordered)
| Set | Rows | Median hours | Slower than 24h |
|---|---|---|---|
| train | 9,769 | 54.5 | 63% |
| val | 1,724 | 18.7 | 46% |
| test | 4,926 | 2.0 | 36% |
| new_1 / new_2 / new_3 | 966 each | 3.0 / 4.6 / 5.1 | 37% / 40% / 39% |

## Decisions
- **Missing values** become the category `Unknown`. `assigned_to` (29%) and `u_symptom` (23%) are the main gaps.
- **Excluded for leakage:** `resolved_at`, `closed_at`, `log_resolution_hours`.
- **Excluded as time proxies:** `knowledge` goes from about 100% to 0% in three weeks; `opened_month` cannot generalise beyond the months seen.

## Privacy
The publisher anonymised the data. `caller_id`, `assigned_to` and `opened_by` still describe individuals, so in a live system they would be personal data. Predictions must not be used to assess staff performance.

## Limits
- One company, 11 weeks, no seasonality.
- Incidents without a recorded resolution time were removed, so results describe resolved incidents only.
- Slow incidents get their label late, which biases any training set built from recent data.
