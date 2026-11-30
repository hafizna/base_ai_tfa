# Context data and tuning switches

TFA reads PLN network data from local files only. None of it is committed
to this repository.

## Network context for incident grouping

| Variable | File | Content |
|---|---|---|
| `TFA_SLD_REGISTRY` | JSON | `names`: GI code to name. `rel`: `[from_code, to_code, kv, length_km, length_source]` relations. Exported from the SLD engine. |
| `TFA_CROSSWALK` | .xlsx or .csv | One row per COMTRADE header (`Station di header`, `rec_dev_id`) with `Kode GI` and `Kode GI ujung lain`. Columns `GI (koreksi)` and `GI ujung lain (koreksi)` filled by the unit win over the draft columns. |

Without them, grouping uses header names only. With them, records resolve to
GI codes: one code is one station, a crosswalk far-end code is a line match,
and GIs related in the SLD link when their clocks agree.

## External evidence CSV

`POST /api/incidents/{id}/evidence/import` and the "Import CSV" button take
these columns: `kind` (CAUSE, LOCATION, RECLOSE_OUTCOME), `source_system`
(PATROL, FIELD_INSPECTION, SMDE_RIFLE, LOCAL_DE_FL, LIGHTNING_DETECTION,
MANUAL_IMPORT), `source_ref`, `observed_at_iso`, `gi_code`, `far_gi_code`,
`line_name`, `value` (cause or SUCCESSFUL/FAILED), `distance_km`, `tower`,
`uncertainty`, `status` (CONFIRMED or REPORTED). Invalid rows come back with
their line number and are not attached.

## Tuning switches

| Variable | Default | Meaning |
|---|---|---|
| `TFA_AR_MIN_HOLD_MS` | 300 | A close that carried load and stayed closed this long, with no trip, SOTF, lockout or refault, held to the end of the record. |
| `TFA_LOAD_RETURN_FRACTION` | 0.25 | After a close, current below this share of the prefault load, with voltage back, is line charging current, not load. |
| `TFA_AR_RECLAIM_TIME_MS` | unset | The relay's reclaim time. When set and observed, a reclose is successful without the hold rule. |
