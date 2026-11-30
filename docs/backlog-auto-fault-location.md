# Backlog: automatic double-ended fault location

Status 2026-11-30: tried offline on the UIT JBT records, not wired into the
incident menu. Real network data and results stay outside this repository.

## What was tried

Grouping links two records from the two ends of one line (GI codes resolved
through the SLD registry and crosswalk, the GIs related in the SLD). For each
pair the existing `relay_21_de` functions ran with no manual input:
`_suggest_loop`, then `_find_optimal_shift`, then `_compute_double_ended`.
A result counts as usable when the KVL residual is at most 0.15 and the
distance falls between -5% and 105% of the line.

41 pairs, 19 usable, 22 not. Duplicate records of one event gave matching
distances (within 0.3 km), which says the method is stable, not that it is
right: no result has been checked against a patrol finding yet.

## Before it goes into the incident menu

1. Ground truth. Patrol findings (tower number) or relay distance for the
   usable events, starting with the line that has the most events.
2. Line parameters. R1/X1 per km are typical values today (150 kV
   0.12 + j0.40, 500 kV 0.028 + j0.27 ohm/km). Take them from PLMS or relay
   settings per line.
3. Line length. From the OSM route (413 relations) or straight line x1.15.
   Replace with the official length.
4. Results near 50% of the line with a high residual: check whether both
   records read voltage from the same side.
5. Failed pairs with very large distances or residuals: check CT polarity,
   phase mapping, and whether both records hold the same fault.
6. Then wire: an incident group with records from both ends gets a location
   evidence entry carrying the distance, residual, method and assumptions,
   at the same weight rules as `cause_weighting`.
