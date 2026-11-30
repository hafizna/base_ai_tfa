# Backlog: frontend lint (react-hooks/set-state-in-effect)

Status 2026-11-30: three errors from `react-hooks/set-state-in-effect`,
present before the incident UI work, not blocking (no CI runs lint; tsc,
build and tests pass).

- `src/pages/IncidentList.tsx`: `load()` called in the status-filter effect.
- `src/pages/IncidentWorkspace.tsx`: `load()` and `loadReconstructionState()`
  called in the mount effects.

Fix when lint enters CI, or when these pages' data loading is touched anyway
(supplementary data management): move loading into a data hook (or an effect
that only sets state inside the awaited callback) and keep the auto-rebuild
guard (`autoRebuiltFor`) intact.
