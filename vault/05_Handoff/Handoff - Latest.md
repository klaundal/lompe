# Handoff — latest

Last reviewed: 2026-08-05  
Branch: `time_and_kalman`  
HEAD: `2650c80bd91656a91cc59840adc4411448f0812d`

## Current checkpoint

Phase 1 has started. A read-only architecture audit was followed by bounded
repairs to public imports and the separated steady-state Regularizer. Model and
FAC derivatives now select the correct E and J grids. Geographic and dipole
grid directions work directly; `dipole=False` requests QD directions using
normalized Apex base vectors. East-west latitude tapering handles both
hemispheres with explicit input validation. The pre-existing dirty worktree was
preserved, and `main` was used only through read-only Git evidence.

Observation and regularization cache invalidation are now explicit. Adding data
clears all observation- and solution-dependent state without rebuilding the
independent design builder. Changing regularization clears only solver and
posterior-dependent state. Importance weights are now taken from each dataset
directly, so discarding an earlier out-of-grid dataset cannot shift its weight
onto the next dataset.

The first end-to-end numerical regression is also established. It uses a real
3 x 3 dipole grid, constant conductance, nine two-component electric-field
observations, four three-component ground-magnetic observations, and scaled
identity regularization. The protected-main reference was generated from an
isolated `git archive` of commit
`1201ffee8c62ab88425b914ba224c8f48817b92c`; the active worktree was not
switched. The refactored model agrees at floating-point precision.

Verification:

```text
29 passed in the quick test suite
AST parsing passed for changed code and tests
New cache/weight hunks passed scoped whitespace checks
The preserved pre-existing Kalman diff still contains trailing whitespace
Regression reference JSON and provenance checks passed
```

The new Phase 1 changes and this vault are uncommitted.

## Next action

Decide the compatibility strategy for the removed `run_inversion` API. Most
historical examples still use it, so choose explicitly between a small wrapper
that maps legacy regularization arguments to `Regularizer` objects and a
documented breaking API transition with updated examples.

One-point observations remain a separate explicit decision: current processing
and design code skips them. Do not change that policy until the intended
behavior is confirmed and tested.

## Risks and guardrails

- Never modify or switch to `main` in the dirty worktree.
- Do not delete or normalize untracked demonstration and validation material.
- Do not mix Phase 2 Kalman changes into Phase 1 fixes.
- The existing examples mostly use the removed `run_inversion` interface;
  choose compatibility deliberately rather than restoring it accidentally.

## Portfolio impact

- Central update needed: No
- Changes: None to project status, priority, deadline, or research significance
- Sync summary: Phase 1 regularization paths are now covered for geographic,
  dipole, and QD directions; cache invalidation and dataset-weight alignment are
  verified; and the first real steady-state regression agrees with protected
  `main`. The checkpoint is uncommitted and the next central project decision
  is unchanged.
