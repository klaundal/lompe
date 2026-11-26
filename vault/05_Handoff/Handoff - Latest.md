# Handoff — latest

Last reviewed: 2026-10-12 (scoped conductance planning)
Branch: `time_and_kalman`  
HEAD: `c3b3db37ad5d037257b5ed57029e0625d979ea34`

## Encoded-event covariance pathway tested in icAnalyzer (2026-10-12)

User-requested test generates joint H/P covariance from six fixed held-out
images, 4096 decoded q draws each. Numerical checks pass and covariance changes
with the event image. Model-implied conditional covariance is not calibrated
physical error; independent-seed full-matrix variation is 8.93%. Detailed owner:
icAnalyzer `Event-Conditioned Conductance Covariance Test.md` and its figures.
No Lompe solve or source/Käki/Kalman change occurred. Calibration or an explicit
assumed-model sensitivity experiment is the next cross-project decision.


## Conductance prior gate evaluated in icAnalyzer (2026-10-12)

The native VAE validation finds latent-directional mismatch and compressed
Hall tails relative to selected noisy retrievals, with six held-out orbits.
Detailed owner: sibling icAnalyzer `Native Conductance Prior Validation.md`.
A training-fitted latent prior is a proposed next comparison, not adopted.
Current draws can illustrate Lompe sensitivity under their assumed prior;
representative event uncertainty is not established. No Lompe solve/source
change or Käki/Kalman modification occurred; earlier experiment plan remains.


## Conductance experiment design recorded (2026-10-12)

User requested comparison with Lompe's conductance model followed by repeated
single-event solves with learned conductance realizations. [[Conductance Ensemble Experiment]]
owns the proposed design. Whole paired member selection or latent decoding
preserves non-Gaussian spatial and Hall/Pedersen dependence. Compare the
baseline, a solve at mean conductance, and a pilot of 20 member solves with
matched solar, coordinate, support and regularization assumptions. Initial
spread describes prior sensitivity; data-conditioned inference remains later.
Source/event/exterior choices are open; no solve, sampling or training run.

All three 2012-04-05 sample HDF files are present. Notebook 02:00–02:05 UT is a
candidate. Current solve_steady_state replaces the inert historical notebook
run_inversion. Primary source branch time_and_kalman at c3b3db3 was tracked-
clean before this memory checkpoint; source code and main remain untouched.
Earlier checkpoint text below is historical and was not rerun here.

Next proposed deliverable: support audit/comparison, one baseline and 20 pilot
members. No priority, deadline, Käki/Kalman or production-model change.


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

- Central update needed: Yes
- Changes: User-requested conductance comparison and Lompe sensitivity
  experiment planned; source/event/boundary choices remain open.
- Sync summary: icAnalyzer owns the detailed design; Lompe links its interface
  requirements. Live inputs inspected read-only; no solves/model adoption.
  No priority/deadline or production-model change. Earlier checkpoints remain
  separately recorded and were not globally revalidated by this planning task.
