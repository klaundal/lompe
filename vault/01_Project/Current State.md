# Current state

Last reviewed: 2026-08-05  
Branch: `time_and_kalman`  
HEAD: `2650c80bd91656a91cc59840adc4411448f0812d`

## Verified state

- The branch is aligned with `origin/time_and_kalman` and is 13 commits ahead
  of protected `main` (`1201ffe`).
- The worktree contains substantial pre-existing tracked edits and untracked
  Kalman demonstrations, validation directories, and logs. They are preserved.
- The refactored steady-state path uses `GridHandler`, `Design`, `Regularizer`,
  `Solver`, and `Evaluator` under `Emodel`.
- Phase 1 began with a read-only architecture audit and a bounded compatibility
  and regularization repair.
- The public `lompe.model` visualization exports are restored.
- Supplied regularization matrices now use numeric dimension comparisons.
- Model north-south and east-west derivatives select the outer grid correctly;
  FAC derivatives select the inner grid by the row dimension of the FAC design
  matrix.
- Magnetic derivatives now reproduce the protected `main` convention:
  dipole-coordinate grids use their native derivative directions, while
  geographic grids requested with `dipole=False` are rotated into QD
  directions using normalized Apex base vectors. `dipole=None` remains the
  explicitly geographic derivative mode.
- East-west latitude tapering uses hemisphere-signed dipole or QD latitude,
  validates its equatorward and poleward limits, and fails clearly if the grid
  hemisphere has not been initialized.
- Adding observations now invalidates processed data and weights, CF/DF design
  matrices, the solver, the current solution, and the solution-dependent
  evaluator while preserving the independent design builder and
  regularization.
- Changing or resetting regularization invalidates only the solver, current
  solution, posterior covariance, and evaluator; observation and design caches
  are preserved.
- Importance weights remain attached to their datasets when an earlier dataset
  is discarded outside the data grid. Direct lazy access to `Cdinv` also keeps
  the processed array instead of replacing it with `None`.
- A deterministic real steady-state case now agrees with protected `main` at
  `1201ffee8c62ab88425b914ba224c8f48817b92c`. The 3 x 3 dipole-grid case
  combines electric-field and conductance-dependent ground-magnetic data.
  Design, data, and weights are identical; the model-vector maximum difference
  is `4.38e-12`, and evaluated electric-field differences are below
  `6.51e-18 V/m`.
- Twenty-nine quick tests pass, including the protected-main numerical
  regression and the existing Regularizer, cache, and weight tests.

These changes are uncommitted.

## Known Phase 1 blockers

- One-point datasets are still skipped in processing/design paths. Whether to
  include them is deliberately deferred rather than silently changed.
- The historical `run_inversion` interface is no longer executable, while many
  existing examples still call it.
- `designer.py`, `alman.py`, `kalman.py`, and the inert legacy block in
  `model.py` require later classification before cleanup.

## Phase 1 readiness criterion

Do not declare the refactor ready based on imports or unit tests alone. It
needs representative steady-state agreement with `main`, focused coverage of
the separated components, and resolution or explicit isolation of the known
cache and data-alignment defects.
