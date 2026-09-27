# Decision log

Last reviewed: 2026-08-05

## 2026-08-05 — Protect main and work in two phases

The user confirmed that `main` must not be touched. Development remains on
`time_and_kalman`.

First finish and validate the general steady-state refactor. Only after that
foundation is judged sound should the main effort return to induction, the
Kalman filter, and time-dependent Lompe.

## 2026-08-05 — Require explicit Phase 1 evidence

The refactor will not be considered ready from architectural appearance alone.
Use focused component tests and representative steady-state comparisons with
protected `main`. Treat `main` only as a read-only numerical reference.
