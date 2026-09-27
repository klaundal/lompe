# Project brief

Last reviewed: 2026-08-05

## Purpose

Lompe is an ionospheric-electrodynamics data-assimilation framework. This
development track separates major responsibilities from the central model
class and extends the framework toward time-dependent modeling with an
induction electric field and a Kalman filter.

## Work phases

1. Finish and validate the general steady-state refactor: grid handling,
   design matrices, regularization, data processing, solving, evaluation, and
   visualization.
2. Once that foundation is accepted, finish and validate induction and the
   Kalman-filter formulation.

## Branch policy

- `main`: protected read-only reference.
- `time_and_kalman`: active development branch.

## Main code areas

- `lompe/model/model.py`: high-level model orchestration.
- `lompe/model/gridhandler.py`: model and evaluation grids.
- `lompe/model/design.py`: forward/design matrices.
- `lompe/model/regularizer.py`: roughening matrices.
- `lompe/model/solver.py`: weighted regularized inverse solve.
- `lompe/model/data.py`: observation representation.
- `lompe/model/evaluator.py`: evaluation of solved quantities.
- `lompe/model/visualization.py`: plotting.
- `lompe/model/kalmanfilter.py`: Phase 2 Kalman work.
