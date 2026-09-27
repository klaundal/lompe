# Lompe project instructions

## Purpose and active track

Lompe models ionospheric electrodynamics. Current development has two phases:

1. finish and validate the general steady-state refactor;
2. then return to induction, the Kalman filter, and time-dependent Lompe.

The active development branch is `time_and_kalman`. The `main` branch is a
protected reference and must not be modified.

## Startup reading order

Before substantive work, read:

1. `vault/01_Project/Current State.md`;
2. `vault/05_Handoff/Handoff - Latest.md`;
3. relevant algorithm or decision notes;
4. live Git status and the code being changed.

Live code, Git state, and reproduced tests take precedence over older notes.

## Working rules

- Never edit, commit to, merge into, or otherwise modify `main`.
- Do not switch branches while the current worktree is dirty.
- Preserve existing tracked edits and untracked demonstrations, validation
  data, and logs unless the user explicitly scopes their removal.
- During Phase 1, keep Kalman-specific changes out of general refactor fixes.
- Add focused numerical tests for separated components before relying on large
  demonstrations.
- Treat comparisons with `main` as read-only reference work, preferably using
  an isolated archive or temporary worktree.
- Do not run expensive demonstrations or overwrite generated products without
  explicit agreement.

## Scientific coding style

- Write for a small research group. A student or scientist should be able to
  follow the calculation from top to bottom.
- Write for a scientist reading the code interactively in an editor. Make
  workflows visually scannable with `#%%` sections where appropriate, blank
  lines between conceptual stages, and short comments that identify each block.
- Keep the main calculation linear and visible from top to bottom. Prefer
  familiar intermediate variables and explicit operations over nested
  expressions, generic plumbing, or compressed control flow.
- Extract a helper when it represents a distinct calculation or removes
  meaningful repetition. Do not hide a few obvious sequential steps behind an
  abstraction merely to shorten the main function.
- Comments may serve as navigational headings even when the underlying Python
  is straightforward. Treat formatter conventions and line-length targets as
  secondary to human readability, while avoiding ambiguous or unwieldy code.
- Challenge unclear nearby code when evidence supports a clearer, safer, or
  numerically stronger design, but do not modernize unrelated files or add
  production-style architecture.

## Verification

The current quick suite is:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/lompe-mpl \
python -m pytest -p no:cacheprovider tests -q
```

Use representative steady-state regression cases in addition to unit tests
before declaring the Phase 1 refactor ready.

## Project memory

After a verified fix, durable decision, new blocker, or changed next action,
update the appropriate live note under `vault/` and refresh
`vault/05_Handoff/Handoff - Latest.md`. Keep implementation detail here rather
than in the central second brain.
