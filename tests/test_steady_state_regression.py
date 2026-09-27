"""Numerical regression against protected Lompe main."""

import json
from pathlib import Path

import numpy as np

import lompe

from steady_state_case import MAIN_COMMIT, run_case


REFERENCE = Path(__file__).parent / 'reference' / 'steady_state_main_1201ffe.json'


def test_refactored_steady_state_matches_protected_main():
    reference = json.loads(REFERENCE.read_text())
    result = run_case(lompe)

    assert reference['main_commit'] == MAIN_COMMIT
    assert result['inner_grid_shape'] == reference['inner_grid_shape'] == [3, 3]
    assert result['outer_grid_shape'] == reference['outer_grid_shape'] == [4, 4]
    assert result['design_shape'] == reference['design_shape'] == [30, 16]

    # These inputs and design matrices should be identical. Tight tolerances
    # localize a future failure before interpreting differences in the solve.
    np.testing.assert_allclose(result['design_norm'], reference['design_norm'], rtol=1e-13)
    np.testing.assert_allclose(result['data'], reference['data'], rtol=1e-13)
    np.testing.assert_allclose(result['weights'], reference['weights'], rtol=1e-13)

    # Main uses an SVD least-squares solve and the refactor uses Cholesky for
    # this positive-definite system. Agreement at 1e-10 is much tighter than
    # the precision needed for the physical result while allowing harmless
    # floating-point differences between the two algorithms.
    np.testing.assert_allclose(
        result['model_vector'],
        reference['model_vector'],
        rtol=1e-10,
        atol=1e-10,
    )

    # The first 18 predictions are electric field [V/m]; the final 12 are
    # ground magnetic field [T]. Their different scales need separate absolute
    # tolerances.
    np.testing.assert_allclose(
        result['prediction'][:18],
        reference['prediction'][:18],
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result['prediction'][18:],
        reference['prediction'][18:],
        rtol=1e-10,
        atol=1e-16,
    )
    np.testing.assert_allclose(
        result['evaluated_east'],
        reference['evaluated_east'],
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result['evaluated_north'],
        reference['evaluated_north'],
        rtol=1e-10,
        atol=1e-12,
    )
