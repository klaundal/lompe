"""Focused tests for the separated steady-state regularization code."""

import numpy as np
import pytest

import lompe.model.regularizer as regularizer_module
from lompe.model.regularizer import Regularizer


class SmallGrid:
    """Small grid-like object containing only what Regularizer needs."""

    size_J = 2
    size_E = 3
    lat_J = np.array([65.0, 75.0])
    lon_J = np.array([0.0, 1.0])
    lat_E = np.array([60.0, 70.0, 80.0])
    lon_E = np.array([0.0, 1.0, 2.0])
    De_J = np.array([[1.0, -1.0], [0.5, 0.5]])
    Dn_J = np.array([[2.0, 0.0], [0.0, 3.0]])
    De_E = np.array([
        [1.0, -1.0, 0.0],
        [0.0, 1.0, -1.0],
        [0.5, 0.0, -0.5],
    ])
    Dn_E = np.diag([1.0, 2.0, 3.0])
    hemisphere = 1


def test_model_identity_regularization():
    grid = SmallGrid()
    regularizer = Regularizer(grid, quantity='model', lreg=2)

    np.testing.assert_array_equal(regularizer.LTL, np.eye(grid.size_E))
    assert regularizer.LTL_scale == 1


@pytest.mark.parametrize(
    ('derivative', 'matrix'),
    [('ns', SmallGrid.Dn_E), ('ew', SmallGrid.De_E)],
)
def test_geographic_derivative_regularization(derivative, matrix):
    grid = SmallGrid()
    regularizer = Regularizer(
        grid,
        quantity='model',
        derivative=derivative,
        scale=False,
    )

    np.testing.assert_allclose(regularizer.LTL, matrix.T @ matrix)


def test_supplied_regularization_matrix_with_large_dimension():
    # Values above Python's small-integer cache exposed the former use of
    # identity comparisons (``is``) for numerical dimensions.
    size = int('300')

    class LargeGrid:
        size_E = size

    matrix = np.eye(size)
    regularizer = Regularizer(LargeGrid(), LTL=matrix, scale=False)

    assert regularizer.LTL is matrix


def test_fac_derivative_uses_inner_grid():
    grid = SmallGrid()
    fac_matrix = np.array([
        [1.0, 2.0, 0.0],
        [0.0, -1.0, 1.0],
    ])

    class Builder:
        def FAC_matrix_CF(self):
            return fac_matrix

    regularizer = Regularizer(
        grid,
        builder=Builder(),
        quantity='FAC',
        derivative='ns',
        scale=False,
    )

    expected = fac_matrix.T @ grid.Dn_J.T @ grid.Dn_J @ fac_matrix
    np.testing.assert_allclose(regularizer.LTL, expected)


def test_dipole_coordinates_use_grid_directions(monkeypatch):
    def unexpected_apex(*args, **kwargs):
        raise AssertionError('Apex should not be used for a dipole-coordinate grid')

    monkeypatch.setattr(regularizer_module.apexpy, 'Apex', unexpected_apex)
    grid = SmallGrid()

    east = Regularizer(grid, derivative='ew', dipole=True, scale=False)
    north = Regularizer(grid, derivative='ns', dipole=True, scale=False)

    np.testing.assert_allclose(east.D, grid.De_E)
    np.testing.assert_allclose(north.D, grid.Dn_E)


def install_fake_apex(monkeypatch, magnetic_latitudes=None):
    """Install predictable non-unit QD base vectors for projection tests."""
    class FakeApex:
        def __init__(self, epoch, refh):
            self.epoch = epoch
            self.refh = refh

        def geo2apex(self, lat, lon, refh):
            if magnetic_latitudes is None:
                return np.asarray(lat) + 1, lon
            return np.asarray(magnetic_latitudes)[:len(lat)], lon

        def basevectors_qd(self, lat, lon, refh):
            n = len(lat)
            f1 = np.vstack((np.full(n, 3.0), np.full(n, 4.0)))
            f2 = np.vstack((np.full(n, -4.0), np.full(n, 3.0)))
            return f1, f2

    monkeypatch.setattr(regularizer_module.apexpy, 'Apex', FakeApex)


def test_qd_model_derivatives_use_normalized_base_vectors(monkeypatch):
    install_fake_apex(monkeypatch)
    grid = SmallGrid()

    east = Regularizer(grid, derivative='ew', dipole=False, scale=False)
    north = Regularizer(grid, derivative='ns', dipole=False, scale=False)

    expected_east = 0.6 * grid.De_E + 0.8 * grid.Dn_E
    expected_north = -0.8 * grid.De_E + 0.6 * grid.Dn_E
    np.testing.assert_allclose(east.D, expected_east)
    np.testing.assert_allclose(north.D, expected_north)


def test_qd_fac_derivative_uses_inner_grid(monkeypatch):
    install_fake_apex(monkeypatch)
    grid = SmallGrid()
    fac_matrix = np.array([
        [1.0, 2.0, 0.0],
        [0.0, -1.0, 1.0],
    ])

    class Builder:
        def FAC_matrix_CF(self):
            return fac_matrix

    regularizer = Regularizer(
        grid,
        builder=Builder(),
        quantity='FAC',
        derivative='ns',
        dipole=False,
        scale=False,
    )

    expected_D = -0.8 * grid.De_J + 0.6 * grid.Dn_J
    expected_LTL = fac_matrix.T @ expected_D.T @ expected_D @ fac_matrix
    np.testing.assert_allclose(regularizer.D, expected_D)
    np.testing.assert_allclose(regularizer.LTL, expected_LTL)


@pytest.mark.parametrize('hemisphere', [1, -1])
def test_latitude_taper_uses_hemisphere_signed_latitude(hemisphere):
    grid = SmallGrid()
    grid.hemisphere = hemisphere
    if hemisphere == -1:
        grid.lat_E = -grid.lat_E

    regularizer = Regularizer(
        grid,
        derivative='ew',
        dipole=True,
        lat_lim=(65.0, 75.0),
        scale=False,
    )

    weights = np.array([1.0, 0.5, 0.0])
    expected_D = grid.De_E * weights.reshape((-1, 1))
    np.testing.assert_allclose(regularizer.D, expected_D)
    np.testing.assert_allclose(regularizer.LTL, expected_D.T @ expected_D)


def test_qd_latitude_taper_uses_magnetic_latitude(monkeypatch):
    install_fake_apex(monkeypatch, magnetic_latitudes=[60.0, 70.0, 80.0])
    grid = SmallGrid()
    grid.lat_E = np.array([10.0, 20.0, 30.0])

    regularizer = Regularizer(
        grid,
        derivative='ew',
        dipole=False,
        lat_lim=(65.0, 75.0),
        scale=False,
    )

    qd_east = 0.6 * grid.De_E + 0.8 * grid.Dn_E
    weights = np.array([1.0, 0.5, 0.0])
    np.testing.assert_allclose(
        regularizer.D,
        qd_east * weights.reshape((-1, 1)),
    )


@pytest.mark.parametrize(
    ('lat_lim', 'message'),
    [
        ((65.0,), 'two latitude'),
        ((75.0, 65.0), 'increase'),
        ((65.0, np.nan), 'finite'),
    ],
)
def test_latitude_taper_validates_limits(lat_lim, message):
    with pytest.raises(ValueError, match=message):
        Regularizer(SmallGrid(), derivative='ew', lat_lim=lat_lim)


def test_latitude_taper_is_only_for_east_west_derivative():
    with pytest.raises(ValueError, match='east-west'):
        Regularizer(SmallGrid(), derivative='ns', lat_lim=(65.0, 75.0))


def test_latitude_taper_requires_known_hemisphere():
    grid = SmallGrid()
    grid.hemisphere = None

    with pytest.raises(ValueError, match='hemisphere'):
        Regularizer(grid, derivative='ew', lat_lim=(65.0, 75.0))


def test_supplied_regularization_matrix_shape_is_checked():
    grid = SmallGrid()

    with pytest.raises(ValueError, match='square'):
        Regularizer(grid, LTL=np.ones((3, 2)))

    with pytest.raises(ValueError, match='known size'):
        Regularizer(grid, LTL=np.eye(2))
