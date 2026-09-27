"""Focused tests for steady-state cache and data-weight handling."""

from types import SimpleNamespace

import numpy as np

from lompe.model.data import Data
from lompe.model.model import Emodel


DATA_TYPES = [
    'efield',
    'convection',
    'ground_mag',
    'db_ground_mag',
    'space_mag_full',
    'space_mag_fac',
    'fac',
]


def bare_model():
    """Make an Emodel shell for testing state-management methods."""
    model = Emodel.__new__(Emodel)
    model.data = {datatype: [] for datatype in DATA_TYPES}
    model._d = object()
    model._w = object()
    model._sw = object()
    model._iweight = object()
    model._Cdinv = object()
    model._G_CF = object()
    model._G_DF = object()
    model._solver = object()
    model._builder = object()
    model._ev = object()
    model.m_CF = object()
    model.m_DF = object()
    model.Cmpost = object()
    model.reg = object()
    return model


def test_adding_data_invalidates_observation_dependent_state():
    model = bare_model()
    builder = model._builder
    regularization = model.reg
    dataset = SimpleNamespace(isvalid=True, datatype='efield')

    model.add_data(dataset)

    assert model.data['efield'] == [dataset]
    assert model._d is None
    assert model._w is None
    assert model._sw is None
    assert model._iweight is None
    assert model._Cdinv is None
    assert model._G_CF is None
    assert model._G_DF is None
    assert model._solver is None
    assert model.m_CF is None
    assert model.m_DF is None
    assert model.Cmpost is None
    assert model._ev is None

    # The design builder and regularization do not depend on observations.
    assert model._builder is builder
    assert model.reg is regularization


def test_changing_regularization_only_invalidates_solution_state():
    model = bare_model()
    data = model._d
    weights = model._w
    G_CF = model._G_CF
    G_DF = model._G_DF
    builder = model._builder
    regularization = object()

    model.add_regularization(regularization)

    assert model.reg == (regularization,)
    assert model._solver is None
    assert model.m_CF is None
    assert model.m_DF is None
    assert model.Cmpost is None
    assert model._ev is None
    assert model._d is data
    assert model._w is weights
    assert model._G_CF is G_CF
    assert model._G_DF is G_DF
    assert model._builder is builder


def test_resetting_regularization_only_invalidates_solution_state():
    model = bare_model()
    data = model._d
    weights = model._w
    G_CF = model._G_CF
    G_DF = model._G_DF
    builder = model._builder

    model.reset_regularization()

    assert model.reg is None
    assert model._solver is None
    assert model.m_CF is None
    assert model.m_DF is None
    assert model.Cmpost is None
    assert model._ev is None
    assert model._d is data
    assert model._w is weights
    assert model._G_CF is G_CF
    assert model._G_DF is G_DF
    assert model._builder is builder


def test_solving_resets_an_evaluator_that_holds_the_old_solution():
    class FakeSolver:
        m = np.array([1.0, 2.0])
        Cmpost = np.eye(2)

        def solve_inverse_problem(self, posterior=False, **kwargs):
            self.posterior_requested = posterior

    model = bare_model()
    model._G_CF = np.eye(2)
    model._d = np.ones(2)
    model._solver = FakeSolver()
    model._ev = object()

    model.solve_steady_state(posterior=True)

    np.testing.assert_allclose(model.m_CF, [1.0, 2.0])
    np.testing.assert_allclose(model.Cmpost, np.eye(2))
    assert model._solver.posterior_requested is True
    assert model._ev is None


class DataGrid:
    """Keep nonnegative longitudes and discard negative longitudes."""

    def ingrid(self, lon, lat):
        return np.asarray(lon) >= 0


def test_discarded_dataset_does_not_shift_importance_weights():
    model = bare_model()
    model._d = None
    model._w = None
    model._sw = None
    model._iweight = None
    model._Cdinv = None
    model.data_density_weight = False
    model.rescale_iweights = True
    model.perimeter_width = 10
    model.gH = SimpleNamespace(grid_d=DataGrid())

    outside = Data(
        values=np.array([10.0, 20.0]),
        coordinates=np.array([[-2.0, -1.0], [70.0, 71.0]]),
        datatype='efield',
        error=2.0,
        iweight=0.25,
    )
    inside = Data(
        values=np.array([30.0, 40.0]),
        coordinates=np.array([[1.0, 2.0], [70.0, 71.0]]),
        datatype='efield',
        error=2.0,
        iweight=1.0,
    )
    model.add_data(outside, inside)

    # Access Cdinv first to also verify that the lazy property keeps the array
    # produced by process_data instead of overwriting it with None.
    np.testing.assert_allclose(model.Cdinv, [0.25, 0.25])
    np.testing.assert_allclose(model.d, [30.0, 40.0])
    np.testing.assert_allclose(model.iweight, [1.0, 1.0])
    np.testing.assert_allclose(model.w, [0.25, 0.25])

    # Before the fix, the retained dataset incorrectly received the discarded
    # dataset's 0.25 importance weight, producing weights [0.0625, 0.0625].
