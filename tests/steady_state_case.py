"""Small real Lompe case shared by regression tests and reference generation.

The case has a 3 x 3 inner grid and a 4 x 4 electric-field model grid. Nine
two-component electric-field observations constrain the state directly, while
four three-component ground-magnetic observations exercise the conductance-
dependent current and magnetic-field design. Constant conductance and dipole
coordinates keep the comparison independent of IGRF and Apex updates.
"""

import contextlib
import io
import json

import numpy as np


MAIN_COMMIT = '1201ffee8c62ab88425b914ba224c8f48817b92c'


def run_case(lompe):
    """Run the same case through legacy main or the refactored API."""
    radius = 6481.2e3
    projection = lompe.cs.CSprojection((0, 75), (1, 0))
    grid = lompe.cs.CSgrid(
        projection,
        800e3,
        800e3,
        200e3,
        200e3,
        R=radius,
    )

    hall = lambda lon=grid.lon, lat=grid.lat: np.ones(np.broadcast(lon, lat).shape) * 8.0
    pedersen = lambda lon=grid.lon, lat=grid.lat: np.ones(np.broadcast(lon, lat).shape) * 5.0

    legacy = hasattr(lompe.Emodel, 'run_inversion')
    if legacy:
        model = lompe.Emodel(grid, (hall, pedersen), dipole=True)
    else:
        model = lompe.Emodel(
            grid,
            (hall, pedersen),
            dipole=True,
            data_density_weight=False,
        )

    lon = grid.lon.flatten()
    lat = grid.lat.flatten()
    electric_field = np.vstack((
        4e-3 * np.sin(np.deg2rad(lon * 2)),
        3e-3 * np.cos(np.deg2rad(lat * 2)),
    ))
    efield_data = lompe.Data(
        electric_field,
        np.vstack((lon, lat)),
        datatype='efield',
        error=1e-3,
        iweight=1.0,
    )

    station_index = np.array([0, 2, 6, 8])
    station_lon = lon[station_index]
    station_lat = lat[station_index]
    ground_field = np.vstack((
        30e-9 * np.sin(np.deg2rad(station_lon)),
        20e-9 * np.cos(np.deg2rad(station_lat)),
        10e-9 * np.sin(np.deg2rad(station_lon + station_lat)),
    ))
    ground_data = lompe.Data(
        ground_field,
        np.vstack((station_lon, station_lat)),
        datatype='ground_mag',
        error=10e-9,
        iweight=0.5,
    )
    model.add_data(efield_data, ground_data)

    if legacy:
        # Legacy l1=0.2 adds 0.2 * median(diag(GTG)) * I.
        model.run_inversion(
            l1=0.2,
            l2=0,
            l3=0,
            data_density_weight=False,
            save_matrices=True,
            cond=None,
            lapack_driver='gelsd',
        )
        G = model._G
        data = model._d
        weights = model._w
        model_vector = model.m
        east, north = model.E(lon=station_lon, lat=station_lat)
        outer_shape = model.grid_E.shape
    else:
        # A scaled identity Regularizer is the refactored equivalent of l1.
        regularizer = lompe.Regularizer(model.gH, lreg=0.2, quantity='model')
        model.add_regularization(regularizer)
        G = model.G_CF.copy()
        data = model.d.copy()
        weights = model.w.copy()
        model.solve_steady_state()
        model_vector = model.m_CF
        east, north = model.ev.E_CF(lon=station_lon, lat=station_lat)
        outer_shape = model.gH.shape_E

    prediction = G.dot(model_vector)
    return {
        'main_commit': MAIN_COMMIT,
        'inner_grid_shape': list(grid.shape),
        'outer_grid_shape': list(outer_shape),
        'design_shape': list(G.shape),
        'design_norm': float(np.linalg.norm(G)),
        'data': data.tolist(),
        'weights': weights.tolist(),
        'model_vector': model_vector.tolist(),
        'prediction': prediction.tolist(),
        'evaluated_east': east.tolist(),
        'evaluated_north': north.tolist(),
    }


if __name__ == '__main__':
    # Suppress informational messages so stdout is a valid JSON artifact.
    with contextlib.redirect_stdout(io.StringIO()):
        import lompe
        result = run_case(lompe)
    print(json.dumps(result, indent=2))
