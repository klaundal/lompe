#%% Import

import numpy as np
from tqdm import tqdm
from scipy.interpolate import griddata
from multiprocessing import Pool, cpu_count
import lompe

#%% Paths

base = '/home/bing/Dropbox/work/temp_storage/iLompe_validation_60_1s/'
path_in  = base
path_out = base

#%% Define model grid

# set up grid
position = (0, 90) # lon, lat
orientation = 0
L, W, Lres, Wres = 5e7, 5e7, 200.e3, 200.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = 6.5e6)

xi_grid  = grid.xi_mesh
eta_grid = grid.eta_mesh

xi_grid_s  = grid.xi
eta_grid_s = grid.eta

#%% Load data

# geo2cube projection returns NaN if lat is negative
lat_ = np.load(path_in + 'lat.npy')
f = lat_[0] > 0
lat_ = lat_[:, f]
lon_ = np.load(path_in + 'lon.npy')[:, f]

Phi_ = np.load(path_in + 'Phi.npy')[:, :, f]
W_ = np.load(path_in + 'W.npy')[:, :, f]

shape_ = Phi_.shape

#%% Interpolate Phi can transform into E

# Prepare shared data
xi, eta = grid.projection.geo2cube(lon_, lat_)
points_ = np.column_stack((xi.ravel(), eta.ravel()))
points = np.column_stack((xi_grid_s.ravel(), eta_grid_s.ravel()))
shape_out = xi_grid.shape

def interpolate_fields(i):
    W_i = griddata(points_, W_[i].ravel(), points, method='linear').reshape(xi_grid_s.shape)
    Phi_i = griddata(points_, Phi_[i].ravel(), points, method='linear').reshape(xi_grid_s.shape)
    return W_i, Phi_i

with Pool(processes=cpu_count()) as pool:
    results = list(tqdm(pool.imap(interpolate_fields, range(shape_[0])), total=shape_[0]))

W, Phi = map(np.array, zip(*results))

#%% Save it

np.save(path_out + 'W_interpolated.npy', W)
np.save(path_out + 'Phi_interpolated.npy', Phi)
