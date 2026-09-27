#%% Import

from os.path import join as pjoin
import numpy as np
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
from polplot import Polarplot

#%% Paths

base = '/home/bing/Dropbox/work/temp_storage/'

path_in_10s = pjoin(base, 'iLompe_validation_60')
path_in_1s  = pjoin(base, 'iLompe_validation_60_1s_vars')
path_out = pjoin(base, 'Pynamit_10s_1s_comp')

#%% Constants

RE = 6371*1e3
RI = RE + 110e3

#%% Generate grids

# set up grid
position = (0, 90) # lon, lat
orientation = 0
L, W, Lres, Wres = 5e7, 5e7, 150.e3, 150.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = RI)

s_limit = np.min([grid.Wres, grid.Lres])/2

# Annoying, but required to get the areas of the mesh cells
xi_e  = np.hstack((grid.xi_mesh[0]    , grid.xi_mesh [0 , - 1] + grid.dxi )) - grid.dxi /2 
eta_e = np.hstack((grid.eta_mesh[:, 0], grid.eta_mesh[-1,   0] + grid.deta)) - grid.deta/2 
grid_E = lompe.cs.CSgrid(lompe.cs.CSprojection(grid.projection.position, grid.projection.orientation),
                grid.L + grid.Lres, grid.W + grid.Wres, grid.Lres, grid.Wres, 
                edges = (xi_e, eta_e), R = grid.R) # outer

# Annoying, again, but required to get nice resolution matrices
xi_e  = np.hstack((grid_E.xi_mesh[0]    , grid_E.xi_mesh [0 , - 1] + grid_E.dxi )) - grid_E.dxi /2
eta_e = np.hstack((grid_E.eta_mesh[:, 0], grid_E.eta_mesh[-1,   0] + grid_E.deta)) - grid_E.deta/2 
grid_big = lompe.cs.CSgrid(lompe.cs.CSprojection(grid.projection.position, grid.projection.orientation),
                  grid_E.L + grid.Lres, grid.W + grid.Wres, grid.Lres, grid.Wres, 
                  edges = (xi_e, eta_e), R = grid.R) # outer

#%% Load data

def load(path):
    lat    = np.load(pjoin(path, 'lat.npy'))
    f = lat[0] > 0
    lat = lat[:, f]
    lon = np.load(pjoin(path, 'lon.npy'))[:, f]

    Phi    = np.load(pjoin(path, 'Phi.npy'))[:, :, f]
    W      = np.load(pjoin(path, 'W.npy'))[:, :, f]
    times = np.arange(Phi.shape[0])

    t0 = 620
    t1 = 700
    times = times[t0:t1]
    Phi = Phi[t0:t1]
    W = W[t0:t1]
    
    return times, lat, lon, Phi, W

times_10, lat_10, lon_10, Phi_10, W_10 = load(path_in_10s)
times_1, lat_1, lon_1, Phi_1, W_1 = load(path_in_1s)

#%% Comparison plot

def minmax(var, step=1):
    _min = np.min(var)
    _max = np.max(var)
    dvar = _max - _min
    lvls = np.arange(-dvar/2, dvar/2, step)
    return var - _max + dvar/2, dvar, lvls

Phi_min = np.min(np.stack((Phi_10, Phi_1)))
Phi_max = np.max(np.stack((Phi_10, Phi_1)))
Phi_step = 10000
Phi_levels = np.arange(Phi_min, Phi_max, Phi_step)

W_min = np.min(np.stack((W_10, W_1)))
W_max = np.max(np.stack((W_10, W_1)))
W_step = 2000
W_levels = np.arange(W_min, W_max, W_step)

loop = tqdm(enumerate(times_10), total=times_10.size)
plt.ioff()
for i, t in loop:
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    pax = [Polarplot(ax, minlat=40) for ax in axs.flatten()]
    
    var, dvar, lvls = minmax(Phi_10[i], Phi_step)
    pax[0].contour(lat_10, lon_10/15%24, var, colors='k', levels=lvls, linewidths=.5)
    axs[0,0].set_title(f'Phi : Delta={str(int(dvar*1e-3)).zfill(3)} : step={Phi_step*1e-3}')
    
    var, dvar, lvls = minmax(W_10[i], W_step)
    pax[1].contour(lat_10, lon_10/15%24, var, colors='k', levels=lvls, linewidths=.5)
    axs[0,1].set_title(f'W : Delta={str(int(dvar*1e-3)).zfill(2)} : step={W_step*1e-3}')
    
    var, dvar, lvls = minmax(Phi_1[i], Phi_step)
    pax[2].contour(lat_1, lon_1/15%24, var, colors='k', levels=lvls, linewidths=.5)
    axs[1,0].set_title(f'Phi : Delta={str(int(dvar*1e-3)).zfill(3)} : step={Phi_step*1e-3}')
    
    var, dvar, lvls = minmax(W_1[i], W_step)
    pax[3].contour(lat_1, lon_1/15%24, var, colors='k', levels=lvls, linewidths=.5)
    axs[1,1].set_title(f'W : Delta={str(int(dvar*1e-3)).zfill(2)} : step={W_step*1e-3}')

    plt.suptitle(f'time index {str(t).zfill(3)}')
    
    axs[0,0].text(0, .5, '10s input', ha='right', va='center', transform=axs[0,0].transAxes)
    axs[1,0].text(0, .5, '01s input', ha='right', va='center', transform=axs[1,0].transAxes)
    
    plt.savefig(pjoin(path_out, f't_{str(t).zfill(3)}.png'), bbox_inches='tight')
    
    plt.close('all')
plt.ion()
