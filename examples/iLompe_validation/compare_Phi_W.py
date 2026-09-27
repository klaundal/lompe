#%%

import os
import numpy as np
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm

#%%

base = '/home/bing/Dropbox/work/projects/iLompe/validation'

#%% Grid

RI = 6.5e6

position = (0, 90) # lon, lat
orientation = 0
L, W, Lres, Wres = 5e7, 5e7, 150.e3, 150.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = RI)

#%% meta

lw = 0.5
Phi_c, W_c = 'tab:blue', 'tab:orange'

Phi_max, dPhi = 170e3, 10e3
Phi_lvls = np.arange(-Phi_max, Phi_max+dPhi, dPhi)

W_max, dW = 35e3, 0.1e3#2e3
W_lvls = np.arange(-W_max, W_max+dW, dW)

#%% Pynamit - Not interpolated

path_in = os.path.join(base, 'data', 'results_mage_2011_vars')
path_out = os.path.join(base, 'figures', 'Phi_W_Pynamit')

Phi = np.load(os.path.join(path_in, 'Phi.npy'))
W = np.load(os.path.join(path_in, 'W.npy'))
lat = np.load(os.path.join(path_in, 'lat.npy'))
lon = np.load(os.path.join(path_in, 'lon.npy'))

f = grid.ingrid(lon, lat)
xi, eta = grid.projection.geo2cube(lon[f], lat[f])

plt.ioff()
for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    fig, axs = plt.subplots(1, 2, figsize=(20, 10), sharex=True, sharey=True)
    
    axs[0].tricontour(xi, eta, Phi[i][f], linewidths=lw, colors=Phi_c, levels=Phi_lvls)
    axs[1].tricontour(xi, eta, W[i][f], linewidths=lw, colors=W_c, levels=W_lvls)
    
    for ax in axs:
        ax.set_axis_off()
        ax.set_aspect('equal')
    
    for la in np.arange(30, 90, 10):
        xi_, eta_ = grid.projection.geo2cube(np.linspace(0, 360, 1000), np.ones(1000)*la)
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    for lo in np.arange(0, 360, 30):
        xi_, eta_ = grid.projection.geo2cube(np.ones(1000)*lo, np.linspace(0, 90, 1000))
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    
    plt.suptitle(f'Time index : {i}')
    axs[0].set_title('Electric potential')
    axs[1].set_title('Stream function')    
    
    axs[0].set_xlim(grid.xi.min(), grid.xi.max())
    axs[0].set_ylim(grid.eta.min(), grid.eta.max())
    
    plt.savefig(os.path.join(path_out, f'{i}.png'), bbox_inches='tight')
plt.ion()    

#%% Pynamit - Interpolated

path_in = os.path.join(base, 'data', 'results_mage_2011_vars')
path_out = os.path.join(base, 'figures', 'Phi_W_Pynamit_interpolated')

Phi = np.load(os.path.join(path_in, 'Phi_interpolated.npy'))
W = np.load(os.path.join(path_in, 'W_interpolated.npy'))

xi, eta = grid.xi.flatten(), grid.eta.flatten()

plt.ioff()
for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    fig, axs = plt.subplots(1, 2, figsize=(20, 10), sharex=True, sharey=True)
    
    axs[0].tricontour(xi, eta, Phi[i].flatten(), linewidths=lw, colors=Phi_c, levels=Phi_lvls)
    axs[1].tricontour(xi, eta, W[i].flatten(), linewidths=lw, colors=W_c, levels=W_lvls)
    
    for ax in axs:
        ax.set_axis_off()
        ax.set_aspect('equal')
    
    for la in np.arange(30, 90, 10):
        xi_, eta_ = grid.projection.geo2cube(np.linspace(0, 360, 1000), np.ones(1000)*la)
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    for lo in np.arange(0, 360, 30):
        xi_, eta_ = grid.projection.geo2cube(np.ones(1000)*lo, np.linspace(0, 90, 1000))
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    
    plt.suptitle(f'Time index : {i}')
    axs[0].set_title('Electric potential')
    axs[1].set_title('Stream function')    
    
    axs[0].set_xlim(grid.xi.min(), grid.xi.max())
    axs[0].set_ylim(grid.eta.min(), grid.eta.max())
    
    plt.savefig(os.path.join(path_out, f'{i}.png'), bbox_inches='tight')
plt.ion()

#%% Lompe - Synthetic truth

path_in = os.path.join(base, 'data', 'synthetic_data')
path_out = os.path.join(base, 'figures', 'Phi_W_synthetic_truth')

Phi = np.load(os.path.join(path_in, 'Phi.npy'))
W = np.load(os.path.join(path_in, 'W.npy'))

xi, eta = grid.xi.flatten(), grid.eta.flatten()

plt.ioff()
for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    fig, axs = plt.subplots(1, 2, figsize=(20, 10), sharex=True, sharey=True)
    
    axs[0].tricontour(xi, eta, Phi[i].flatten(), linewidths=lw, colors=Phi_c, levels=Phi_lvls)
    axs[1].tricontour(xi, eta, W[i].flatten(), linewidths=lw, colors=W_c, levels=W_lvls)
    
    for ax in axs:
        ax.set_axis_off()
        ax.set_aspect('equal')
    
    for la in np.arange(30, 90, 10):
        xi_, eta_ = grid.projection.geo2cube(np.linspace(0, 360, 1000), np.ones(1000)*la)
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    for lo in np.arange(0, 360, 30):
        xi_, eta_ = grid.projection.geo2cube(np.ones(1000)*lo, np.linspace(0, 90, 1000))
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    
    plt.suptitle(f'Time index : {i}')
    axs[0].set_title('Electric potential')
    axs[1].set_title('Stream function')    
    
    axs[0].set_xlim(grid.xi.min(), grid.xi.max())
    axs[0].set_ylim(grid.eta.min(), grid.eta.max())
    
    plt.savefig(os.path.join(path_out, f'{i}.png'), bbox_inches='tight')
plt.ion()

#%% iLompe - Steady-state solver

path_in = os.path.join(base, 'data', 'steady_state_solve')
path_out = os.path.join(base, 'figures', 'Phi_W_iLompe_steady_state')

Phi = np.load(os.path.join(path_in, 'Phi.npy'))
W = np.load(os.path.join(path_in, 'W.npy'))

xi, eta = grid.xi.flatten(), grid.eta.flatten()

plt.ioff()
for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    fig, axs = plt.subplots(1, 2, figsize=(20, 10), sharex=True, sharey=True)
    
    axs[0].tricontour(xi, eta, Phi[i].flatten(), linewidths=lw, colors=Phi_c, levels=Phi_lvls)
    axs[1].tricontour(xi, eta, W[i].flatten(), linewidths=lw, colors=W_c, levels=W_lvls)
    
    for ax in axs:
        ax.set_axis_off()
        ax.set_aspect('equal')
    
    for la in np.arange(30, 90, 10):
        xi_, eta_ = grid.projection.geo2cube(np.linspace(0, 360, 1000), np.ones(1000)*la)
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    for lo in np.arange(0, 360, 30):
        xi_, eta_ = grid.projection.geo2cube(np.ones(1000)*lo, np.linspace(0, 90, 1000))
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    
    plt.suptitle(f'Time index : {i}')
    axs[0].set_title('Electric potential')
    axs[1].set_title('Stream function')    
    
    axs[0].set_xlim(grid.xi.min(), grid.xi.max())
    axs[0].set_ylim(grid.eta.min(), grid.eta.max())
    
    plt.savefig(os.path.join(path_out, f'{i}.png'), bbox_inches='tight')
plt.ion()

#%% iLompe - Time-dependent solver

path_in = os.path.join(base, 'data', 'time_dependent_solve')
path_out = os.path.join(base, 'figures', 'Phi_W_iLompe_time_dependent')

Phi = np.load(os.path.join(path_in, 'Phi.npy'))
W = np.load(os.path.join(path_in, 'W.npy'))

xi, eta = grid.xi.flatten(), grid.eta.flatten()

plt.ioff()
for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    fig, axs = plt.subplots(1, 2, figsize=(20, 10), sharex=True, sharey=True)
    
    axs[0].tricontour(xi, eta, Phi[i].flatten(), linewidths=lw, colors=Phi_c, levels=Phi_lvls)
    axs[1].tricontour(xi, eta, W[i].flatten(), linewidths=lw, colors=W_c, levels=W_lvls)
    
    for ax in axs:
        ax.set_axis_off()
        ax.set_aspect('equal')
    
    for la in np.arange(30, 90, 10):
        xi_, eta_ = grid.projection.geo2cube(np.linspace(0, 360, 1000), np.ones(1000)*la)
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    for lo in np.arange(0, 360, 30):
        xi_, eta_ = grid.projection.geo2cube(np.ones(1000)*lo, np.linspace(0, 90, 1000))
        axs[0].plot(xi_, eta_, color='k', linewidth=.2)
        axs[1].plot(xi_, eta_, color='k', linewidth=.2)
    
    plt.suptitle(f'Time index : {i}')
    axs[0].set_title('Electric potential')
    axs[1].set_title('Stream function')    
    
    axs[0].set_xlim(grid.xi.min(), grid.xi.max())
    axs[0].set_ylim(grid.eta.min(), grid.eta.max())
    
    plt.savefig(os.path.join(path_out, f'{i}.png'), bbox_inches='tight')
plt.ion()
