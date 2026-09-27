#%% Import

import os
from os.path import join as pjoin
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from lompe.utils.conductance import hardy_EUV
import apexpy
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy
import mat73
import textwrap

#%% Define input and output paths

path_B = '/home/bing/Dropbox/work/data/DTU_data/B_all.mat'

base = '/home/bing/Dropbox/work/projects/iLompe/storm/'
path_data = pjoin(base, 'data')
path_data_SSC = pjoin(path_data, 'steady_state_cheat')
path_data_TD = pjoin(path_data, 'time_dependent')
path_figures = pjoin(base, 'figures')
path_figures_SSC = pjoin(path_figures, 'steady_state_cheat')
path_figures_TD = pjoin(path_figures, 'time_dependent')

for path in [path_data, path_data_SSC, path_data_TD,
             path_figures, path_figures_SSC, path_figures_TD]:
    os.makedirs(path, exist_ok=True)

#%% Load data

dat = mat73.loadmat(path_B)
dat['sites'] = np.array(textwrap.wrap(dat['sites'], 3))

stations = dat['sites']
st_loc = np.zeros((len(stations), 2))
st_loc[:, 0] = dat['longitude']
st_loc[:, 1] = dat['geod_latitude']
st_loc = pd.DataFrame(st_loc, columns=['glon', 'glat'])
st_loc.insert(0, 'IAGA', stations)

t_MJD = dat['t'][6110:6480+1]
#t_MJD = dat['t'][6110:6140+1]
times = np.array([datetime(2000, 1, 1) + timedelta(days=t) for t in t_MJD])
ts = np.array([(t-times[0]).seconds for t in times])

#%% Define grid

RE = 6371.2e3
hI = 110e3
RI = RE+hI

projection = lompe.cs.CSprojection((-10, 68), (1, 0.35))
grid = lompe.cs.CSgrid(projection, 6500e3, 6500e3, 100e3, 100e3, R=RI)

#%% Plot grid

plt.ioff()
plt.figure(figsize=(10, 10))
ax = plt.gca()

plt.plot(grid.xi.flatten(), grid.eta.flatten(), '.', color='tab:blue', label='Inner grid', markersize=6)

xi, eta = grid.projection.geo2cube(st_loc['glon'], st_loc['glat'])
plt.plot(xi, eta, '*', markersize=20, color='w')
plt.plot(xi, eta, '*', markersize=14, color='k', label='Observatory')

ax.set_axis_off()

ax.text(0.5, -.04, '$\u03be$', fontsize=20, transform=ax.transAxes)
ax.text(-0.04, 0.5, '$\u03b7$', fontsize=20, transform=ax.transAxes)


plt.title('Cubed sphere grid (Greenland)', fontsize=20)

ax.set_aspect('equal')

ax.legend(fontsize=12, loc=1)

plt.savefig('/home/bing/Dropbox/work/projects/iLompe/storm/figures/grid.png', bbox_inches='tight')
plt.close('all')
plt.ion()

#%% Constant used for conductance model

Kp = 5 # for Hardy conductance model

#%% Loop over all data and make steady-state model
    
dE_all = np.zeros(dat['E_all'].shape)
dN_all = np.zeros(dat['N_all'].shape)
dZ_all = np.zeros(dat['Z_all'].shape)

dE_all[1:, :] = dat['E_all'][1:]*1e-9 - dat['E_all'][:-1]*1e-9
dN_all[1:, :] = dat['N_all'][1:]*1e-9 - dat['N_all'][:-1]*1e-9
dZ_all[1:, :] = dat['Z_all'][1:]*1e-9 - dat['Z_all'][:-1]*1e-9

sm_var, sm_coo = [], []
dsm_var, dsm_coo = [], []
SHP_t = []
for i, t in tqdm(enumerate(times), total=times.size):

    sm_var.append(np.vstack((dat['E_all'][i]*1e-9, dat['N_all'][i]*1e-9, dat['Z_all'][i]*1e-9)))
    sm_coo.append(np.vstack((st_loc['glon'], st_loc['glat'])))
    
    dsm_var.append(np.vstack((dE_all[i], dN_all[i], dZ_all[i])))
    dsm_coo.append(np.vstack((st_loc['glon'], st_loc['glat'])))
    
    # conductance
    SHP_t.append((lambda lon = grid.lon, lat = grid.lat, _Kp=Kp, _t=t: hardy_EUV(lon, lat, _Kp, _t, 'hall'    ),
                  lambda lon = grid.lon, lat = grid.lat, _Kp=Kp, _t=t: hardy_EUV(lon, lat, _Kp, _t, 'pedersen')))


sm_t = lompe.TimeSeries(values=sm_var, coordinates=sm_coo, 
                        times=ts, datatype='ground_mag', error=10e-9, iweight=0.4)

dsm_t = lompe.TimeSeries(values=dsm_var, coordinates=dsm_coo, 
                        times=ts, datatype='ground_mag', error=10e-9, iweight=0.4)

del sm_var, sm_coo
del dsm_var, dsm_coo

#%% Init model
    
model = lompe.Emodel(grid, Hall_Pedersen_conductance_t = SHP_t, times = list(ts))

#%% Estimating Q and getting init

model.reset_timeseries()
model.add_timeseries(sm_t)

# Create/add Lompe regularization object
#model.add_regularization(lompe.Regularizer(model.gH, lreg=2e0))
model.add_regularization(lompe.Regularizer(model.gH, lreg=1e1))
model.get_SS(times=ts)
model.estimate_Q(cond=1000)

#%% Estimate induction from steady state solution

def recond(X, cond=1e2, inflate=False, inv=False):
        U, s, Vh = scipy.linalg.svd(X)
        scale = np.sum(s)
        T = s[0] / cond
        s[s<=T] = T
        
        if inflate:
            scale /= np.sum(s)    
        else:
            scale = 1
        
        if inv:
            S = np.zeros((Vh.shape[0], U.shape[1]))
            np.fill_diagonal(S, 1/s)
            return Vh.T.dot(S).dot(U.T) / scale
        else:
            S = np.zeros((U.shape[1], Vh.shape[0]))
            np.fill_diagonal(S, s)
            return U.dot(S).dot(Vh) * scale

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop

# Scale Bc : mapping m_DF to dBr (dt*Br/dt)
Bc = Bc_ * 10

c_factor = scipy.linalg.cho_factor(Bc.T.dot(Bc), overwrite_a=False, check_finite=False)

m_DF_SS = []
for i, t in tqdm(enumerate(times), total=len(times)):
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i]) # reset

    # Mapping of m_CF to Br at r=RI
    Bs = model.builder._B_df_matrix_CF(r=6371.2e3)
    _, _, Bs = np.split(Bs, 3)
    Bs = recond(Bs, cond=1e3, inflate=True)

    # Mapping dm_CF to m_DF
    #Bcd = scipy.linalg.lstsq(Bc.T.dot(Bc), Bc.T.dot(Bs), lapack_driver='gelsy')[0]
    Bcd = scipy.linalg.cho_solve(c_factor, Bc.T.dot(Bs), check_finite=False)

    # Calculate Cstp
    if (i+1) == len(times):
        continue
    else:
        m_DF_SS.append(Bcd.dot(model.m_CF_SS[i+1] - model.m_CF_SS[i]))
m_DF_SS.append(m_DF_SS[-1]) # just to make them the same dimension...

import copy
m_CF_SS = copy.deepcopy(model.m_CF_SS)

#%%

np.save(pjoin(path_data_SSC, 'mss.npy'), m_CF_SS)
np.save(pjoin(path_data_SSC, 'mcs.npy'), m_DF_SS)

#%% Kalman filter

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)

model.reset_regularization()
model.add_regularization(lompe.Regularizer(model.gH, lreg=5e-1))

model.solve_kalman(times=ts)

#%%

np.save(pjoin(path_data_TD, 'mss.npy'), model.mss)
np.save(pjoin(path_data_TD, 'mcs.npy'), model.mcs)

#%% Steady state cheat

mss = np.load(pjoin(path_data_SSC, 'mss.npy'))
mcs = np.load(pjoin(path_data_SSC, 'mcs.npy'))

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):
    
    apex = apexpy.Apex(t)
    
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = mss[i]
    model.m_DF = mcs[i]
    
    # Plot results and save it
    date = f'{str(t.year).zfill(4)}_{str(t.month).zfill(2)}_{str(t.day).zfill(2)}_{str(t.hour).zfill(2)}_{str(t.minute).zfill(2)}_{str(t.second).zfill(2)}'
    filename = pjoin(path_figures_SSC, f'{date}.png')
    lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': filename, 'dpi' : 200}, induction=True)
    plt.close('all')
plt.ion()

#%% Kalman filter

mss = np.load(pjoin(path_data_TD, 'mss.npy'))
mcs = np.load(pjoin(path_data_TD, 'mcs.npy'))

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):
    
    apex = apexpy.Apex(t)
    
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = mss[:, i]
    model.m_DF = mcs[:, i]
    
    # Plot results and save it
    date = f'{str(t.year).zfill(4)}_{str(t.month).zfill(2)}_{str(t.day).zfill(2)}_{str(t.hour).zfill(2)}_{str(t.minute).zfill(2)}_{str(t.second).zfill(2)}'
    filename = pjoin(path_figures_TD, f'{date}.png')
    lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': filename, 'dpi' : 200}, induction=True)
    plt.close('all')
plt.ion()


#%%
mss_SS = np.load(pjoin(path_data_SSC, 'mss.npy'))
mcs_SS = np.load(pjoin(path_data_SSC, 'mcs.npy'))
mss_TD = np.load(pjoin(path_data_TD, 'mss.npy'))
mcs_TD = np.load(pjoin(path_data_TD, 'mcs.npy'))

mss_SS_p = [np.linalg.norm(m) for m in mss_SS] 
mcs_SS_p = [np.linalg.norm(m) for m in mcs_SS] 
mss_TD_p = [np.linalg.norm(m) for m in mss_TD.T] 
mcs_TD_p = [np.linalg.norm(m) for m in mcs_TD.T] 

fig, axs = plt.subplots(2, 1, figsize=(15, 10))
axs[0].plot(mss_SS_p, alpha=1)
axs[0].plot(mss_TD_p, alpha=1)

axs[1].plot(mcs_SS_p, alpha=1)
axs[1].plot(mcs_TD_p, alpha=1)
