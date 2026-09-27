#%% Import

import os
from os.path import join as pjoin
import numpy as np
from datetime import datetime
import apexpy
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy
from netCDF4 import Dataset
from polplot import Polarplot
from icreader import SplineImage

#%% Define input and output paths

base = '/home/bing/Dropbox/work/projects/iLompe/fasil/'
path_data = pjoin(base, 'data')
path_data_SSC = pjoin(path_data, 'steady_state_cheat')
path_data_TD = pjoin(path_data, 'time_dependent')
path_figures = pjoin(base, 'figures')
path_figures_SSC = pjoin(path_figures, 'steady_state_cheat')
path_figures_TD = pjoin(path_figures, 'time_dependent')

for path in [path_data, path_data_SSC, path_data_TD,
             path_figures, path_figures_SSC, path_figures_TD]:
    os.makedirs(path, exist_ok=True)

#%% Load supermag data

nc = Dataset(pjoin(path_data, 'SuperMAG_60s_custom_20000623_000000_to_235859_rev-0006.1766126878.netcdf'), 'r')

Be = nc['dbe_geo'][:].filled(np.nan)*1e-9
Bn = nc['dbn_geo'][:].filled(np.nan)*1e-9
Bu = -nc['dbz_geo'][:].filled(np.nan)*1e-9

year = nc['time_yr'][:].filled(np.nan).astype(int)
month = nc['time_mo'][:].filled(np.nan).astype(int)
day = nc['time_dy'][:].filled(np.nan).astype(int)
hour = nc['time_hr'][:].filled(np.nan).astype(int)
minute = nc['time_mt'][:].filled(np.nan).astype(int)
second = nc['time_sc'][:].filled(np.nan).astype(int)

times = np.array([datetime(yr, mo, dy, hr, mt, sc) for (yr, mo, dy, hr, mt, sc) in zip(year, month, day, hour, minute, second)])

lat = nc['glat'][:].filled(np.nan)
lon = nc['glon'][:].filled(np.nan)

nc.close()

f = (datetime(2000, 6, 23, 12, 38) <= times) & (times <= datetime(2000, 6, 23, 15, 6))
times = times[f]
ts = np.array([(t-times[0]).seconds for t in times])
Be, Bn, Bu = Be[f], Bn[f], Bu[f]
lat, lon = lat[f], lon[f]

#%% Load conductance data

sI = SplineImage(pjoin(path_data, 'or_0150.nc'), spatial_extrapolation_fill=0)

#%% Define grid

RE = 6371.2e3
hI = 110e3
RI = RE+hI

# set up grid
position = (0, 90) # lon, lat
orientation = 0
L, W, Lres, Wres = 5e7, 5e7, 200.e3, 200.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = RI)

#%% Get data inside grid

f = grid.ingrid(lon[0, :], lat[0, :])
lon, lat = lon[:, f], lat[:, f]
Be, Bn, Bu = Be[:, f], Bn[:, f], Bu[:, f]

#%% Calculate backwarddiff of B

dBe, dBn, dBu = np.zeros(Be.shape), np.zeros(Bn.shape), np.zeros(Bu.shape)

dBe[1:, :] = (Be[1:, :] - Be[:-1, :]) / 60
dBn[1:, :] = (Bn[1:, :] - Bn[:-1, :]) / 60
dBu[1:, :] = (Bu[1:, :] - Bu[:-1, :]) / 60

#%% Plot grid

plt.ioff()
plt.figure(figsize=(10, 10))
ax = plt.gca()
pax = Polarplot(ax, minlat=40)
pax.coastlines(color='brown', linewidth=.7)

pax.scatter(grid.lat.flatten(), grid.lon.flatten()/15%24, s=6, marker='.', color='tab:blue', label='Inner grid')

pax.scatter(lat[0, :], lon[0, :]/15%24, s=20, marker='*', color='w')
pax.scatter(lat[0, :], lon[0, :]/15%24, s=14, marker='*', color='k', label='Observatory')

plt.title('Cubed sphere grid (Greenland)', fontsize=20)

ax.legend(fontsize=12, loc=1)

plt.savefig('/home/bing/Dropbox/work/projects/iLompe/fasil/figures/grid.png', bbox_inches='tight')
plt.close('all')
plt.ion()

#%% Loop over all data and make steady-state model

from lompe.utils import sunlight
from lompe.utils.conductance import EUV_conductance

def H_gen(t, coord_sys='geo'):    
    def interpolator(lon, lat):
        sI.set_space(lon=lon, lat=lat, coord_sys=coord_sys)
        sI.set_time(t)
        sza = sunlight.sza(lat, lon, t)
        F107 = 100
        hop = 'h'
        calibration = 'MoenBrekke1993'
        EUV = EUV_conductance(sza, F107, hop, calibration=calibration).reshape(lon.shape)
        return np.sqrt(sI.H**2 + EUV**2 + 1)
    return interpolator

def P_gen(t, coord_sys='geo'):    
    def interpolator(lon, lat):
        sI.set_space(lon=lon, lat=lat, coord_sys=coord_sys)
        sI.set_time(t)
        sza = sunlight.sza(lat, lon, t)
        F107 = 100
        hop = 'p'
        calibration = 'MoenBrekke1993'
        EUV = EUV_conductance(sza, F107, hop, calibration=calibration).reshape(lon.shape)
        return np.sqrt(sI.P**2 + EUV**2 + 1)
    return interpolator

sm_var, sm_coo = [], []
dsm_var, dsm_coo = [], []
SHP_t = []
for i, t in tqdm(enumerate(times), total=times.size):

    Be_, Bn_, Bu_ = Be[i], Bn[i], Bu[i]
    
    f = np.isnan(Be_) | np.isnan(Bn_) | np.isnan(Bu_)
    
    Be_, Bn_, Bu_ = Be_[~f], Bn_[~f], Bu_[~f]
    dBe_, dBn_, dBu_ = dBe[i][~f], dBn[i][~f], dBu[i][~f]
    lat_, lon_ = lat[i][~f], lon[i][~f]

    sm_var.append(np.vstack((Be_, Bn_, Bu_)))
    sm_coo.append(np.vstack((lon_, lat_)))
    
    dsm_var.append(np.vstack((dBe_, dBn_, dBu_)))
    dsm_coo.append(np.vstack((lon_, lat_)))
    
    # conductance
    SHP_t.append((H_gen(t), P_gen(t)))

sm_t = lompe.TimeSeries(values=sm_var, coordinates=sm_coo, 
                        times=ts, datatype='ground_mag', error=10e-9, iweight=0.4)

dsm_t = lompe.TimeSeries(values=dsm_var, coordinates=dsm_coo, 
                        times=ts, datatype='dB_ground_mag', error=10e-9, iweight=0.4)

del sm_var, sm_coo
del dsm_var, dsm_coo

#%% Init model
    
model = lompe.Emodel(grid, Hall_Pedersen_conductance_t = SHP_t, times = list(ts))

#%% Estimating Q and getting init

model.reset_timeseries()
model.add_timeseries(sm_t)

# Create/add Lompe regularization object
#model.add_regularization(lompe.Regularizer(model.gH, lreg=1e1))
model.add_regularization(lompe.Regularizer(model.gH, lreg=3e0))
model.get_SS(times=ts)
model.estimate_Q(cond=1000)

import copy
m_CF_SS = copy.deepcopy(model.m_CF_SS)

#%%

t = ts[10]

tid = np.argmin(abs(np.array(model.timesc) - t))
mnorm, rnorm = [], []

loop = tqdm(np.linspace(-5, 1, 200), total=200)
for l1 in loop:
    model.add_regularization(lompe.Regularizer(model.gH, lreg=10**l1))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)

    # Get data at t
    model.add_timeseries_subset(t)

    # Run solver
    model.solve_steady_state()

    m = np.copy(model.m_CF)

    mnorm.append(np.linalg.norm(m))
    
    res = model.d - model.G_CF.dot(m)
    rnorm.append(res.T.dot(np.diag(model.Cdinv)).dot(res))


plt.figure()
plt.loglog(rnorm, mnorm, '.-')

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
#Bc = Bc_ * 60
Bc = Bc_ * 1

c_factor = scipy.linalg.cho_factor(Bc.T.dot(Bc), overwrite_a=False, check_finite=False)
Bcd = scipy.linalg.cho_solve(c_factor, Bc.T, check_finite=False)

m_DF_SS = []
Bs_old = 0
for i, t in tqdm(enumerate(times), total=len(times)):
    
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i])
    #Bs = model.builder._B_df_matrix_CF(r=6371.2e3)
    Bs = model.builder._B_df_matrix_CF(r=RI)
    _, _, Bs = np.split(Bs, 3)
    
    if i == 0:
        m_DF_SS.append(np.zeros(model.m_CF_SS[0].shape))
    else:
        dBr = (Bs.dot(model.m_CF_SS[i]) - Bs_old.dot(model.m_CF_SS[i-1])) / 60
        m_DF_SS.append(Bcd.dot(dBr))
        #m_DF_SS.append(scipy.linalg.cho_solve(c_factor, Bc.T.dot(dBr), check_finite=False))
    Bs_old = Bs
        
#%% Save steady state solutions and cheat

np.save(pjoin(path_data_SSC, 'mss.npy'), m_CF_SS)
np.save(pjoin(path_data_SSC, 'mcs.npy'), m_DF_SS)

#%% Diffusion test
from time import time

t0 = time()
def diffuse(Br_0):
    GBr = np.split(model.builder._B_df_matrix_CF(r=6371e3+110e3), 3)[-1]

    De, Dn = model.gH.De_E, model.gH.Dn_E
    L = De.T@De + Dn.T@Dn
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
    S = np.maximum(S, 0.04) # Avoid division by zero
    mu0 = 1.256e-6
    nu = 1/(mu0*S)
    
    Br_c = Br_0 + 0
    for _ in range(60*1e2):
        dBrdt = nu*40000*(L@Br_c)
        dBr = dBrdt*1*1e-2
        Br_c = Br_c - dBr

    GTG = GBr.T@GBr
    reg = 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
    mstp = np.linalg.solve(GTG + reg, GBr.T@Br_c)
    return mstp, Br_c

i = 0
t = model.timesm[i]
tid = np.argmin(abs(np.array(model.timesc) - t))
model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)

mst = m_CF_SS[i]
Bs = np.split(model.builder._B_df_matrix_CF(r=RE+110e3), 3)[-1]
Brt = Bs.dot(mst)

mstp, Brtp_ = diffuse(Brt)

i += 1
t = model.timesm[i]
tid = np.argmin(abs(np.array(model.timesc) - t))
model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
Bs = np.split(model.builder._B_df_matrix_CF(r=RE+110e3), 3)[-1]
Brtp = Bs@mstp

vmax = np.max(abs(Brt))
fig, axs = plt.subplots(1, 2)
axs[0].imshow(Brt.reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
axs[1].imshow(Brtp.reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')

#fig = plt.figure()
#plt.imshow((Brt-Brtp).reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')

print(time() - t0)

#%% Diffusion test 2

import scipy.sparse as sp
import scipy.sparse.linalg

t0 = time()

def diffuse_single_matrix_2nd_order(Br_0, model, dt=60.0):
    # 1. Physics & Units (CRITICAL: Keep your h_eff fix!)
    h_eff = 20000.0 
    mu0 = 1.256e-6
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
    S = np.maximum(S, 0.04)
    nu_vec = h_eff / (mu0 * S)
    
    # 2. Construct Operator A = nu * L
    De, Dn = model.gH.De_E, model.gH.Dn_E
    L = (De.T @ De + Dn.T @ Dn)
    
    Nu_diag = sp.diags(nu_vec)
    A = Nu_diag @ L

    # 3. Construct the 2nd Order System Matrix
    # Expansion: I + (dt)A + 0.5*(dt)A^2
    # This mimics exp(At) much better than the 1st order version.
    
    dtA = A * dt
    N = A.shape[0]
    I = sp.eye(N)
    
    # The Matrix (Single Operation)
    # This creates a "stiffer" filter that kills high-freq noise
    M = I + dtA + 0.5 * (dtA @ dtA)
    
    # 4. Solve
    Br_diffused_flat = sp.linalg.spsolve(M, Br_0.flatten())
    
    # 5. Project Back
    GBr = model.builder._B_df_matrix_CF(r=6371e3+110e3)[2*2209:]
    GTG = GBr.T @ GBr
    reg = 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
    mstp = np.linalg.solve(GTG + reg, GBr.T @ Br_diffused_flat)
    
    return mstp, Br_diffused_flat

i = 0
t = model.timesm[i]
tid = np.argmin(abs(np.array(model.timesc) - t))
model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)

mst = m_CF_SS[i]
Bs = np.split(model.builder._B_df_matrix_CF(r=RE+110e3), 3)[-1]
Brt = Bs.dot(mst)

mstp, Brtp_ = diffuse_single_matrix_2nd_order(Brt, model)

i += 1
t = model.timesm[i]
tid = np.argmin(abs(np.array(model.timesc) - t))
model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
Bs = np.split(model.builder._B_df_matrix_CF(r=RE+110e3), 3)[-1]
Brtp = Bs@mstp

vmax = np.max(abs(Brt))
fig, axs = plt.subplots(1, 2)
axs[0].imshow(Brt.reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
axs[1].imshow(Brtp.reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')

print(time() - t0)

#%% Diffusion test 2 - Matrix

import scipy.sparse as sp
import scipy.sparse.linalg

t0 = time()

def diffusion_matrix(dt=60.0):
    # 1. Physics & Units (CRITICAL: Keep your h_eff fix!)
    h_eff = 30000.0 
    mu0 = 1.256e-6
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
    #S = np.maximum(S, 0.04)
    nu_vec = h_eff / (mu0 * S)
    
    # 2. Construct Operator A = nu * L
    De, Dn = model.gH.De_E, model.gH.Dn_E
    L = (De.T @ De + Dn.T @ Dn)
    
    Nu_diag = sp.diags(nu_vec)
    A = Nu_diag @ L

    # 3. Construct the 2nd Order System Matrix
    # Expansion: I + (dt)A + 0.5*(dt)A^2
    # This mimics exp(At) much better than the 1st order version.
    
    dtA = A * dt
    N = A.shape[0]
    I = sp.eye(N)
    
    # The Matrix (Single Operation)
    # This creates a "stiffer" filter that kills high-freq noise
    M = I + dtA + 0.5 * (dtA @ dtA)
    
    # 4. Solve
    Minv = sp.linalg.spsolve(M, I)
        
    return Minv

i = 0
t = model.timesm[i]
tid = np.argmin(abs(np.array(model.timesc) - t))
model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)

mst = m_CF_SS[i]
Bs = np.split(model.builder._B_df_matrix_CF(r=RE+110e3), 3)[-1]
Brt = Bs.dot(mst)

Minv = diffusion_matrix()

#i += 1
#t = model.timesm[i]
#tid = np.argmin(abs(np.array(model.timesc) - t))
#model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
#Bs = np.split(model.builder._B_df_matrix_CF(r=RE+110e3), 3)[-1]
Brtp = Minv@Brt

vmax = np.max(abs(Brt))
fig, axs = plt.subplots(1, 2)
axs[0].imshow(Brt.reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
axs[1].imshow(Brtp.reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')

print(time() - t0)

#%% Kalman filter

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)

model.reset_regularization()
#model.add_regularization(lompe.Regularizer(model.gH, lreg=5e-1))
model.add_regularization(lompe.Regularizer(model.gH, lreg=2e0))

#model.solve_kalman(times=ts)
model.solve_kalman_2(times=ts)

#%%

def diffuse(Br_0):
    GBr = model.builder._B_df_matrix_CF(r=6371e3+110e3)[2*2209:]

    De, Dn = model.gH.De_E, model.gH.Dn_E
    L = De.T@De + Dn.T@Dn
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
    #S = np.maximum(S, 0.04)
    #S = np.maximum(S, 1)
    #S = np.maximum(S, 1e-2)
    mu0 = 1.256e-6
    nu = 1/(mu0*S)
    
    Br_c = Br_0 + 0
    for _ in range(60*100):
        dBrdt = nu*20000*(L@Br_c)
        dBr = dBrdt*1*1e-2
        Br_c = Br_c - dBr

    GTG = GBr.T@GBr
    reg = 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
    mstp = np.linalg.solve(GTG + reg, GBr.T@Br_c)
    return mstp

def diffuse_single_matrix_2nd_order(Br_0, dt=60.0):
    # 1. Physics & Units (CRITICAL: Keep your h_eff fix!)
    h_eff = 20000.0 
    mu0 = 1.256e-6
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
    S = np.maximum(S, 0.04)
    nu_vec = h_eff / (mu0 * S)
    
    # 2. Construct Operator A = nu * L
    De, Dn = model.gH.De_E, model.gH.Dn_E
    L = (De.T @ De + Dn.T @ Dn)
    
    Nu_diag = sp.diags(nu_vec)
    A = Nu_diag @ L

    # 3. Construct the 2nd Order System Matrix
    # Expansion: I + (dt)A + 0.5*(dt)A^2
    # This mimics exp(At) much better than the 1st order version.
    
    dtA = A * dt
    N = A.shape[0]
    I = sp.eye(N)
    
    # The Matrix (Single Operation)
    # This creates a "stiffer" filter that kills high-freq noise
    M = I + dtA + 0.5 * (dtA @ dtA)
    
    # 4. Solve
    Br_diffused_flat = sp.linalg.spsolve(M, Br_0.flatten())
    
    # 5. Project Back
    GBr = model.builder._B_df_matrix_CF(r=6371e3+110e3)[2*2209:]
    GTG = GBr.T @ GBr
    reg = 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
    mstp = np.linalg.solve(GTG + reg, GBr.T @ Br_diffused_flat)
    
    return mstp

def diffusion_matrix(dt=60.0):
    # 1. Physics & Units (CRITICAL: Keep your h_eff fix!)
    h_eff = 20000.0 
    mu0 = 1.256e-6
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
    S = np.maximum(S, 0.04)
    nu_vec = h_eff / (mu0 * S)
    
    # 2. Construct Operator A = nu * L
    De, Dn = model.gH.De_E, model.gH.Dn_E
    L = (De.T @ De + Dn.T @ Dn)
    
    Nu_diag = sp.diags(nu_vec)
    A = Nu_diag @ L

    # 3. Construct the 2nd Order System Matrix
    # Expansion: I + (dt)A + 0.5*(dt)A^2
    # This mimics exp(At) much better than the 1st order version.
    
    dtA = A * dt
    N = A.shape[0]
    I = sp.eye(N)
    
    # The Matrix (Single Operation)
    # This creates a "stiffer" filter that kills high-freq noise
    M = I + dtA + 0.5 * (dtA @ dtA)
    
    # 4. Solve
    Minv = sp.linalg.spsolve(M, I)
        
    return Minv


#%% Old velocity

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))

mss_diff = np.zeros((model.n_CF, model.ntm))
mss_ext = np.zeros((model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
Bcd = np.linalg.solve(Bc.T@Bc, Bc.T)
Bs_old = 0

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    Bs = model.builder._B_df_matrix_CF(r=RE+110e3)
    _, _, Bs = np.split(Bs, 3)
    if i == 0:
        Bs_old = Bs
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 1e-3 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    BsdBs = Bsd.dot(Bs_old)
    BsdBs = np.eye(BsdBs.shape[0])
    Bs_old = Bs
    
    # Scale Bc : mapping m_DF to dBr (dt*Br/dt)
    #Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
    BsdBc = Bsd.dot(Bc) # Calculated the CF electric field needed to produce dt * (dBr/dt)
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    
    ################### Predict ###################
    
    residual = model.d - G_B_CF@BsdBs@mst
    
    # diffuse
    Brt = Bs_old@mst
    mst_diff = diffuse(Brt)    
    residual = model.d - G_B_CF@mst_diff
    
    ################### Update ###################
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_CF = model.G_CF
    
    #d = np.hstack((residual, model.d*60))
    ##H = np.vstack((G_B_CF@BsdBc + G_B_DF, G_dB_CF@Bc))
    #H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc))
    
    #HTH = H.T@H
    #HTH += 1e-1 * np.median(np.diag(HTH)) * np.eye(HTH.shape[0])
    #mctp = scipy.linalg.solve(HTH, H.T@d)


    ###
    #alpha_static = 1e-11  # Controls how much we force the static field to be smooth/small
    #L = np.eye(BsdBc.shape[0])
    #H_static_reg = alpha_static * (L @ BsdBc)
    #d_static_reg = - alpha_static * (L @ mst)

    #d = np.hstack((residual, model.d*60, d_static_reg))
    #H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc, H_static_reg))
    
    #HTH = H.T@H
    #HTH += 1e-3 * np.median(np.diag(HTH)) * np.eye(HTH.shape[0])
    #mctp = scipy.linalg.solve(HTH, H.T@d)
    
    ###
    d = np.hstack((residual, model.d*60))
    H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc))
    
    HTH = H.T@H
    #HTH += 1e-1 * np.median(np.diag(HTH)) * np.eye(HTH.shape[0])
    LTL = BsdBc.T@BsdBc
    HTH += 1e1 * np.median(np.diag(HTH)) * LTL / np.median(np.diag(LTL))
    mctp_ext = scipy.linalg.solve(HTH, H.T@d)
    mstp_ext = BsdBc@mctp_ext

    ################### Extract ###################
    
    #mstp = BsdBs@mst + BsdBc@mctp

    mstp = mst_diff + mstp_ext
    Brtp = Bs@mstp
    mctp = Bcd@(Brtp-Brt)
    #mctp = mct_diff

    ################### Save ###################
    mss[:, i] = mstp
    
    mcs[:, i] = mctp

    mst = copy.deepcopy(mstp)

#%% Clean velocity formulation

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))

mss_diff = np.zeros((model.n_CF, model.ntm))
mss_ext = np.zeros((model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
Bcd = np.linalg.solve(Bc.T@Bc, Bc.T)
Bs_old = 0

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    Bs = model.builder._B_df_matrix_CF(r=RE+110e3)
    _, _, Bs = np.split(Bs, 3)
    if i == 0:
        Bs_old = Bs
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 1e-3 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    BsdBs = Bsd.dot(Bs_old)
    BsdBs = np.eye(BsdBs.shape[0])
    Bs_old = Bs
    
    # Scale Bc : mapping m_DF to dBr (dt*Br/dt)
    BsdBc = Bsd.dot(Bc) # Calculated the CF electric field needed to produce dt * (dBr/dt)
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    
    ################### Predict ###################
    
    residual = model.d - G_B_CF@BsdBs@mst
    
    # diffuse
    Brt = Bs_old@mst
    mst_diff = diffuse(Brt)
    #mst_diff = diffuse_single_matrix_2nd_order(Brt)
    residual = model.d - G_B_CF@mst_diff
    
    ################### Update ###################
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_CF = model.G_CF
    
    d = np.hstack((residual, model.d*60))
    H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc))
    
    HTH = H.T@H
    LTL = BsdBc.T@BsdBc
    HTH += 1e1 * np.median(np.diag(HTH)) * LTL / np.median(np.diag(LTL))
    mctp_ext = scipy.linalg.solve(HTH, H.T@d)
    mstp_ext = BsdBc@mctp_ext
    
    ################### Extract ###################

    mstp = mst_diff + mstp_ext
    Brtp = Bs@mstp
    mctp = Bcd@(Brtp-Brt)

    ################### Save ###################
    mss[:, i] = mstp
    
    mcs[:, i] = mctp

    mst = copy.deepcopy(mstp)

    mss_diff[:, i] = mst_diff
    mss_ext[:, i] = mstp_ext

#%% Clean velocity formulation - with implicit diffusion

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))

mss_diff = np.zeros((model.n_CF, model.ntm))
mss_ext = np.zeros((model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
Bcd = np.linalg.solve(Bc.T@Bc, Bc.T)
Bs_old = 0

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    Bs = model.builder._B_df_matrix_CF(r=RE+110e3)
    _, _, Bs = np.split(Bs, 3)
    if i == 0:
        Bs_old = Bs
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 1e-3 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    BsdBs = Bsd.dot(Bs_old)
    BsdBs = np.eye(BsdBs.shape[0])
    Bs_old = Bs
    
    # Scale Bc : mapping m_DF to dBr (dt*Br/dt)
    BsdBc = Bsd.dot(Bc) # Calculated the CF electric field needed to produce dt * (dBr/dt)
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    
    Minv = diffusion_matrix()
    
    ################### Predict ###################
    
    Brtp_diff = Minv@Bs_old@mst
    GTG = Bs.T@Bs
    GTG += 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
    mst_diff = np.linalg.solve(GTG, Bs@Brtp_diff)
    
    #mst_diff = Bsd@Minv@Bs_old@mst
    residual = model.d - G_B_CF@mst_diff
    
    ################### Update ###################
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_CF = model.G_CF
    
    d = np.hstack((residual, model.d*60))
    H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc))
    
    HTH = H.T@H
    LTL = BsdBc.T@BsdBc
    HTH += 1e1 * np.median(np.diag(HTH)) * LTL / np.median(np.diag(LTL))
    mctp_ext = scipy.linalg.solve(HTH, H.T@d)
    mstp_ext = BsdBc@mctp_ext
    
    ################### Extract ###################

    mstp = mst_diff + mstp_ext
    Brtp = Bs@mstp
    mctp = Bcd@(Brtp-Brt)

    ################### Save ###################
    mss[:, i] = mstp
    
    mcs[:, i] = mctp

    mst = copy.deepcopy(mstp)

    mss_diff[:, i] = mst_diff
    mss_ext[:, i] = mstp_ext

#%% Velocity formulation - no diffusion

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
Bcd = np.linalg.solve(Bc.T@Bc, Bc.T)
Bs_old = 0

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    Bs = model.builder._B_df_matrix_CF(r=RE+110e3)
    _, _, Bs = np.split(Bs, 3)
    if i == 0:
        Bs_old = Bs
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 1e-3 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    BsdBs = Bsd.dot(Bs_old)
    BsdBs = np.eye(BsdBs.shape[0])
    Bs_old = Bs
    
    # Scale Bc : mapping m_DF to dBr (dt*Br/dt)
    BsdBc = Bsd.dot(Bc) # Calculated the CF electric field needed to produce dt * (dBr/dt)
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    
    ################### Predict ###################
    
    residual = model.d - G_B_CF@BsdBs@mst
    
    ################### Update ###################
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_CF = model.G_CF
    
    d = np.hstack((residual, model.d*60))
    H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc))
    
    HTH = H.T@H
    LTL = BsdBc.T@BsdBc
    HTH += 1e2 * np.median(np.diag(HTH)) * LTL / np.median(np.diag(LTL))
    mctp = scipy.linalg.solve(HTH, H.T@d)
    
    ################### Extract ###################

    mstp = mst + BsdBc@mctp

    ################### Save ###################
    mss[:, i] = mstp    
    mcs[:, i] = mctp
    mst = copy.deepcopy(mstp)


#%% Clean velocity formulation - with implicit diffusion - Kalman filter

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))

mss_diff = np.zeros((model.n_CF, model.ntm))
mss_ext = np.zeros((model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
Bcd = np.linalg.solve(Bc.T@Bc, Bc.T)
Bs_old = 0

Q = 1e0 * np.eye(mst.size)

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    Bs = model.builder._B_df_matrix_CF(r=RE+110e3)
    _, _, Bs = np.split(Bs, 3)
    if i == 0:
        Bs_old = Bs
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 1e-3 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    BsdBs = Bsd.dot(Bs_old)
    BsdBs = np.eye(BsdBs.shape[0])
    Bs_old = Bs
    
    # Scale Bc : mapping m_DF to dBr (dt*Br/dt)
    BsdBc = Bsd.dot(Bc) # Calculated the CF electric field needed to produce dt * (dBr/dt)
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    
    Minv = diffusion_matrix()
    
    C = Bcd@(np.eye(Minv.shape[0]) + Minv)@Bs_old
    
    ################### Predict ###################
        
    mst_diff = Bsd@Minv@Bs_old@mst
    residual = model.d - G_B_CF@mst_diff
    
    ################### Update ###################
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_CF = model.G_CF
    
    d = np.hstack((residual, model.d*60))
    H = np.vstack((G_B_CF@BsdBc, G_dB_CF@Bc))
    
    HTH = H.T@H
    LTL = BsdBc.T@BsdBc
    HTH += 1e1 * np.median(np.diag(HTH)) * LTL / np.median(np.diag(LTL))
    mctp_ext = scipy.linalg.solve(HTH, H.T@d)
    mstp_ext = BsdBc@mctp_ext
    
    ################### Extract ###################

    mstp = mst_diff + mstp_ext
    Brtp = Bs@mstp
    mctp = Bcd@(Brtp-Brt)

    ################### Save ###################
    mss[:, i] = mstp
    
    mcs[:, i] = mctp

    mst = copy.deepcopy(mstp)

    mss_diff[:, i] = mst_diff
    mss_ext[:, i] = mstp_ext

#%%%

i = 0
t = model.timesm[i]
tid = np.argmin(abs(np.array(model.timesc) - t))
model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)

mst = m_CF_SS[0]
GPhi = model.builder._Phi_matrix()
GBr = model.builder._B_df_matrix_CF(r=6371e3+110e3)[2*2209:]
Phi_0 = (GPhi@mst).reshape(model.gH.grid_J.shape)
Br_0 = (GBr@mst).reshape(model.gH.grid_E.shape)
vmax = np.max(abs(Br_0))
lvl_Br = np.linspace(-vmax, vmax, 40)


De, Dn = model.gH.De_E, model.gH.Dn_E
L = De.T@De + Dn.T@Dn
S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
mu0 = 1.256*10-6
nu = 1/(mu0*S)
dBrdt = nu*(L@Br_0.flatten())
dBr = dBrdt*60

Br_1 = Br_0 - dBr.reshape(model.gH.grid_E.shape)

GTG = GBr.T@GBr
mstp = np.linalg.solve(GTG, GBr.T@Br_1.flatten())
Phi_1 = (GPhi@mstp).reshape(model.gH.grid_J.shape)


#%%


    

#%%

Br_c = Br_0 + 0
for i in range(60*1000):
    dBrdt = nu*(L@Br_c.flatten())
    dBr = dBrdt*1*1e-3
    Br_c = Br_c - dBr.reshape(model.gH.grid_E.shape)

Br_1 = Br_c

GTG = GBr.T@GBr
reg = 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
mstp = np.linalg.solve(GTG + reg, GBr.T@Br_1.flatten())
Phi_1 = (GPhi@mstp).reshape(model.gH.grid_J.shape)

#%%

GTG = GBr.T@GBr
reg = 1e-1 * np.median(np.diag(GTG)) * np.eye(GTG.shape[0])
m_ = np.linalg.solve(GTG + reg, GBr.T@Br_0.flatten())
Phi_ = (GPhi@m_).reshape(model.gH.grid_J.shape)

fig, axs = plt.subplots(2, 1,figsize=(15,15))
axs[0].contour(model.gH.grid_J.xi, model.gH.grid_J.eta, Phi_0, colors='tab:blue', levels=20)
axs[1].contour(model.gH.grid_J.xi, model.gH.grid_J.eta, Phi_, colors='tab:blue', levels=20)

#%%

fig, axs = plt.subplots(3,2,figsize=(15,15))
axs[0,0].contour(model.gH.grid_J.xi, model.gH.grid_J.eta, Phi_0, colors='tab:blue', levels=20)
axs[0,1].contourf(model.gH.grid_E.xi, model.gH.grid_E.eta, Br_0, cmap='bwr', levels=lvl_Br)
axs[1,0].contourf(model.gH.grid_E.xi, model.gH.grid_E.eta, (nu*np.sum(L, axis=1)).reshape(model.gH.grid_E.shape))
axs[1,1].contourf(model.gH.grid_E.xi, model.gH.grid_E.eta, 1/S.reshape(model.gH.grid_E.shape), levels=40)
axs[2,0].contour(model.gH.grid_J.xi, model.gH.grid_J.eta, Phi_1, colors='tab:blue', levels=20)
axs[2,1].contourf(model.gH.grid_E.xi, model.gH.grid_E.eta, Br_1, cmap='bwr', levels=lvl_Br)


#%% Power comparison

plt.figure()
plt.semilogy(np.linalg.norm(mss, axis=0))
plt.semilogy([np.linalg.norm(x) for x in m_CF_SS])
plt.semilogy(np.linalg.norm(mss_diff, axis=0))
plt.semilogy(np.linalg.norm(mss_ext, axis=0))

plt.figure()
plt.semilogy(np.linalg.norm(mcs, axis=0))
plt.semilogy([np.linalg.norm(x) for x in m_DF_SS])

#%%

#np.save(pjoin(path_data_TD, 'mss.npy'), model.mss)
#np.save(pjoin(path_data_TD, 'mcs.npy'), model.mcs)
np.save(pjoin(path_data_TD, 'mss.npy'), mss)
np.save(pjoin(path_data_TD, 'mcs.npy'), mcs)
np.save(pjoin(path_data_TD, 'mss_diff.npy'), mss_diff)
np.save(pjoin(path_data_TD, 'mss_ext.npy'), mss_ext)

#%%

mss_ss = np.load(pjoin(path_data_SSC, 'mss.npy'))
mss_td = np.load(pjoin(path_data_TD, 'mss.npy'))
mcs_td = np.load(pjoin(path_data_TD, 'mcs.npy'))

model.reset_timeseries()
model.add_timeseries(sm_t)
        
d = []
pred_ss, pred_td = [], []
res_ss, res_td = [], []
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    
    d.append(model.d)
    pred_ss.append(model.G_CF@mss_ss[i])
    pred_td.append(model.G_CF@mss_td[:, i] + model.G_DF@mcs_td[:, i])
    res_ss.append(model.d - pred_ss[-1])
    res_td.append(model.d - pred_td[-1])

plt.figure()
plt.plot([np.linalg.norm(x) for x in res_ss])
plt.plot([np.linalg.norm(x) for x in res_td])

#%% PLot stuff

QUIVERSCALES_CF = {'ground_mag':       1000 * 1e-9 , # ground magnetic field scale [T]
                   'space_mag_fac':    1000 * 1e-9 , # FAC magnetic field scale [T]                
                   'convection':       2000       , # convection velocity scale [m/s]
                   'efield':           100  * 1e-3, # electric field scale [V/m]
                   'current': 2000 * 1e-3, # electric surface current density [A/m] Ohm's law 
                   'secs_current':     1000 * 1e-3, # electric surface current density [A/m] SECS 
                   'space_mag_full':   600 * 1e-9   # FAC magnetic field scale [T]                   
                   }

QUIVERSCALES_DF = {'ground_mag':       5 * 1e-9 , # ground magnetic field scale [T]
                   'space_mag_fac':    25 * 1e-9 , # FAC magnetic field scale [T]
                   'convection':       50       , # convection velocity scale [m/s]
                   'efield':           .5  * 1e-3, # electric field scale [V/m]
                   'current': 50 * 1e-3 # electric surface current density [A/m] Ohm's law
                   }

# Default color scales (SI units):
COLORSCALES_CF =  {'fac':        np.linspace(-1.95, 1.95, 40) * 1e-6 * 2,
                   'ground_mag': np.linspace(-600, 600, 50) * 1e-9, # upward component
                   'hall':       np.linspace(0, 40, 32), # mho
                   'pedersen':   np.linspace(0, 40, 32), # mho
                   'joule' :     np.linspace(0, 50, 40)*1e-3,
                   'dA' : 5
                   }

COLORSCALES_DF =  {'fac':        np.linspace(-.015, .015, 40) * 1e-6 * 2,
                   'ground_mag': np.linspace(-4, 4, 50) * 1e-9, # upward component
                   'joule':      np.linspace(0, 1, 40)*1e-3,
                   'dbrdt':      np.linspace(-5, 5, 40)*1e-9,
                   'dA' : .2
                   }

#%% Steady state cheat

mss = np.load(pjoin(path_data_SSC, 'mss.npy'))
mcs = np.load(pjoin(path_data_SSC, 'mcs.npy'))

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):
    
    #if (i < 25) or (i > 26):
    #if (i < 25):
    #    continue
    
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
    lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': filename, 'dpi' : 200}, induction=True,
                    quiverscales_CF=QUIVERSCALES_CF, colorscales_CF=COLORSCALES_CF, quiverscales_DF=QUIVERSCALES_DF, colorscales_DF=COLORSCALES_DF)
    plt.close('all')
plt.ion()

#%% Kalman filter

mss = np.load(pjoin(path_data_TD, 'mss.npy'))
#mss = np.load(pjoin(path_data_TD, 'mss_diff.npy'))
#mss = np.load(pjoin(path_data_TD, 'mss_ext.npy'))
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
    lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': filename, 'dpi' : 200}, induction=True,
                    quiverscales_CF=QUIVERSCALES_CF, colorscales_CF=COLORSCALES_CF, quiverscales_DF=QUIVERSCALES_DF, colorscales_DF=COLORSCALES_DF)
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
#axs[0].plot(mss_SS_p, alpha=1)
#axs[0].plot(mss_TD_p, alpha=1)
axs[0].semilogy(mss_SS_p, alpha=1)
axs[0].semilogy(mss_TD_p, alpha=1)

#axs[1].plot(mcs_SS_p, alpha=1)
#axs[1].plot(mcs_TD_p, alpha=1)
axs[1].semilogy(mcs_SS_p, alpha=1)
axs[1].semilogy(mcs_TD_p, alpha=1)
