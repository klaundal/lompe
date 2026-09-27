#%% Import

import os
from os.path import join as pjoin
import numpy as np
import pandas as pd
from datetime import timedelta
from lompe.utils.conductance import hardy_EUV
import apexpy
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy

#%% Define input and output paths

path_data = '/home/bing/Dropbox/work/code/repos/lompe/examples/sample_dataset/'

supermagfn = pjoin(path_data, '20120405_supermag.h5')
smsplinefn = pjoin(path_data, '20120405_supermag_spline.h5')
superdarnfn = pjoin(path_data, '20120405_superdarn_grdmap.h5')
iridiumfn = pjoin(path_data, '20120405_iridium.h5')

path_figures = '/home/bing/Dropbox/work/projects/iLompe/data_example_org/figures/'

path_SSC = pjoin(path_figures, 'steady_state_cheat')
path_TD = pjoin(path_figures, 'time_dependent')

for path in [path_figures, path_SSC, path_TD]:
    os.makedirs(path, exist_ok=True)

#%% Load data

# load ampere, supermag, and superdarn data from 2012-05-05
ampere    = pd.read_hdf(iridiumfn)
supermag  = pd.read_hdf(supermagfn)
smspline  = pd.read_hdf(smsplinefn)
superdarn = pd.read_hdf(superdarnfn)

event = '2012-04-05'
apex = apexpy.Apex(int(event[0:4]), refh = 110)

#%% Define grid

# set up grid
position = (-90, 65) # lon, lat
orientation = (-1, 2) # east, north
L, W, Lres, Wres = 4200e3, 7000e3, 100.e3, 100.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = 6481.2e3)

#%% Constant used for conductance model

Kp = 5 # for Hardy conductance model

#%% Function for generating Lompe data object

'''
# these files contain entire day. Function to select from a smaller time interval is needed:
def prepare_data_sm(t0, t1):
    """ get data from correct time period """
    # prepare supermag
    sm = supermag[t0:t1]
    B = np.vstack((sm.Be.values, sm.Bn.values, sm.Bu.values))
    coords = np.vstack((sm.lon.values, sm.lat.values))    
    return B*1e-9, coords

def prepare_data_ss(t0, t1):
    """ get data from correct time period """
    # prepare supermag
    sm = smspline[t0:t1]
    B = np.vstack((sm.Be.values, sm.Bn.values, sm.Bu.values))
    coords = np.vstack((sm.lon.values, sm.lat.values))    
    return B*1e-9, coords
    
def prepare_data_sd(t0, t1):
    """ get data from correct time period """
    # prepare superdarn
    sd = superdarn.loc[(superdarn.index >= t0) & (superdarn.index <= t1)]
    vlos = sd['vlos'].values
    coords = np.vstack((sd['glon'].values, sd['glat'].values))
    los  = np.vstack((sd['le'].values, sd['ln'].values))    
    return vlos, coords, los

def prepare_data_am(t0, t1):
    """ get data from correct time period """
    # prepare ampere
    amp = ampere[(ampere.time >= t0) & (ampere.time <= t1)]
    B = np.vstack((amp.B_e.values, amp.B_n.values, amp.B_r.values))
    coords = np.vstack((amp.lon.values, amp.lat.values, amp.r.values))
    return B*1e-9, coords
'''

# these files contain entire day. Function to select from a smaller time interval is needed:
def prepare_data_sm(t):
    """ get data from correct time period """
    # prepare supermag
    t_ = supermag.index[np.argmin(abs(supermag.index - t))]
    sm = supermag.loc[t_]
    B = np.vstack((sm.Be.values, sm.Bn.values, sm.Bu.values))
    coords = np.vstack((sm.lon.values, sm.lat.values))    
    return B*1e-9, coords

def prepare_data_ss(t):
    """ get data from correct time period """
    # prepare supermag
    t_ = smspline.index[np.argmin(abs(smspline.index - t))]
    sm = smspline.loc[t_]
    B = np.vstack((sm.Be.values, sm.Bn.values, sm.Bu.values))
    coords = np.vstack((sm.lon.values, sm.lat.values))    
    return B*1e-9, coords
    
def prepare_data_sd(t):
    """ get data from correct time period """
    # prepare superdarn
    t_ = superdarn.time[np.argmin(abs(superdarn.time - t))]
    sd = superdarn.loc[t_]
    vlos = sd['vlos'].values
    coords = np.vstack((sd['glon'].values, sd['glat'].values))
    los  = np.vstack((sd['le'].values, sd['ln'].values))    
    return vlos, coords, los

def prepare_data_am(t):
    """ get data from correct time period """
    # prepare ampere
    t_ = ampere.time[np.argmin(abs(ampere.time - t))]
    amp = ampere.loc[ampere.time == t_]
    B = np.vstack((amp.B_e.values, amp.B_n.values, amp.B_r.values))
    coords = np.vstack((amp.lon.values, amp.lat.values, amp.r.values))
    return B*1e-9, coords

#%% Defining time windows for the model.
  
# times during entire day
#times = pd.date_range(str(supermag.index[0]), str(supermag.index[-1]), freq = '3Min')
#DT = timedelta(seconds = 2 * 60) # will select data from +- DT

times = pd.date_range(str(supermag.index[0]), str(supermag.index[-1]), freq = '1Min')

times = times[:100]
ts = [(t-times[0]).seconds for t in times]

#%% Loop over all data and make steady-state model

sm_var, sm_coo            = [], []
ss_var, ss_coo            = [], []
am_var, am_coo            = [], []
sd_var, sd_coo, sd_los    = [], [], []

sm_t, sd_t, am_t, SHP_t = [], [], [], []
for t in tqdm(times, total=len(times)):
    
    # data
    #d= prepare_data_sm(t-DT, t+DT)
    d= prepare_data_sm(t)
    sm_var.append(d[0])
    sm_coo.append(d[1])
    
    #d= prepare_data_ss(t-DT, t+DT)
    d= prepare_data_ss(t)
    ss_var.append(d[0])
    ss_coo.append(d[1])
    
    #d = prepare_data_am(t-DT, t+DT)
    d = prepare_data_am(t)
    am_var.append(d[0])
    am_coo.append(d[1])
    
    #d = prepare_data_sd(t-DT, t+DT)
    d = prepare_data_sd(t)
    sd_var.append(d[0])
    sd_coo.append(d[1])
    sd_los.append(d[2])
    
    # conductance
    SHP_t.append((lambda lon = grid.lon, lat = grid.lat, _Kp=Kp, _t=t: hardy_EUV(lon, lat, _Kp, _t, 'hall'    ),
                  lambda lon = grid.lon, lat = grid.lat, _Kp=Kp, _t=t: hardy_EUV(lon, lat, _Kp, _t, 'pedersen')))

del d, t

sm_t = lompe.TimeSeries(values=sm_var, coordinates=sm_coo, 
                        times=ts, datatype='ground_mag', error=10e-9, iweight=0.4)

ss_t = lompe.TimeSeries(values=ss_var, coordinates=ss_coo,
                        times=ts, datatype='dB_ground_mag', error=10e-9, iweight=0.4)

am_t = lompe.TimeSeries(values=am_var, coordinates=am_coo, 
                        times=ts, datatype='space_mag_fac', error=30e-9, iweight=1.0)

sd_t = lompe.TimeSeries(values=sd_var, coordinates=sd_coo, LOS=sd_los,
                        times=ts, datatype='convection', error=50, iweight=1.0)

del sm_var, sm_coo, am_var, am_coo, sd_var, sd_coo, sd_los

#%% Init model
    
model = lompe.Emodel(grid, Hall_Pedersen_conductance_t = SHP_t, times = ts)

#%% Estimating Q and getting init

model.reset_timeseries()
model.add_timeseries(sm_t, sd_t, am_t)

# Create/add Lompe regularization object
model.add_regularization(lompe.Regularizer(model.gH, lreg=2e0))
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
Bc = Bc_ * 60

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

#%% Kalman filter

model.reset_timeseries()
model.add_timeseries(sm_t, ss_t, sd_t, am_t)

model.reset_regularization()
model.add_regularization(lompe.Regularizer(model.gH, lreg=5e-1))

model.solve_kalman(times=ts)

#%% Steady state cheat

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):

    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = m_CF_SS[i]
    model.m_DF = m_DF_SS[i]
    
    # Plot results and save it
    filename = pjoin(path_SSC, str(t).replace(' ','_').replace(':','') + '.png')
    lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': filename, 'dpi' : 200}, induction=True)
    plt.close('all')
plt.ion()

#%% Kalman filter

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):

    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = model.mss[:, i]
    model.m_DF = model.mcs[:, i]
    
    # Plot results and save it
    filename = pjoin(path_TD, str(t).replace(' ','_').replace(':','') + '.png')
    lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': filename, 'dpi' : 200}, induction=True)
    plt.close('all')
plt.ion()
