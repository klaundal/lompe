#%% Import

import os
from os.path import join as pjoin
import numpy as np
import apexpy
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.interpolate import griddata
import scipy

#%%

#RE = 6381e3
#RI = 6.5e6
RE = 6371e3
RI = RE + 110e3

#%% Define input and output paths

apex = apexpy.Apex(2011, refh = (RI-RE)*1e-3)

base = '/home/bing/Dropbox/work/projects/iLompe/validation/'
resolution = 10
res_folder = f'resolution_{resolution}s'

path_data    = pjoin(base, 'data', res_folder)
path_figures = pjoin(base, 'figures', res_folder)

path_in   = pjoin(path_data, 'synthetic_data')

path_SS = pjoin(path_data, 'steady_state_solve')
path_TD = pjoin(path_data, 'time_dependent_solve')

path_fig_SS = pjoin(path_figures, 'steady_state_solve')
path_fig_TD = pjoin(path_figures, 'time_dependent_solve')
path_fig_SSC = pjoin(path_figures, 'steady_state_cheat_solve')

for path in [path_data, path_figures, 
             path_in, path_SS, path_TD, 
             path_fig_SS, path_fig_TD, path_fig_SSC]:
    os.makedirs(path, exist_ok=True)

#%% Load data

Phi_ = np.load(pjoin(path_in, 'Phi.npy'))
W_ = np.load(pjoin(path_in, 'W.npy'))

Be_ = np.load(pjoin(path_in, 'Be_g.npy'))
Bn_ = np.load(pjoin(path_in, 'Bn_g.npy'))
Bu_ = np.load(pjoin(path_in, 'Bu_g.npy'))

dBe_ = np.load(pjoin(path_in, 'dBe_g.npy'))
dBn_ = np.load(pjoin(path_in, 'dBn_g.npy'))
dBu_ = np.load(pjoin(path_in, 'dBu_g.npy'))

SH_ = np.load(pjoin(path_in, 'SH.npy'))
SP_ = np.load(pjoin(path_in, 'SP.npy'))
lat_ = np.load(pjoin(path_in, 'clat.npy'))
lon_ = np.load(pjoin(path_in, 'clon.npy'))

times = np.load(pjoin(path_in, 'times.npy'))
ts = list((times - times[0]))

'''
id0, id1 = 0, 5

Phi_ = Phi_[id0:id1]
W_ = W_[id0:id1]

Be_ = Be_[id0:id1]
Bn_ = Bn_[id0:id1]
Bu_ = Bu_[id0:id1]

dBe_ = dBe_[id0:id1]
dBn_ = dBn_[id0:id1]
dBu_ = dBu_[id0:id1]

SH_ = SH_[id0:id1]
SP_ = SP_[id0:id1]

times = times[id0:id1]
ts = ts[id0:id1]
'''
#%% Define grid

# set up grid
position = (0, 90) # lon, lat
orientation = 0
#L, W, Lres, Wres = 5e7, 5e7, 200.e3, 200.e3 # dimensions and resolution of grid
L, W, Lres, Wres = 5e7, 5e7, 150.e3, 150.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = RI)

# set up grid
position = (0, 90) # lon, lat
orientation = 0
#L, W, Lres, Wres = 5e7, 5e7, 200.e3, 200.e3 # dimensions and resolution of grid
L, W, Lres, Wres = 5e7, 5e7, 300.e3, 300.e3 # dimensions and resolution of grid
gridm = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = RI)

#%% Conductance function

xi_, eta_ = grid.projection.geo2cube(lon_, lat_)
points_ = np.column_stack((xi_.ravel(), eta_.ravel()))

class C_fun:
    def __init__(self, C_i, points_i, grid_i):
        self.C = C_i
        self.points = points_i
        self.grid = grid_i
    
    def __call__(self, lon, lat):
        xi, eta = self.grid.projection.geo2cube(lon, lat)
        points = np.column_stack((xi.ravel(), eta.ravel()))
        C = griddata(self.points, self.C.ravel(), points, method='linear')
        return C.reshape(lon.shape)

#%% Function for generating Lompe data object

def prepare_B(i):
    B = np.vstack((Be_[i].flatten(), Bn_[i].flatten(), Bu_[i].flatten()))
    coords = np.vstack((grid.lon_mesh.flatten(), grid.lat_mesh.flatten()))
    return B, coords

def prepare_dB(i):
    dB = np.vstack((dBe_[i].flatten(), dBn_[i].flatten(), dBu_[i].flatten()))
    coords = np.vstack((grid.lon_mesh.flatten(), grid.lat_mesh.flatten()))
    return dB, coords

def prepare_E_padding():
    coords = np.vstack((np.hstack((grid.lon[0, :], grid.lon[-1, :], grid.lon[:, 0], grid.lon[:, -1])),
                        np.hstack((grid.lat[0, :], grid.lat[-1, :], grid.lat[:, 0], grid.lat[:, -1]))))
    E = np.zeros(coords.shape)
    return E, coords

#%% Loop over all data and make steady-state model

b_var,  b_coo  = [], []
db_var, db_coo = [], []
e_var, e_coo = [], []
SHP = []

for i, t in tqdm(enumerate(times), total=times.size):
    
    b_i, coo_i = prepare_B(i)
    b_var.append(b_i)
    b_coo.append(coo_i)
    
    db_i, _ = prepare_dB(i)
    db_var.append(db_i)
    db_coo.append(coo_i)
    
    e_i, coo_i = prepare_E_padding()
    e_var.append(e_i)
    e_coo.append(coo_i)
    
    # conductance
    SHP.append((C_fun(SH_[i], points_, grid), C_fun(SP_[i], points_, grid)))

del b_i, coo_i, db_i

b_t = lompe.TimeSeries(values=b_var, coordinates=b_coo, times=ts, 
                       datatype='ground_mag', error=10e-9, iweight=0.4)

db_t = lompe.TimeSeries(values=db_var, coordinates=db_coo, times=ts, 
                        datatype='dB_ground_mag', error=10e-9, iweight=0.4)

e_t = lompe.TimeSeries(values=e_var, coordinates=e_coo, times=ts, 
                       datatype='efield', iweight=1)

del b_var, b_coo, db_var, db_coo, e_var, e_coo

#%% Init model
    
model = lompe.Emodel(gridm, Hall_Pedersen_conductance_t = SHP, times = ts)

#%% Steady-state solver : Estimating Q and getting init

model.reset_timeseries()
model.add_timeseries(b_t)

# Create/add Lompe regularization object
model.add_regularization(lompe.Regularizer(model.gH, lreg=1e-4))
model.get_SS(times=ts, lapack_driver='gelsy')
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
Bc = Bc_ * 1

c_factor = scipy.linalg.cho_factor(Bc.T.dot(Bc), overwrite_a=False, check_finite=False)

m_DF_SS = []
for i, t in tqdm(enumerate(times), total=len(times)):
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP[i]) # reset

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

#%% Extracting electric potential and stream function

Phi = np.zeros((times.size, gridm.shape[0], gridm.shape[1]))
W = np.zeros((times.size, gridm.shape[0], gridm.shape[1]))

for i, t in tqdm(enumerate(times), total=len(times)):
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP[i]) # reset
    
    # Run Lompe steady state solver
    model.m_CF = model.m_CF_SS[i]
    model.m_DF = m_DF_SS[i]

    Phi[i] = model.ev.Phi()
    W[i] = model.ev.W()

np.save(pjoin(path_SS, 'Phi.npy'), Phi)
np.save(pjoin(path_SS, 'W.npy'), W)
np.save(pjoin(path_SS, 'mss.npy'), model.m_CF_SS)
np.save(pjoin(path_SS, 'mcs.npy'), m_DF_SS)

#%% Plotting solution
'''
# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):

    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = model.m_CF_SS[i]
    
    # Plot results and save it
    savefile = pjoin(path_out, f'{t}.png')
    #lompe.lompeplot(model, include_data = True, time = t, apex = apex, savekw = {'fname': savefile, 'dpi' : 200})
    lompe.lompeplot(model, include_data = True, apex = apex, savekw = {'fname': savefile, 'dpi' : 200})
    plt.close('all')
plt.ion()
'''

#%% Time-dependent solver - Kalman filter

model.reset_timeseries()
model.add_timeseries(b_t, db_t)

model.reset_regularization()
#model.add_regularization(lompe.Regularizer(model.gH, lreg=5e-1))
#model.add_regularization(lompe.Regularizer(model.gH, lreg=1e-2))
#model.add_regularization(lompe.Regularizer(model.gH, lreg=1e-4))
model.add_regularization(lompe.Regularizer(model.gH, lreg=1e-3)) # Introducing gridm at 100 km

model.solve_kalman(times=ts)

#%% Extracting electric potential and stream function

Phi = np.zeros((times.size, gridm.shape[0], gridm.shape[1]))
W = np.zeros((times.size, gridm.shape[0], gridm.shape[1]))

for i, t in tqdm(enumerate(times), total=len(times)):
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP[i]) # reset
    
    # Run Lompe steady state solver
    model.m_CF = model.mss[:, i]
    model.m_DF = model.mcs[:, i]

    Phi[i] = model.ev.Phi()
    W[i] = model.ev.W()

np.save(pjoin(path_TD, 'Phi.npy'), Phi)
np.save(pjoin(path_TD, 'W.npy'), W)
np.save(pjoin(path_TD, 'mss.npy'), model.mss)
np.save(pjoin(path_TD, 'mcs.npy'), model.mcs)

#%% Plotting solution

# Default arrow scales (all SI units):
QUIVERSCALES_CF = {'ground_mag':       600 * 1e-9 , # ground magnetic field scale [T]
                   'space_mag_fac':    600 * 1e-9 , # FAC magnetic field scale [T]                
                   'convection':       2000       , # convection velocity scale [m/s]
                   'efield':           100  * 1e-3, # electric field scale [V/m]
                   'current': 1000 * 1e-3, # electric surface current density [A/m] Ohm's law 
                   'secs_current':     1000 * 1e-3, # electric surface current density [A/m] SECS 
                   'space_mag_full':   600 * 1e-9   # FAC magnetic field scale [T]                   
                   }

# Default color scales (SI units):
COLORSCALES_CF =  {'fac':        np.linspace(-1, 1, 40) * 1e-6 * 2,
                   'ground_mag': np.linspace(-980, 980, 50) * 1e-9 / 3, # upward component
                   'hall':       np.linspace(0, 20, 32), # mho
                   'pedersen':   np.linspace(0, 20, 32), # mho
                   'joule' :     np.linspace(0, 20, 40)*1e-3
                   }

QUIVERSCALES_DF = {'ground_mag':       5 * 1e-9 , # ground magnetic field scale [T]
                   'space_mag_fac':    20 * 1e-9 , # FAC magnetic field scale [T]
                   'convection':       100       , # convection velocity scale [m/s]
                   'efield':           .5  * 1e-3, # electric field scale [V/m]
                   'current': 30 * 1e-3 # electric surface current density [A/m] Ohm's law
                   }

COLORSCALES_DF =  {'fac':        np.linspace(-.1, .1, 40) * 1e-6 * 2,
                   'ground_mag': np.linspace(-5, 5, 50) * 1e-9 / 3, # upward component
                   'joule':      np.linspace(0, 1, 40)*1e-3,
                   'dbrdt':      np.linspace(-10, 10, 40)*1e-9
                   }

#%% Time dependent

mss = np.load(pjoin(path_TD, 'mss.npy'))
mcs = np.load(pjoin(path_TD, 'mcs.npy'))

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = mss[:, i]
    model.m_DF = mcs[:, i]
    
    # Plot results and save it
    savefile = pjoin(path_fig_TD, f'{t}.png')
    lompe.lompeplot(model, include_data = True, apex = apex, savekw = {'fname': savefile, 'dpi' : 200}, induction=True, 
                    quiverscales_CF = QUIVERSCALES_CF, colorscales_CF = COLORSCALES_CF, quiverscales_DF = QUIVERSCALES_DF, colorscales_DF = COLORSCALES_DF)
    plt.close('all')
plt.ion()


#%% Steady state

mss = np.load(pjoin(path_SS, 'mss.npy'))
mcs = np.load(pjoin(path_SS, 'mcs.npy'))

# loop through times and save
plt.ioff()
for i, t in tqdm(enumerate(times), total=len(times)):
    # Initiate or clear Lompe model object
    model.clear_model(Hall_Pedersen_conductance = SHP[i]) # reset
    
    model.add_timeseries_subset(ts[i])
    
    # Run Lompe steady state solver
    model.m_CF = mss[i]
    model.m_DF = mcs[i]
    
    # Plot results and save it
    savefile = pjoin(path_fig_SSC, f'{t}.png')
    lompe.lompeplot(model, include_data = True, apex = apex, savekw = {'fname': savefile, 'dpi' : 200}, induction=True, 
                    quiverscales_CF = QUIVERSCALES_CF, colorscales_CF = COLORSCALES_CF, quiverscales_DF = QUIVERSCALES_DF, colorscales_DF = COLORSCALES_DF)
    plt.close('all')
plt.ion()