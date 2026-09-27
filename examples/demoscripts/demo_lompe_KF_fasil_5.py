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
import scipy.sparse as sp
import scipy.sparse.linalg
from secsy import get_SECS_B_G_matrices, get_SECS_J_G_matrices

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

#%%

glats, glons = sI.get_geo_grids()
glats, glons = np.stack(glats), np.stack(glons)

#%% Define grid

RE = 6371.2e3
hI = 110e3
RI = RE+hI

# set up grid
mpole = apexpy.Apex(times[0]).apex2geo(90, 0, 110)
#position = (0, 90) # lon, lat
position = (mpole[1], mpole[0]) # lon, lat
orientation = 0
#L, W, Lres, Wres = 5e7, 5e7, 200.e3, 200.e3 # dimensions and resolution of grid
L, W, Lres, Wres = 8e6, 8e6, 200.e3, 200.e3 # dimensions and resolution of grid
grid = lompe.cs.CSgrid(lompe.cs.CSprojection(position, orientation), L, W, Lres, Wres, R = RI)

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

s_limit = np.min([grid.Wres, grid.Lres])/2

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

glabs = np.vstack((glats[:, :, 0], glats[:, :, -1], glats[:, 0, :], glats[:, -1, :])).flatten()
globs = np.vstack((glons[:, :, 0], glons[:, :, -1], glons[:, 0, :], glons[:, -1, :])).flatten()
glob = np.arange(-180, 180, .5)
glab = []
for glob_ in glob:
    glab.append(np.max(glabs[abs(globs - glob_) < .25]))
glab = np.array(glab)
#pax.scatter(glabs, globs/15%24, s=6, marker='.', color='k')
pax.plot(glab, glob/15%24, color='k', linewidth=3)
pax.plot(glab, glob/15%24, color='tab:red', linewidth=2, label='Conductance border')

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

model_big = lompe.Emodel(grid_big, Hall_Pedersen_conductance_t = SHP_t, times = list(ts))

#%% Define constants for faster matrix generation - Shift to s2b

QiA = model_big.builder.QiA

# DF SECS design matrix for Br at ionosphere
_, _, Hu = get_SECS_B_G_matrices(grid_E.lat.flatten(), grid_E.lon.flatten(), model.gH.R, 
                                 grid_big.lat.flatten(), grid_big.lon.flatten(),
                                 current_type = 'divergence_free',
                                 RI = model.gH.R,
                                 singularity_limit = s_limit)

Ee, En = get_SECS_J_G_matrices(grid_big.lat.flatten(), grid_big.lon.flatten(), 
                               grid_E.lat.flatten(), grid_E.lon.flatten(),
                               current_type = 'curl_free',
                               RI = model.gH.R, singularity_limit = s_limit)
E = np.vstack((Ee, En))

# HQiA
HQiA_u   = Hu @ QiA

# Calc Br from m_CF
hemisphere = 1.0
Dn_ = model_big.gH.Dn_J
De_ = model_big.gH.De_J
Ddiv = model_big.gH.Ddiv_J
DdivdotE = Ddiv.dot(E)

def calc_G_r_CF_s2b(SH_s2b, SP_s2b):
    
    c_J_CF = - Dn_.dot(SP_s2b) * Ee + De_.dot(SP_s2b) * En \
             - Dn_.dot(SH_s2b) * En * hemisphere - De_.dot(SH_s2b) * Ee * hemisphere \
             - SH_s2b * DdivdotE * hemisphere

    G_r_CF = HQiA_u.dot(c_J_CF)
    return G_r_CF

del E, Ddiv, Hu, model_big, QiA

#%% Estimating Q and getting init

model.reset_timeseries()
model.add_timeseries(sm_t)

# Create/add Lompe regularization object
model.add_regularization(lompe.Regularizer(model.gH, lreg=3e0))
r_ = model.get_SS(times=ts)
model.estimate_Q(cond=1000)

import copy
m_CF_SS = copy.deepcopy(model.m_CF_SS)
P_CF_SS = copy.deepcopy(model.P_CF_SS)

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

#c_factor = scipy.linalg.cho_factor(Bc.T.dot(Bc), overwrite_a=False, check_finite=False)
#Bcd = scipy.linalg.cho_solve(c_factor, Bc.T, check_finite=False)
x = Bc.T@Bc
Bcd=np.linalg.solve(x+1e-8*np.median(np.diag(x))*np.eye(x.shape[0]), Bc.T)

m_DF_SS = []
P_DF_SS = []
Bs_old = 0
for i, t in tqdm(enumerate(times), total=len(times)):
    
    model.clear_model(Hall_Pedersen_conductance = SHP_t[i])
    Bs = model.builder._B_df_matrix_CF(r=RI+110e3)
    _, _, Bs = np.split(Bs, 3)
    
    if i == 0:
        m_DF_SS.append(np.zeros(model.m_CF_SS[0].shape))
        P_DF_SS.append(2*Bcd@Bs@P_CF_SS[i]@Bs.T@Bcd.T)
    else:
        dBr = (Bs.dot(model.m_CF_SS[i]) - Bs_old.dot(model.m_CF_SS[i-1])) / 60
        m_DF_SS.append(Bcd.dot(dBr))
        P_DF_SS.append(Bcd@Bs@(P_CF_SS[i] + P_CF_SS[i-1])@Bs.T@Bcd.T / 60**2)
    
    Bs_old = Bs
        
#%% Save steady state solutions and cheat

np.save(pjoin(path_data_SSC, 'mss.npy'), m_CF_SS)
np.save(pjoin(path_data_SSC, 'mcs.npy'), m_DF_SS)

#%% Define decay matrix

def lcond(x):
    print(np.log10(np.linalg.cond(x)))

def diffusion_matrix(dt=60.0):
    # 1. Physics & Units (CRITICAL: Keep your h_eff fix!)
    #h_eff = 20000.0 
    h_eff = 1000.0 
    mu0 = 1.256e-6
    S = model.pedersen_conductance(model.gH.grid_E.lon, model.gH.grid_E.lat).flatten()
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

#%% s2b

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]
Pst = P_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))
Brs = np.zeros((model.n_CF, model.ntm))
PBrs = np.zeros((model.n_CF, model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
x = Bc.T@Bc
Bcd = np.linalg.solve(x+1e-8*np.median(np.diag(x))*np.eye(x.shape[0]), Bc.T)
Bs_old = 0

lreg = 1e2

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    # Fetch time and update model
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    
    SH = model.hall_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SP = model.pedersen_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    Bs = calc_G_r_CF_s2b(SH, SP)
    if i == 0:
        Brt = Bs@mst
        PBrt = Bs@Pst@Bs.T
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 10**-4.8 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    
    De, Dn = model.gH.De_E, model.gH.Dn_E
    LTL = (De.T @ De + Dn.T @ Dn)
    ltl_mag = np.median(np.diag(LTL))
    
    # Diffusion prior
    D = diffusion_matrix().todense()
    D = np.asarray(D)
    D = D - np.eye(D.shape[0])
    
    F = Bcd@D
    bmctp = F@Brt    
    bCctp = F@PBrt@F.T
    bCctp_inv = np.linalg.solve(bCctp + 1e-1 * np.median(np.diag(bCctp)) * np.eye(bCctp.shape[0]), np.eye(bCctp.shape[0]))
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    B = model.d
    B_u = 1/model.Cdinv
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_DF = model.G_CF@Bc
    G_dB_CF = np.zeros(G_dB_DF.shape)
    dB = model.d*60
    dB_u = 1/((np.sqrt(model.Cdinv)*2)**2)
    
    # Design matrices
    Hs = np.vstack((G_B_CF, G_dB_CF))
    Hc = np.vstack((G_B_DF, G_dB_DF))
    
    # Data and data covariance
    d = np.hstack((B, dB))
    Cd = np.diag(np.hstack((B_u, dB_u)))
    
    As = Hs@Bsd
    Ac = As@Bc + Hc
    
    # Creating residual terms
    r = d - As@Brt
    S = Cd + As@PBrt@As.T
    Sinv = np.linalg.solve(S, np.eye(S.shape[0]))
    
    # The inverse problem
    GTG = Ac.T@Sinv@Ac
    gtgmag = np.median(np.diag(GTG))
    
    LTL = bCctp_inv    
    ltlmag = np.median(np.diag(LTL))
    
    l_ = lreg * gtgmag / ltlmag
    GTG_reg = GTG + l_ * LTL
    
    GTd = Ac.T@Sinv@r + l_*LTL@bmctp
    
    Pctp = np.linalg.solve(GTG_reg, np.eye(GTG.shape[0]))
    mctp = Pctp@GTd
    
    # Extraction
    Brtp = Brt + Bc@mctp
    #PBrtp = PBrt + Bc.T@Pctp@Bc
    PBrtp = Bc.T@Pctp@Bc
    
    mss[:, i] = Bsd@Brtp
    mcs[:, i] = mctp
    Brs[:, i] = Brtp
    PBrs[:, :, i] = PBrtp
    
    Brt = Brtp
    PBrt = PBrtp

#%% ehh

plt.figure()
plt.plot([np.linalg.norm(np.sqrt(np.diag(PBrs[:, :, ii]))*1e9) for ii in range(PBrs.shape[2])])

plt.figure()
plt.plot([np.linalg.norm(np.diag(Brs[:, ii])) for ii in range(PBrs.shape[2])])

plt.figure()
plt.plot([np.linalg.norm(np.diag(mss[:, ii])) for ii in range(PBrs.shape[2])])


#%% ehhhh

i = 6
plt.figure()
plt.imshow(Brs[:, i].reshape(model.gH.grid_E.shape)*1e9, cmap='bwr')
plt.colorbar()

#%% Kalman

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
# Initial guess
mst = m_CF_SS[0]
Pst = P_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))
Pcs = np.zeros((model.n_CF, model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
x = Bc.T@Bc
Bcd = np.linalg.solve(x+1e-8*np.median(np.diag(x))*np.eye(x.shape[0]), Bc.T)
Bs_old = 0

Q_base = Bc.T@np.diag(np.ones(Bc.shape[0])/((10e-9)**2))@Bc
inflation = 1
inflations = []
# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    # Fetch time and update model
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    
    SH = model.hall_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SP = model.pedersen_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    Bs = calc_G_r_CF_s2b(SH, SP)
    if i == 0:
        Bs_old = Bs
        Brt = Bs@mst
        PBrt = Bs@Pst@Bs.T
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 10**-4.8 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    
    # Diffusion prior
    D = diffusion_matrix().todense()
    D = np.asarray(D)
    D = D - np.eye(D.shape[0])
    
    F = Bcd@D
    #bmctp = F@Brt
    bmctp = F@Bs@m_CF_SS[i]
    #bCctp = F@PBrt@F.T * 1.4
    #bCctp = F@PBrt@F.T
    #bCctp = bCctp + np.diag(bCctp)*0.2
    
    #bCctp = F@PBrt@F.T + Bc.T@np.diag(np.ones(Bc.shape[0])/((10e-9)**2))@Bc
    
    #bCctp = F@PBrt@F.T + Q_base * inflation
    #bCctp = F@Bs@P_CF_SS[i]@Bs.T@F.T + Q_base * inflation
    bCctp = F@Bs@P_CF_SS[i]@Bs.T@F.T
    inflations.append(inflation)
    
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    B = model.d
    B_u = 1/model.Cdinv
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_DF = model.G_CF@Bc
    G_dB_CF = np.zeros(G_dB_DF.shape)
    dB = model.d*60
    dB_u = 1/((np.sqrt(model.Cdinv)*2)**2)
    
    # Design matrices
    Hs = np.vstack((G_B_CF, G_dB_CF))
    Hc = np.vstack((G_B_DF, G_dB_DF))
    
    # Data and data covariance
    d = np.hstack((B, dB))
    Cd = np.diag(np.hstack((B_u, dB_u)))
    
    As = Hs@Bsd
    Ac = As@Bc + Hc
    
    # Creating residual terms
    r = d - As@Brt - Ac@bmctp
    S = Cd + As@PBrt@As.T + Ac@bCctp@Ac.T
    Sinv = np.linalg.solve(S, np.eye(S.shape[0]))
    
    K = bCctp@Ac.T@Sinv
    
    mctp = bmctp + K@r
    Cctp = (np.eye(K.shape[0]) - K@Ac)@bCctp
    
    # Extraction
    Brtp = Brt + Bc@mctp
    PBrtp = Bc.T@Cctp@Bc
    
    mss[:, i] = Bsd@Brtp
    mcs[:, i] = mctp
    Pcs[:, :, i] = Cctp
    
    Brt = Brtp
    PBrt = PBrtp
    
    chisq = r.T@Sinv@r
    inflation = chisq / len(d)


#%% Kalman - cheat

model.reset_timeseries()
model.add_timeseries(sm_t, dsm_t)
        
mst = m_CF_SS[0]
Pst = P_CF_SS[0]

# Allocate space        
mss = np.zeros((model.n_CF, model.ntm))
mcs = np.zeros((model.n_CF, model.ntm))
Pcs = np.zeros((model.n_CF, model.n_CF, model.ntm))

# Matrix mapping m_DF to dBr/dt
Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.
x = Bc.T@Bc
Bcd = np.linalg.solve(x+1e-8*np.median(np.diag(x))*np.eye(x.shape[0]), Bc.T)

ratio = []

# Start filter
for i, t in tqdm(enumerate(model.timesm), total=model.ntm):
    
    ################### Prepare iteration ###################
    # Fetch time and update model
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    
    
    SH = model.hall_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SP = model.pedersen_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    Bs = calc_G_r_CF_s2b(SH, SP)    
    BsTBs = Bs.T.dot(Bs)
    I = np.eye(BsTBs.shape[0])
    Bsd = scipy.linalg.solve(BsTBs + 10**-4.8 * np.median(np.diag(BsTBs)) * I, Bs.T)
    
    ### Set previous state
    if i == 0:
        Brt = Bs@m_CF_SS[i]
        PBrt = Bs@P_CF_SS[i]@Bs.T
    
    PBrt_ = Bs@P_CF_SS[i]@Bs.T

    D = diffusion_matrix().todense()
    D = np.asarray(D)
    Dp = D - I
    
    F = Bcd@Dp
    bmctp = F@Brt
    bCctp = F@PBrt@F.T
    
    ### Get data
    #  B
    timeseries = model.timeseries['ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_B_CF = model.G_CF
    G_B_DF = model.G_DF
    B = model.d
    B_u = 1/model.Cdinv
    
    # dB
    timeseries = model.timeseries['db_ground_mag'][0]
    model.reset_data()
    model.reset_processed_data()                    
    model.add_data(timeseries.get_t_subset(t))
    model.reset_G()
    G_dB_DF = model.G_CF@Bc
    G_dB_CF = np.zeros(G_dB_DF.shape)
    dB = model.d*60
    dB_u = 1/((np.sqrt(model.Cdinv)*2)**2)
    
    # Design matrices
    Hs = np.vstack((G_B_CF, G_dB_CF))
    Hc = np.vstack((G_B_DF, G_dB_DF))
    
    # Data and data covariance
    d = np.hstack((B, dB))
    Cd = np.diag(np.hstack((B_u, dB_u)))
    
    As = Hs@Bsd
    Ac = As@Bc + Hc
    
    # Creating residual terms
    r = d - As@Brt
    Cr = Cd + As@PBrt@As.T
    
    y = r - Ac@bmctp
    S = Cr + Ac@bCctp@Ac.T
    Sinv = np.linalg.solve(S, np.eye(S.shape[0]))
    
    K = bCctp@Ac.T@Sinv
    
    mctp = bmctp + K@y
    #Cctp = (I - K@Ac)@bCctp
    Cctp = (I - K@Ac)@bCctp@(I - K@Ac).T + K@Cr@K.T # Joseph form
    
    # Extraction
    Brtp = Brt + Bc@mctp
    #PBrtp = PBrt + Bc@Cctp@Bc.T
    
    M = I + Dp - Bc@K@(As + Ac@F)
    N = Bc@K
    #Brtp = M@Brt + N@d
    PBrtp = M@PBrt@M.T + N@Cd@N.T
    
    mss[:, i] = Bsd@Brtp
    mcs[:, i] = mctp
    
    ratio.append(np.median(np.diag(PBrtp)) / np.median(np.diag(PBrt_)))
    
    #PBrtp = PBrt + Bc@Cctp@Bc.T
    
    Brt = Brtp
    PBrt = PBrtp# / ratio[-1]

#%%

Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.

Br, dBr, BrdBr = [], [], []
dBr_ = []
mst = []
for i, mct in tqdm(enumerate(mcs.T), total=mcs.shape[1]):
    t = model.timesm[i]
    tid = np.argmin(abs(np.array(model.timesc) - t))
    
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    SH = model.hall_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SP = model.pedersen_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    Bs = calc_G_r_CF_s2b(SH, SP)
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 10**-4.8 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    
    Br.append(Bs@mss[:, i])
    
    if i == 0:
        #dBr.append(Br[0] + Bc@mct)
        dBr.append(Br[0])
    else:
        #dBr.append(dBr[-1] + Bc@mct)
        dBr.append(dBr[-1] + Bc@mct)
    
    dBr_.append(Bc@mct)
    
    BrdBr.append(Bs@Bsd@dBr[-1])
        
plt.figure()
plt.plot([np.linalg.norm(x) for x in Br])
plt.plot([np.linalg.norm(x) for x in dBr])
plt.plot([np.linalg.norm(x) for x in BrdBr])
plt.plot([np.linalg.norm(x) for x in dBr_])

#%%

Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.

Br, dBr = [], []
# Corrected Loop
for i, mct in tqdm(enumerate(mcs.T), total=mcs.shape[1]):
    t = model.timesm[i]
    tid = np.argmin(abs(np.array(model.timesc) - t))
    
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    SH = model.hall_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SP = model.pedersen_conductance(grid_big.lon, grid_big.lat).reshape(-1, 1)
    Bs = calc_G_r_CF_s2b(SH, SP)
    BsTBs = Bs.T.dot(Bs)
    Bsd = scipy.linalg.solve(BsTBs + 10**-4.8 * np.median(np.diag(BsTBs)) * np.eye(BsTBs.shape[0]), Bs.T)
    
    # 1. Snapshot (Truth)
    Br_current = Bs @ mss[:, i]
    
    Br.append(Br_current)
    
    # 2. Integration (Check)
    if i == 0:
        dBr.append(Br_current)
    else:
        # Calculate the Ghost Term: How did the OLD state change due to NEW physics?
        # Note: You need the PREVIOUS Bs matrix (Bs_old)
        ghost_term = (Bs - Bs_old) @ mss[:, i-1]
        
        # Calculate the Induction Term: The new field added by the update
        induction_term = Bc @ mct
        
        # Update: Old Total + Ghost Shift + New Induction
        dBr_new = dBr[-1] + ghost_term + induction_term
        dBr.append(dBr_new)
        
    Bs_old = Bs # Cache for next step

plt.figure()
plt.plot([np.linalg.norm(x) for x in Br])
plt.plot([np.linalg.norm(x) for x in dBr])

#%%
vmax = np.max(np.abs(Br))*1e-1
for i in range(1, 50):
    vmax = np.max(np.abs(Br[i]))
    fig, axs = plt.subplots(2, 2, figsize=(20,20))
    axs[0,0].imshow(Br[i].reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
    axs[0,1].imshow(dBr[i].reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
    #axs[1,0].imshow(BrdBr[i].reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
    vmax = np.max(np.abs(Br))*1e-1
    axs[1,0].imshow((Br[i]-Br[i-1]).reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
    #axs[1,1].imshow(dBr_[i].reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
    plt.suptitle(i)

#%%

x=Bc.T@Bc
x=np.linalg.solve(x+1e-8*np.median(np.diag(x))*np.eye(x.shape[0]), Bc.T)
plt.imshow((Bc@x@np.ones(Bcd.shape[1])).reshape(model.gH.grid_E.shape), vmin=.99, vmax=1.01)
plt.colorbar()
                                                                        
#%%

Bc_ = model.builder.dBrdt_matrix(dt=1) # dt set to 1 s, should be scaled in loop
Bc = Bc_ * 60 # Calculates the radial magnetic field on the ionosphere as a result of 60 s induction.

Br, dBr = [], []
mst = []
for i, mct in tqdm(enumerate(m_DF_SS), total=len(m_DF_SS)):
    t = model.timesm[i]
    tid = np.argmin(abs(np.array(model.timesc) - t))
    model.clear_model(Hall_Pedersen_conductance = (model.hall_conductance_t[tid], model.pedersen_conductance_t[tid]), reset_reg = False)
    Bs = model.builder._B_df_matrix_CF(r=RE+110e3)
    _, _, Bs = np.split(Bs, 3)
    
    Br.append(Bs@m_CF_SS[i])
    
    if i == 0:        
        dBr.append(Br[0] + Bc@mct)
    else:
        dBr.append(dBr[-1] + Bc@mct)
    
plt.figure()
plt.plot([np.linalg.norm(x) for x in Br])
plt.plot([np.linalg.norm(x) for x in dBr])

#%%
i = 130
vmax = np.max(np.abs(Br))
fig, axs = plt.subplots(1, 2, figsize=(20,10))
axs[0].imshow(Br[i].reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')
axs[1].imshow(dBr[i].reshape(model.gH.grid_E.shape), vmin=-vmax, vmax=vmax, cmap='bwr')




#%% Power comparison

plt.figure()
plt.semilogy(np.linalg.norm(mss, axis=0))
plt.semilogy([np.linalg.norm(x) for x in m_CF_SS])
#ax = plt.gca().twinx()
#ax.plot(np.sum(mss, axis=0), '--')
#ax.plot([np.sum(x) for x in m_CF_SS], '--')

#plt.ylim(1e3, 1e5)

plt.figure()
plt.semilogy(np.linalg.norm(mcs, axis=0))
plt.semilogy([np.linalg.norm(x) for x in m_DF_SS])
#ax = plt.gca().twinx()
#ax.plot(np.sum(mcs, axis=0), '--')
#ax.plot([np.sum(x) for x in m_DF_SS], '--')

#plt.ylim([1e1, 1e3])

#%%

#np.save(pjoin(path_data_TD, 'mss.npy'), model.mss)
#np.save(pjoin(path_data_TD, 'mcs.npy'), model.mcs)
np.save(pjoin(path_data_TD, 'mss.npy'), mss)
np.save(pjoin(path_data_TD, 'mcs.npy'), mcs)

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
    #if i < 22:
    #    continue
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
