#%% Import

import os
from os.path import join as pjoin
import numpy as np
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.interpolate import griddata, UnivariateSpline, PchipInterpolator
from secsy import get_SECS_B_G_matrices, get_SECS_J_G_matrices
import scipy.linalg
from multiprocessing import Pool, cpu_count
from polplot import Polarplot

#%% Paths

base = '/home/bing/Dropbox/work/projects/iLompe/validation/'

resolution = 10
res_folder = f'resolution_{resolution}s'

path_data    = pjoin(base, 'data', res_folder)
path_figures = pjoin(base, 'figures', res_folder)

path_data_in  = pjoin(path_data, 'pynamit_output')
path_data_out = pjoin(path_data, 'synthetic_data')

path_fig_synth = pjoin(path_figures, 'synthetic_data')
path_fig_diff = pjoin(path_figures, 'diff_comp')

for path in [path_data, path_figures,
             path_data_in, path_data_out, 
             path_fig_synth, path_fig_diff]:
    os.makedirs(path, exist_ok=True)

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

plat    = np.load(pjoin(path_data_in, 'lat.npy'))
f = plat[0] > 0
plat = plat[:, f]
plon    = np.load(pjoin(path_data_in, 'lon.npy'))[:, f]
pSH     = np.load(pjoin(path_data_in, 'SH.npy'))[:, :, f]
pSP     = np.load(pjoin(path_data_in, 'SP.npy'))[:, :, f]
times = np.arange(pSH.shape[0])

pPhi    = np.load(pjoin(path_data_in, 'Phi.npy'))[:, :, f]
pW      = np.load(pjoin(path_data_in, 'W.npy'))[:, :, f]

t0 = 620
t1 = 700
pSH = pSH[t0:t1]
pSP = pSP[t0:t1]
times = times[t0:t1]
pPhi = pPhi[t0:t1]
pW = pW[t0:t1]

#%% Interpolate Phi can transform into E

xi_grid_s  = grid.xi
eta_grid_s = grid.eta

# Prepare shared data
xi, eta = grid.projection.geo2cube(plon, plat)
points_ = np.column_stack((xi.ravel(), eta.ravel()))
points = np.column_stack((xi_grid_s.ravel(), eta_grid_s.ravel()))

def interpolate_fields(i):
    W_i = griddata(points_, pW[i].ravel(), points, method='linear').reshape(xi_grid_s.shape)
    Phi_i = griddata(points_, pPhi[i].ravel(), points, method='linear').reshape(xi_grid_s.shape)
    return W_i, Phi_i

with Pool(processes=cpu_count()) as pool:
    results = list(tqdm(pool.imap(interpolate_fields, range(pPhi.shape[0])), total=pPhi.shape[0]))

pW, pPhi = map(np.array, zip(*results))

#%% Create conductance function

pxi, peta = grid_E.projection.geo2cube(plon, plat)
ppoints = np.column_stack((pxi.ravel(), peta.ravel()))

def SH_fun(lon, lat):
    xi_int, eta_int = grid_E.projection.geo2cube(lon, lat)
    points_int = np.column_stack((xi_int.ravel(), eta_int.ravel()))
    SH_int = griddata(ppoints, SH.ravel(), points_int, method='linear')    
    if np.any(np.isnan(SH_int)):
        mask = np.isnan(SH_int)
        SH_int[mask] = griddata(ppoints, SH.ravel(), points_int, method="nearest")[mask]
    return SH_int.reshape(lon.shape)

def SP_fun(lon, lat):
    xi_int, eta_int = grid_E.projection.geo2cube(lon, lat)
    points_int = np.column_stack((xi_int.ravel(), eta_int.ravel()))
    SP_int = griddata(ppoints, SP.ravel(), points_int, method='linear')
    if np.any(np.isnan(SP_int)):
        print('There are NaNs')
        mask = np.isnan(SP_int)
        SP_int[mask] = griddata(ppoints, SP.ravel(), points_int, method="nearest")[mask]
    return SP_int.reshape(lon.shape)

#%% s2b2s

SH, SP = pSH[0], pSP[0]
model_big = lompe.Emodel(grid_big, Hall_Pedersen_conductance = (SH_fun, SP_fun))
QiA = model_big.builder.QiA

### Ionosphere
He, Hn, Hu = get_SECS_B_G_matrices(grid_E.lat.flatten(), grid_E.lon.flatten(), RI, 
                                   grid_big.lat.flatten(), grid_big.lon.flatten(),
                                   current_type = 'divergence_free',
                                   RI = RI,
                                   singularity_limit = s_limit)
H = np.vstack((He, Hn, Hu))
HQiA_I = H @ QiA
###

### Ground
He, Hn, Hu = get_SECS_B_G_matrices(grid_E.lat.flatten(), grid_E.lon.flatten(), RE, 
                                   grid_big.lat.flatten(), grid_big.lon.flatten(),
                                   current_type = 'divergence_free',
                                   RI = RI,
                                   singularity_limit = s_limit)
H = np.vstack((He, Hn, Hu))
HQiA_G = H @ QiA
###

Ee, En = get_SECS_J_G_matrices(grid_big.lat.flatten(), grid_big.lon.flatten(), 
                               grid_E.lat.flatten(), grid_E.lon.flatten(),
                               current_type = 'curl_free',
                               RI = RI, singularity_limit = s_limit)
E = np.vstack((Ee, En))

Ee_DF, En_DF = get_SECS_J_G_matrices(grid_big.lat.flatten(), grid_big.lon.flatten(), 
                               grid_E.lat.flatten(), grid_E.lon.flatten(),
                               current_type = 'divergence_free',
                               RI = RI, singularity_limit = s_limit)

# Calc Br from m_CF
hemisphere = model_big.builder.gH.hemisphere
Dn = model_big.gH.Dn_J
De = model_big.gH.De_J
Ddiv = model_big.gH.Ddiv_J
DdivdotE = Ddiv.dot(E)

stheta = np.sin(grid_E.lat.flatten()/180*np.pi)

###
E_DF = np.vstack((Ee_DF, En_DF))
curl = grid_big.curl().dot(E_DF)
###

def G_B_CF(ground=True):
    SHi = SH_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SPi = SP_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    
    c_J_CF = - Dn.dot(SPi) * Ee + De.dot(SPi) * En \
             - Dn.dot(SHi) * En * hemisphere - De.dot(SHi) * Ee * hemisphere \
             - SHi * DdivdotE * hemisphere
    
    if ground:
        return HQiA_G.dot(c_J_CF)
    else:
        return HQiA_I.dot(c_J_CF)

def G_B_DF(ground=True):
    SHi = SH_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SPi = SP_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    
    c_J_DF = - Dn.dot(SPi) * Ee_DF + De.dot(SPi) * En_DF \
            + SPi / (RI*stheta) * (Dn.dot(Ee_DF * stheta) - De.dot(En_DF)) \
            - Dn.dot(SHi) * En_DF * hemisphere \
            - De.dot(SHi) * Ee_DF * hemisphere
    
    #c_J_DF = - Dn.dot(SPi) * Ee_DF + De.dot(SPi) * En_DF \
    #        + SPi * curl \
    #        - Dn.dot(SHi) * En_DF * hemisphere \
    #        - De.dot(SHi) * Ee_DF * hemisphere
    
    if ground:        
        return HQiA_G.dot(c_J_DF)
    else:
        return HQiA_I.dot(c_J_DF)

#%% Prepare pseudo inverse scalar potential matrices


GPhi = get_SECS_J_G_matrices(grid.lat, grid.lon, grid_E.lat, grid_E.lon, current_type = 'potential',
                             RI = RI, singularity_limit = s_limit)

GW   = get_SECS_J_G_matrices(grid.lat, grid.lon, grid_E.lat, grid_E.lon, current_type = 'stream',
                             RI = RI, singularity_limit = s_limit)

reg = 1e-3

GT = GPhi.T
GTG = GT.dot(GPhi)
GTG += reg*np.median(np.diag(GTG))*np.eye(GTG.shape[0])
GPhid = scipy.linalg.solve(GTG, GT, assume_a='sym')

GT = GW.T
GTG = GT.dot(GW)
GTG += reg*np.median(np.diag(GTG))*np.eye(GTG.shape[0])
GWd = scipy.linalg.solve(GTG, GT, assume_a='sym')

'''

fin = grid_big.ingrid(plon.flatten(), plat.flatten())
plat_, plon_ = plat.flatten()[fin], plon.flatten()[fin]
bin_id = grid_big.bin_index(plon_, plat_)
bins = np.stack(bin_id, axis=1)
unique_bins, inverse_indices, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
w = 1 / counts[inverse_indices]
w /= w.max()

GPhi = get_SECS_J_G_matrices(plat_, plon_, grid_E.lat, grid_E.lon, current_type = 'potential',
                             RI = RI, singularity_limit = s_limit)

GW   = get_SECS_J_G_matrices(plat_, plon_, grid_E.lat, grid_E.lon, current_type = 'stream',
                             RI = RI, singularity_limit = s_limit)

reg = 1e-3 # 0 #1e-3

GT = GPhi.T.dot(np.diag(w))
GTG = GT.dot(GPhi)
GTG += reg*np.median(np.diag(GTG))*np.eye(GTG.shape[0])
GPhid = scipy.linalg.solve(GTG, GT, assume_a='sym')

GT = GW.T.dot(np.diag(w))
GTG = GT.dot(GW)
GTG += reg*np.median(np.diag(GTG))*np.eye(GTG.shape[0])
GWd = scipy.linalg.solve(GTG, GT, assume_a='sym')

GPhi = get_SECS_J_G_matrices(grid.lat, grid.lon, grid_E.lat, grid_E.lon, current_type = 'potential',
                             RI = RI, singularity_limit = s_limit)

GW   = get_SECS_J_G_matrices(grid.lat, grid.lon, grid_E.lat, grid_E.lon, current_type = 'stream',
                             RI = RI, singularity_limit = s_limit)
'''
#%% Loop over all times

Phi = np.zeros((pPhi.shape[0], grid.shape[0], grid.shape[1]))
W   = np.zeros((pPhi.shape[0], grid.shape[0], grid.shape[1]))

bshape = (Phi.shape[0], grid_E.shape[0], grid_E.shape[1])
Be_g = np.zeros(bshape)
Bn_g = np.zeros(bshape)
Bu_g = np.zeros(bshape)
Be_i = np.zeros(bshape)
Bn_i = np.zeros(bshape)
Bu_i = np.zeros(bshape)

dBrdt = np.zeros((bshape[0], grid_big.shape[0], grid_big.shape[1]))

Ee_DF, En_DF = get_SECS_J_G_matrices(grid_big.lat.flatten(), grid_big.lon.flatten(), 
                                     grid_E.lat.flatten(), grid_E.lon.flatten(),
                                     current_type = 'divergence_free',
                                     RI = RI, singularity_limit = s_limit)
E_DF = np.vstack((Ee_DF, En_DF))
curl = grid_big.curl().dot(E_DF)

for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    
    #m_pot = GPhid.dot(pPhi[i].flatten()[fin])
    #m_ind = GWd.dot(pW[i].flatten()[fin])
    m_pot = GPhid.dot(pPhi[i].flatten())
    m_ind = GWd.dot(pW[i].flatten())
    
    # Predict Phi
    Phii = GPhi.dot(m_pot)
    Phi[i] = Phii.reshape(grid.shape)
    
    # Predict W
    Wi = GW.dot(m_ind)
    W[i] = Wi.reshape(grid.shape)
    
    # Predict B ground
    SH, SP = pSH[i], pSP[i]    
    G_CF = G_B_CF(ground=True)
    G_DF = G_B_DF(ground=True)
    
    Be_pot, Bn_pot, Bu_pot = np.split(G_CF.dot(m_pot), 3)
    Be_ind, Bn_ind, Bu_ind = np.split(G_DF.dot(m_ind), 3)
    
    Bei = Be_pot + Be_ind
    Bni = Bn_pot + Bn_ind
    Bui = Bu_pot + Bu_ind
        
    Be_g[i] = Bei.reshape(grid_E.shape)
    Bn_g[i] = Bni.reshape(grid_E.shape)
    Bu_g[i] = Bui.reshape(grid_E.shape)
    
    # Predict B ionosphere  
    G_CF = G_B_CF(ground=False)
    G_DF = G_B_DF(ground=False)
    
    Be_pot, Bn_pot, Bu_pot = np.split(G_CF.dot(m_pot), 3)
    Be_ind, Bn_ind, Bu_ind = np.split(G_DF.dot(m_ind), 3)
    
    Bei = Be_pot + Be_ind
    Bni = Bn_pot + Bn_ind
    Bui = Bu_pot + Bu_ind
        
    Be_i[i] = Bei.reshape(grid_E.shape)
    Bn_i[i] = Bni.reshape(grid_E.shape)
    Bu_i[i] = Bui.reshape(grid_E.shape)
    
    # dBrdt at ionosphere with curl operator
    dBrdt[i] = -curl.dot(m_ind).reshape(grid_big.shape)

#%% Calculate dB/dt on ground

def forward_diff(var):    
    dvar = np.zeros_like(var)
    dvar[:-1] = var[1:] - var[:-1]
    dvar[-1] = dvar[-2]
    return dvar

def backward_diff(var):    
    dvar = np.zeros_like(var)
    dvar[1:] = var[1:] - var[:-1]
    dvar[0] = dvar[1]
    return dvar

def central_diff(var):    
    dvar = np.zeros_like(var)
    dvar[1:-1] = var[2:] - var[:-2]
    dvar[0] = dvar[1]
    dvar[-1] = dvar[2]
    return dvar

def spline_diff_(x, y):
    # Fit spline and derivative
    spl = UnivariateSpline(x, y, k=3, s=0)
    dspl = spl.derivative()
    # Predict
    yy  = spl(x)
    dyy = dspl(x)
    return yy, dyy

def spline_diff(x, var):
    var_pred = np.zeros(var.shape)
    dvar     = np.zeros(var.shape)
    for i in range(var.shape[1]):
        for j in range(var.shape[2]):
            yy, dyy = spline_diff_(x, var[:, i, j])
            var_pred[:, i, j] = yy
            dvar[:, i, j]     = dyy
    return var_pred, dvar

def Pchi_diff(x, var):
    dvar     = np.zeros(var.shape)
    for i in range(var.shape[1]):
        for j in range(var.shape[2]):
            dvar[:, i, j] = PchipInterpolator(x, var[:, i, j]).derivative(1)(x)
    return dvar

dBu_fd = forward_diff(Bu_i)

dBe_bd_g = backward_diff(Be_g)
dBn_bd_g = backward_diff(Bn_g)
dBu_bd_g = backward_diff(Bu_g)

dBe_bd_i = backward_diff(Be_i)
dBn_bd_i = backward_diff(Bn_i)
dBu_bd_i = backward_diff(Bu_i)

dBu_cd = central_diff(Bu_i)

Bes_g, dBes_g = spline_diff(times, Be_g)
Bns_g, dBns_g = spline_diff(times, Bn_g)
Bus_g, dBus_g = spline_diff(times, Bu_g)

Bes_i, dBes_i = spline_diff(times, Be_i)
Bns_i, dBns_i = spline_diff(times, Bn_i)
Bus_i, dBus_i = spline_diff(times, Bu_i)

dBeP_g = Pchi_diff(times, Be_g)
dBnP_g = Pchi_diff(times, Bn_g)
dBuP_g = Pchi_diff(times, Bu_g)

dBeP_i = Pchi_diff(times, Be_i)
dBnP_i = Pchi_diff(times, Bn_i)
dBuP_i = Pchi_diff(times, Bu_i)

#%% Compare dBdt calculations

Bmax = np.max(abs(np.stack((Be_g, Bn_g, Bu_g, Be_i, Bn_i, Bu_i))))
dBrdtmax = np.max(abs(dBrdt))

loop = tqdm(enumerate(times), total=times.size, desc='Comparison of interpolated Pynamit and synthetic Lompe')
plt.ioff()
for i, t in loop:
    fig, axs = plt.subplots(3, 2, figsize=(10, 15))
    paxs = np.array([Polarplot(ax, minlat=40) for ax in axs.flatten()]).reshape(axs.shape)
        
    paxs[0, 0].contourf(grid_big.lat, grid_big.lon/15, dBrdt[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')
    axs[0, 0].set_title('Curl W')
    
    paxs[1, 0].contourf(grid_E.lat, grid_E.lon/15, dBus_i[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')
    axs[1, 0].set_title('Spline')
    
    paxs[2, 0].contourf(grid_E.lat, grid_E.lon/15, dBuP_i[i]*3, levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')
    axs[2, 0].set_title('Pchi')
    
    paxs[0, 1].contourf(grid_E.lat, grid_E.lon/15, dBu_fd[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')
    axs[0, 1].set_title('Forwards')
    
    paxs[1, 1].contourf(grid_E.lat, grid_E.lon/15, dBu_bd[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')
    axs[1, 1].set_title('Backwards')
    
    paxs[2, 1].contourf(grid_E.lat, grid_E.lon/15, dBu_cd[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')
    axs[2, 1].set_title('central')
    
    filename = f't_{str(t).zfill(3)}.png'
    plt.savefig(pjoin(path_fig_diff, filename), bbox_inches='tight')
    plt.close('all')
plt.ion()

#%%

Phimin = pPhi.min()
Phimax = pPhi.max()
Phistep = 4000

Wmin = pW.min()
Wmax = pW.max()
Wstep = 500

Bmax = np.max(abs(np.stack((Be_g, Bn_g, Bu_g, Be_i, Bn_i, Bu_i))))
dBrdtmax = np.max(abs(dBrdt))

loop = tqdm(enumerate(times), total=times.size, desc='Comparison of interpolated Pynamit and synthetic Lompe')
plt.ioff()
for i, t in loop:
    fig, axs = plt.subplots(4, 4, figsize=(20, 20))
    paxs = np.array([Polarplot(ax, minlat=40) for ax in axs.flatten()]).reshape(axs.shape)
    
    paxs[0, 0].contour(grid.lat, grid.lon/15, pPhi[i], levels=np.arange(Phimin, Phimax, Phistep), colors='k', linewidths=.5)
    paxs[0, 1].contour(grid.lat, grid.lon/15, Phi[i], levels=np.arange(Phimin, Phimax, Phistep), colors='k', linewidths=.5)
    axs[0, 0].set_title('Interpolated Pynamit Phi')
    axs[0, 1].set_title('Lompe Phi')
    
    paxs[0, 2].contour(grid.lat, grid.lon/15, pW[i], levels=np.arange(Wmin, Wmax, Wstep), colors='k', linewidths=.5)
    paxs[0, 3].contour(grid.lat, grid.lon/15, W[i], levels=np.arange(Wmin, Wmax, Wstep), colors='k', linewidths=.5)
    axs[0, 2].set_title('Interpolated Pynamit W')
    axs[0, 3].set_title('Lompe W')
    
    paxs[1, 0].contourf(grid_E.lat, grid_E.lon/15, Be_i[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[1, 1].contourf(grid_E.lat, grid_E.lon/15, Bn_i[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[1, 2].contourf(grid_E.lat, grid_E.lon/15, Bu_i[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[1, 3].contourf(grid_big.lat, grid_big.lon/15, dBrdt[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')        
    axs[1, 0].set_title('Be at ionosphere')
    axs[1, 1].set_title('Bn at ionosphere')
    axs[1, 2].set_title('Bu at ionosphere')
    axs[1, 3].set_title('dBrdt at ionosphere (curl)')
    
    paxs[2, 0].contourf(grid_E.lat, grid_E.lon/15, Bes_i[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[2, 1].contourf(grid_E.lat, grid_E.lon/15, Bns_i[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[2, 2].contourf(grid_E.lat, grid_E.lon/15, Bus_i[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[2, 3].contourf(grid_E.lat, grid_E.lon/15, dBus_i[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')        
    axs[2, 0].set_title('Be at ionosphere (spline)')
    axs[2, 1].set_title('Bn at ionosphere (spline)')
    axs[2, 2].set_title('Bu at ionosphere (spline)')
    axs[2, 3].set_title('dBrdt spline at ionosphere')
    
    paxs[3, 0].contourf(grid_E.lat, grid_E.lon/15, Be_g[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[3, 1].contourf(grid_E.lat, grid_E.lon/15, Bn_g[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[3, 2].contourf(grid_E.lat, grid_E.lon/15, Bu_g[i], levels=np.linspace(-Bmax, Bmax, 40), cmap='bwr')
    paxs[3, 3].contourf(grid_E.lat, grid_E.lon/15, dBuP_i[i], levels=np.linspace(-dBrdtmax, dBrdtmax, 40), cmap='bwr')        
    axs[3, 0].set_title('Be at ground')
    axs[3, 1].set_title('Bn at ground')
    axs[3, 2].set_title('Bu at ground')
    axs[3, 3].set_title('dBrdt Pchi at ionosphere')
    
    filename = f't_{str(t).zfill(3)}.png'
    plt.savefig(pjoin(path_fig_synth, filename), bbox_inches='tight')
    plt.close('all')
plt.ion()

#%% Save synthetic data

np.save(pjoin(path_data_out, 'Phi.npy'), Phi)
np.save(pjoin(path_data_out, 'W.npy'), W)

np.save(pjoin(path_data_out, 'Be_g.npy'), Be_g)
np.save(pjoin(path_data_out, 'Bn_g.npy'), Bn_g)
np.save(pjoin(path_data_out, 'Bu_g.npy'), Bu_g)
np.save(pjoin(path_data_out, 'Be_i.npy'), Be_i)
np.save(pjoin(path_data_out, 'Bn_i.npy'), Bn_i)
np.save(pjoin(path_data_out, 'Bu_i.npy'), Bu_i)

#np.save(pjoin(path_data_out, 'dBe_g.npy'), dBes_g)
#np.save(pjoin(path_data_out, 'dBn_g.npy'), dBns_g)
#np.save(pjoin(path_data_out, 'dBu_g.npy'), dBus_g)
#np.save(pjoin(path_data_out, 'dBe_i.npy'), dBes_i)
#np.save(pjoin(path_data_out, 'dBn_i.npy'), dBns_i)
#np.save(pjoin(path_data_out, 'dBu_i.npy'), dBus_i)

np.save(pjoin(path_data_out, 'dBe_g.npy'), dBe_bd_g)
np.save(pjoin(path_data_out, 'dBn_g.npy'), dBn_bd_g)
np.save(pjoin(path_data_out, 'dBu_g.npy'), dBu_bd_g)
np.save(pjoin(path_data_out, 'dBe_i.npy'), dBe_bd_i)
np.save(pjoin(path_data_out, 'dBn_i.npy'), dBn_bd_i)
np.save(pjoin(path_data_out, 'dBu_i.npy'), dBu_bd_i)

np.save(pjoin(path_data_out, 'SH.npy'), pSH)
np.save(pjoin(path_data_out, 'SP.npy'), pSP)
np.save(pjoin(path_data_out, 'clat.npy'), plat)
np.save(pjoin(path_data_out, 'clon.npy'), plon)

np.save(pjoin(path_data_out, 'times.npy'), times)
