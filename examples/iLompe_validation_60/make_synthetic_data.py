#%% Import

import os
import numpy as np
import lompe
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.interpolate import griddata
from secsy import get_SECS_B_G_matrices, get_SECS_J_G_matrices
from scipy.interpolate import LSQUnivariateSpline

#%% Paths

base = '/home/bing/Dropbox/work/temp_storage/'
path_in  = os.path.join(base, 'iLompe_validation_60')
path_out = os.path.join(path_in, 'synthetic_data')

#%% Constants

RE = 6371*1e3
RI = RE + 110e3

#%% Generate grids

# set up grid
position = (0, 90) # lon, lat
orientation = 0
L, W, Lres, Wres = 5e7, 5e7, 200.e3, 200.e3 # dimensions and resolution of grid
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

plat    = np.load(os.path.join(path_in, 'lat.npy'))
f = plat[0] > 0
plat = plat[:, f]
plon    = np.load(os.path.join(path_in, 'lon.npy'))[:, f]
pSH     = np.load(os.path.join(path_in, 'SH.npy'))[:, :, f]
pSP     = np.load(os.path.join(path_in, 'SP.npy'))[:, :, f]
times = np.arange(pSH.shape[0]) * 10

pPhi    = np.load(os.path.join(path_in, 'Phi_interpolated.npy'))
pW      = np.load(os.path.join(path_in, 'W_interpolated.npy'))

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

#He, Hn, Hu = get_SECS_B_G_matrices(grid_E.lat.flatten(), grid_E.lon.flatten(), RE, 
#                                   grid_big.lat.flatten(), grid_big.lon.flatten(),
#                                   current_type = 'divergence_free',
#                                   RI = RI,
#                                   singularity_limit = s_limit)
He, Hn, Hu = get_SECS_B_G_matrices(grid_E.lat.flatten(), grid_E.lon.flatten(), RI, 
                                   grid_big.lat.flatten(), grid_big.lon.flatten(),
                                   current_type = 'divergence_free',
                                   RI = RI,
                                   singularity_limit = s_limit)
H = np.vstack((He, Hn, Hu))
HQiA = H @ QiA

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

def G_B_CF():
    SHi = SH_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SPi = SP_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    
    c_J_CF = - Dn.dot(SPi) * Ee + De.dot(SPi) * En \
             - Dn.dot(SHi) * En * hemisphere - De.dot(SHi) * Ee * hemisphere \
             - SHi * DdivdotE * hemisphere
    
    return HQiA.dot(c_J_CF)

def G_B_DF():
    SHi = SH_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    SPi = SP_fun(grid_big.lon, grid_big.lat).reshape(-1, 1)
    
    c_J_DF = - Dn.dot(SPi) * Ee_DF + De.dot(SPi) * En_DF \
            + SPi * curl \
            - Dn.dot(SHi) * En_DF * hemisphere \
            - De.dot(SHi) * Ee_DF * hemisphere
    
    return HQiA.dot(c_J_DF)

#%%

# Area of the mesh grid cells
A = grid_E.A.flatten()

# Curl relation of the DF SECS
Q = np.eye(grid_E.size) - A.dot(np.full((grid_E.size, grid_E.size), 1 / (4 * np.pi * grid_E.R**2)))

G = np.diag(1/A).dot(Q)

fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].tricontourf(grid_E.xi.flatten(), grid_E.eta.flatten(), np.sum(G, axis=1))
axs[1].tricontourf(grid_big.xi.flatten(), grid_big.eta.flatten(), np.sum(DdivdotE, axis=1))


fig = plt.figure(figsize=(10, 5))
plt.tricontourf(grid_E.xi.flatten(), grid_E.eta.flatten(), np.sum(G, axis=1))
plt.colorbar()

fig = plt.figure(figsize=(10, 5))
plt.tricontourf(grid_big.xi.flatten(), grid_big.eta.flatten(), np.sum(DdivdotE, axis=1))
plt.colorbar()

q = 1/(RI*stheta) * (Dn.dot(Ee_DF * stheta) - De.dot(En_DF))

fig = plt.figure(figsize=(10, 5))
plt.tricontourf(grid_big.xi.flatten(), grid_big.eta.flatten(), np.sum(q, axis=1))
plt.colorbar()

#%% Prepare pseudo inverse scalar potential matrices

#SH, SP = pSH[0], pSP[0]

GPhi = get_SECS_J_G_matrices(grid.lat, grid.lon, grid_E.lat, grid_E.lon, current_type = 'potential',
                             RI = RI, singularity_limit = s_limit)

GW   = get_SECS_J_G_matrices(grid.lat, grid.lon, grid_E.lat, grid_E.lon, current_type = 'stream',
                             RI = RI, singularity_limit = s_limit)

lreg = 1e-3 #1e-3

GTG = GPhi.T.dot(GPhi)
GTG += lreg*np.median(np.diag(GTG))*np.eye(GTG.shape[0])
GPhid = np.linalg.lstsq(GTG, GPhi.T, rcond=None)[0]

GTG = GW.T.dot(GW)
GTG += lreg*np.median(np.diag(GTG))*np.eye(GTG.shape[0])
GWd = np.linalg.lstsq(GTG, GW.T, rcond=None)[0]

#%% Loop over all times

Phi = np.zeros_like(pPhi)
W   = np.zeros_like(pPhi)

bshape = (Phi.shape[0], grid_E.shape[0], grid_E.shape[1])
Be = np.zeros(bshape)
Bn = np.zeros(bshape)
Bu = np.zeros(bshape)

###

# Area of the mesh grid cells
A = grid_E.A.flatten()

# Curl relation of the DF SECS
Q = np.eye(grid_E.size) - A.dot(np.full((grid_E.size, grid_E.size), 1 / (4 * np.pi * grid_E.R**2)))

G = -np.diag(1/A).dot(Q)

dBrdt = np.zeros(bshape)

G = -(Dn.dot(Ee_DF * stheta) - De.dot(En_DF)) / (RI*stheta)
#G = -(Dn.dot(Ee_DF) - De.dot(En_DF))

Ee_DF, En_DF = get_SECS_J_G_matrices(grid_big.lat.flatten(), grid_big.lon.flatten(), 
                                     grid_E.lat.flatten(), grid_E.lon.flatten(),
                                     current_type = 'divergence_free',
                                     RI = RI, singularity_limit = s_limit)
E_DF = np.vstack((Ee_DF, En_DF))
curl = grid_big.curl().dot(E_DF)

dBrdt = np.zeros((bshape[0], grid_big.shape[0], grid_big.shape[1]))

###

for i in tqdm(range(Phi.shape[0]), total=Phi.shape[0]):
    
    if i < 600:
        continue
    if i > 700:
        continue
    
    m_pot = GPhid.dot(pPhi[i].ravel())
    m_ind = GWd.dot(pW[i].ravel())
    
    SH, SP = pSH[i], pSP[i]    
    G_CF = G_B_CF()
    G_DF = G_B_DF()
    
    Be_pot, Bn_pot, Bu_pot = np.split(G_CF.dot(m_pot), 3)
    Be_ind, Bn_ind, Bu_ind = np.split(G_DF.dot(m_ind), 3)
    
    Bei = Be_pot + Be_ind
    Bni = Bn_pot + Bn_ind
    Bui = Bu_pot + Bu_ind
    
    Phii = GPhi.dot(m_pot)
    Wi = GW.dot(m_ind)
    
    Phi[i] = Phii.reshape(grid.shape)
    W[i] = Wi.reshape(grid.shape)
    
    Be[i] = Bei.reshape(grid_E.shape)
    Bn[i] = Bni.reshape(grid_E.shape)
    Bu[i] = Bui.reshape(grid_E.shape)
    
    ###
    #dBrdt[i] = G.dot(m_ind).reshape(grid_E.shape)
    #dBrdt[i] = G.dot(m_ind).reshape(grid_big.shape)
    dBrdt[i] = -curl.dot(m_ind).reshape(grid_big.shape)
    ###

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

def spline_diff_(x, y, step=10):
    # Fit spline and derivative
    steps = (x[-1] - x[0]) // step
    spl = LSQUnivariateSpline(x, y, np.linspace(x[1], x[-2], steps))
    dspl = spl.derivative()
    # Predict
    yy  = spl(x)
    dyy = dspl(x)
    return yy, dyy

def spline_diff(x, var, step=10):
    var_pred = np.zeros(var.shape)
    dvar     = np.zeros(var.shape)
    for i in range(var.shape[1]):
        for j in range(var.shape[2]):
            yy, dyy = spline_diff_(x, var[:, i, j], step=step)
            var_pred[:, i, j] = yy
            dvar[:, i, j]     = dyy
    return var_pred, dvar

dBe = forward_diff(Be)
dBn = forward_diff(Bn)
dBu = forward_diff(Bu)

dBe = backward_diff(Be)
dBn = backward_diff(Bn)
dBu = backward_diff(Bu)

dBe = central_diff(Be)
dBn = central_diff(Bn)
dBu = central_diff(Bu)

Be_pred, dBes = spline_diff(times, Be, step=11)
Bn_pred, dBns = spline_diff(times, Bn, step=11)
Bu_pred, dBus = spline_diff(times, Bu, step=11)

#%%

t0 = 6650
t1 = 6850
f = (times >= t0) & (times <= t1)

fig, axs = plt.subplots(3, 2, figsize=(20, 10), sharex=True)
axs[0, 0].plot(times[f], Be[f, 23, 23]*1e9)
axs[0, 0].plot(times[f], Be_pred[f, 23, 23]*1e9)
axs[1, 0].plot(times[f], Bn[f, 23, 23]*1e9)
axs[1, 0].plot(times[f], Bn_pred[f, 23, 23]*1e9)
axs[2, 0].plot(times[f], Bu[f, 23, 23]*1e9)
axs[2, 0].plot(times[f], Bu_pred[f, 23, 23]*1e9)


axs[0, 1].plot(times[f], dBe[f, 23, 23]*1e9)
axs[0, 1].plot(times[f], dBes[f, 23, 23]*1e9)
axs[1, 1].plot(times[f], dBn[f, 23, 23]*1e9)
axs[1, 1].plot(times[f], dBns[f, 23, 23]*1e9)
axs[2, 1].plot(times[f], dBu[f, 23, 23]*1e9)
axs[2, 1].plot(times[f], dBus[f, 23, 23]*1e9)

#%% Save synthetic data

np.save(path_out + 'Phi.npy', Phi)
np.save(path_out + 'W.npy', W)

np.save(path_out + 'Be.npy', Be)
np.save(path_out + 'Bn.npy', Bn)
np.save(path_out + 'Bu.npy', Bu)

np.save(path_out + 'dBe.npy', dBe)
np.save(path_out + 'dBn.npy', dBn)
np.save(path_out + 'dBu.npy', dBu)

np.save(path_out + 'SH.npy', pSH)
np.save(path_out + 'SP.npy', pSP)
np.save(path_out + 'clat.npy', plat)
np.save(path_out + 'clon.npy', plon)

np.save(path_out + 'times.npy', times)

#%% Diagnostic plot 1

plt.ioff()
fig, axs = plt.subplots(2, 2, figsize=(12, 12))
axs[0,0].imshow(pPhi[10],   cmap='bwr')
axs[0,1].imshow(Phi[10], cmap='bwr')
axs[1,0].imshow(pW[10],   cmap='bwr')
axs[1,1].imshow(W[10], cmap='bwr')

for ax, tit in zip(axs.ravel(), ['Phi interpolation', f'Phi SECS reconstruction, reg {lreg}', 'W interpolation', f'W SECS reconstruction, reg {lreg}']):
    ax.set_title(tit)

plt.savefig(path_out + 'scalar_reconstruction.png', bbox_inches='tight')
plt.close('all')
plt.ion()

#%% Diagnostic plot 2

plt.ioff()
fig, axs = plt.subplots(2, 2, figsize=(12, 12))
axs[0,0].imshow(np.std(np.diff(pPhi[:10], axis=0), axis=0),   cmap='Reds')
axs[0,1].imshow(np.std(np.diff(Phi[:10], axis=0), axis=0),   cmap='Reds')
axs[1,0].imshow(np.std(np.diff(pW[:10], axis=0), axis=0),   cmap='Reds')
axs[1,1].imshow(np.std(np.diff(W[:10], axis=0), axis=0),   cmap='Reds')

for ax, tit in zip(axs.ravel(), ['Phi interpolation', f'Phi SECS reconstruction, reg {lreg}', 'W interpolation', f'W SECS reconstruction, reg {lreg}']):
    ax.set_title(tit)

plt.savefig(path_out + 'scalar_std_of_diff.png', bbox_inches='tight')
plt.close('all')
plt.ion()

#%% Diagnostic plot 3

plt.ioff()
fig, axs = plt.subplots(1, 3, figsize=(12, 6))
axs[0].imshow(np.log10(np.std(np.diff(Be[:10], axis=0), axis=0)),   cmap='Reds')
axs[1].imshow(np.log10(np.std(np.diff(Bn[:10], axis=0), axis=0)),   cmap='Reds')
axs[2].imshow(np.log10(np.std(np.diff(Bu[:10], axis=0), axis=0)),   cmap='Reds')

for ax, tit in zip(axs.ravel(), [f'Be prediction, reg {lreg}', f'Bn prediction, reg {lreg}', f'Bu prediction, reg {lreg}']):
    ax.set_title(tit)

plt.savefig(path_out + 'B_std_of_diff.png', bbox_inches='tight')
plt.close('all')
plt.ion()

'''
#%%
q = 60
fig, axs = plt.subplots(1, 3, figsize=(12, 6))
axs[0].contour(grid.xi, grid.eta, W[q], colors='blue')
axs[1].contour(grid.xi, grid.eta, W_m[q], colors='blue')
Br2W   = np.load('/home/bing/Dropbox/work/code/repos/lompe_induction/validation/models_iLompe_60/Br2W.npy')
axs[2].contour(grid.xi_mesh, grid.eta_mesh, Br2W.dot(dBu[q].ravel()).reshape(grid.xi_mesh.shape), colors='blue')


#%%

q = 60
fig, axs = plt.subplots(1, 2, figsize=(12, 6))
axs[0].contourf(grid.xi_mesh, grid.eta_mesh, dBu[q], cmap='bwr', levels=np.linspace(-50, 50, 40)*1e-9)
axs[1].contourf(grid.xi_mesh, grid.eta_mesh, dBrdt[q], cmap='bwr', levels=np.linspace(-300, 300, 40)*1e-9)
'''

#%%

fig, axs = plt.subplots(6, 2, figsize=(20, 30))
for i in range(6):
    #axs[i, 0].contourf(grid_E.xi, grid_E.eta, dBu[669+i]*1e9, cmap='bwr', levels=np.linspace(-20, 20, 40))
    axs[i, 0].contourf(grid_E.xi, grid_E.eta, dBus[669+i]*1e9*10, cmap='bwr', levels=np.linspace(-20, 20, 40))
    #axs[i, 1].contourf(grid_E.xi, grid_E.eta, dBrdt[182+i]*1e9, cmap='bwr', levels=np.linspace(-200, 200, 40))
    axs[i, 1].contourf(grid_big.xi, grid_big.eta, dBrdt[669+i]*1e9, cmap='bwr', levels=np.linspace(-20, 20, 40))
    axs[i, 0].set_title('diff B(E$_{pot}$, E$_{ind}$)' + f' : t={i}', fontsize=20)
    axs[i, 1].set_title('-curl(E$_{ind}$)' + f' : t={i}', fontsize=20)

plt.suptitle('dBr/dt at ionosphere', y=.9, fontsize=25)













