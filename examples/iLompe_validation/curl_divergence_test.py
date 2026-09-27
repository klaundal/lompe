#%% Import 

import numpy as np
import lompe
import matplotlib.pyplot as plt
from secsy import get_SECS_J_G_matrices

#%% Constants

RI = 6.5e6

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

#%% E field design matrices

Ee_CF, En_CF = get_SECS_J_G_matrices(grid.lat.flatten(), grid.lon.flatten(), 
                                     grid_E.lat.flatten(), grid_E.lon.flatten(),
                                     current_type = 'curl_free',
                                     RI = RI, singularity_limit = s_limit)
E_CF = np.vstack((Ee_CF, En_CF))

Ee_DF, En_DF = get_SECS_J_G_matrices(grid.lat.flatten(), grid.lon.flatten(), 
                                     grid_E.lat.flatten(), grid_E.lon.flatten(),
                                     current_type = 'divergence_free',
                                     RI = RI, singularity_limit = s_limit)
E_DF = np.vstack((Ee_DF, En_DF))

#%% curl and divergence Ronchi

divergence = grid.divergence()
curl = grid.curl()

d_CF = divergence.dot(E_CF)
d_DF = divergence.dot(E_DF)

c_CF = curl.dot(E_CF)
c_DF = curl.dot(E_DF)

#%% Curl and divergence from SECS definition

# Area of the mesh grid cells
A = grid_E.A.flatten()

# Curl relation of the DF SECS
Q = np.eye(grid_E.size) - A.dot(np.full((grid_E.size, grid_E.size), 1 / (4 * np.pi * grid.R**2)))

dc = np.diag(1/A).dot(Q)

#%% Comparison of divergence

m = np.ones(grid_E.size)*1

fig, axs = plt.subplots(1,3, figsize=(15,5))
c0 = axs[0].contourf(grid.xi, grid.eta, d_CF.dot(m).reshape(grid.shape))
c1 = axs[1].contourf(grid.xi, grid.eta, d_DF.dot(m).reshape(grid.shape))
c2 = axs[2].contourf(grid_E.xi, grid_E.eta, dc.dot(m).reshape(grid_E.shape))
fig.colorbar(c0, ax=axs[0])
fig.colorbar(c1, ax=axs[1])
fig.colorbar(c2, ax=axs[2])
plt.suptitle('Divergence test, model = 1')
axs[0].set_title('Curl-free E (Ronchi)')
axs[1].set_title('Divergence-free E (Ronchi)')
axs[2].set_title('SECS relation')

#%% Comparison of curl

fig, axs = plt.subplots(1,3, figsize=(15,5))
c0 = axs[0].contourf(grid.xi, grid.eta, c_CF.dot(m).reshape(grid.shape))
c1 = axs[1].contourf(grid.xi, grid.eta, c_DF.dot(m).reshape(grid.shape))
c2 = axs[2].contourf(grid_E.xi, grid_E.eta, dc.dot(m).reshape(grid_E.shape))
fig.colorbar(c0, ax=axs[0])
fig.colorbar(c1, ax=axs[1])
fig.colorbar(c2, ax=axs[2])
plt.suptitle('Curl test, model = 1')
axs[0].set_title('Curl-free E (Ronchi)')
axs[1].set_title('Divergence-free E (Ronchi)')
axs[2].set_title('SECS relation')