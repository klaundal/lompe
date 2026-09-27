#%% Import 

import numpy as np
import apexpy

#%% Regularizer

quantities = ['model', 'FAC']
derivatives = ['ns', 'ew']

class Regularizer(object):
    def __init__(self, gH, builder=None, lreg=0, LTL=None, quantity='model', 
                 scale=True, derivative=None, dipole=None, epoch=2015, refh=110, 
                 lat_lim=None):
        """Create a model- or FAC-based quadratic regularization matrix.

        Derivatives are geographic when ``dipole`` is None. If ``dipole`` is
        True, the grid coordinates are assumed to already be dipole
        coordinates. If it is False, geographic derivatives are rotated into
        quasi-dipole directions with Apex, matching the original Emodel
        behavior. ``lat_lim`` tapers only east-west derivatives toward the
        magnetic pole.
        """
        
        self.lreg = lreg # Regularization parameter
        self.quantity = quantity # Quantity ti be regularized
        self.derivative = derivative # Derivative of regularized quantity
        self.LTL = LTL # Roughening matrix
        self.scale = scale # Enable regularization scaling
        self.LTL_scale = 1 # Scale
        if dipole is None: # Enable magnetic derivatives
            self.mag = False
        else:
            self.mag = True
        self.epoch = epoch # Epoch for magnetic derivatives [year]
        self.refh = refh # Apex height for magnetic derivatives [km]
        self.lat_lim = lat_lim
                
        # Check if the requested quantity exists
        if self.LTL is None and self.quantity not in quantities:
            raise ValueError(f'Quantity not recognized: {quantity}')
        
        # Check if the requested derivative exists
        if self.LTL is None and self.derivative is not None and self.derivative not in derivatives:
            raise ValueError(f'Derivative not recognized: {derivative}')
        
        # Check if builder is present if necessary
        if self.LTL is None and quantity != 'model' and builder is None:
            raise ValueError('No builder provided')
        
        # Check that LTL has known shape
        if self.LTL is not None and self.LTL.shape[0] != self.LTL.shape[1]:
            raise ValueError('LTL has to be square')
        if self.LTL is not None and self.LTL.shape[0] != gH.size_E:
            raise ValueError('LTL does not have a known size')
        
        # Start by getting the right quantity
        if self.LTL is None:
            if self.quantity == 'model':
                L = np.eye(gH.size_E)
            if self.quantity == 'FAC':
                L = builder.FAC_matrix_CF()
        
        # D acts on the rows of L: FAC is on grid_J and the model is on grid_E.
        if self.LTL is None and self.derivative is not None:
            if L.shape[0] == gH.size_J:
                lat, lon = gH.lat_J.flatten(), gH.lon_J.flatten()
                De, Dn = gH.De_J, gH.Dn_J
            elif L.shape[0] == gH.size_E:
                lat, lon = gH.lat_E.flatten(), gH.lon_E.flatten()
                De, Dn = gH.De_E, gH.Dn_E
            else:
                raise ValueError('Regularized quantity has an unknown grid size')

            # With dipole coordinates the grid derivatives already point in
            # magnetic east/north. dipole=None is the geographic mode.
            if dipole is None or dipole is True:
                self.D = Dn if derivative == 'ns' else De
                derivative_lat = lat
            else:
                # Geographic grids use normalized QD base vectors to rotate
                # their derivatives into magnetic east/north directions.
                apx = apexpy.Apex(epoch=self.epoch, refh=self.refh)
                mlat, _ = apx.geo2apex(lat, lon, self.refh)
                f1, f2 = apx.basevectors_qd(lat, lon, self.refh)
                f1 = f1 / np.linalg.norm(f1, axis=0)
                f2 = f2 / np.linalg.norm(f2, axis=0)

                if derivative == 'ns':
                    self.D = De * f2[0].reshape((-1, 1)) \
                           + Dn * f2[1].reshape((-1, 1))
                else:
                    self.D = De * f1[0].reshape((-1, 1)) \
                           + Dn * f1[1].reshape((-1, 1))
                derivative_lat = mlat

        # Apply latitude limit if requested
        if self.LTL is None and self.lat_lim is not None:
            if derivative != 'ew':
                raise ValueError('lat_lim can only be used with east-west regularization')
            if not isinstance(self.lat_lim, (tuple, list, np.ndarray)) or len(self.lat_lim) != 2:
                raise ValueError('lat_lim must contain two latitude values')

            a, b = self.lat_lim
            if not np.isscalar(a) or not np.isscalar(b) or not np.all(np.isfinite([a, b])):
                raise ValueError('lat_lim values must be finite numbers')
            if a >= b:
                raise ValueError('lat_lim must increase from equatorward to poleward')

            hemisphere = getattr(gH, 'hemisphere', None)
            if hemisphere not in [-1, 1]:
                raise ValueError('gH.hemisphere must be 1 or -1 when lat_lim is used')

            signed_lat = hemisphere * np.asarray(derivative_lat)
            lat_weight = np.where(
                signed_lat < a,
                1,
                np.where(signed_lat > b, 0, (b - signed_lat) / (b - a)),
            )
            self.D = self.D * lat_weight.reshape((-1, 1))

        # Finally, combine
        if self.LTL is None:
            if self.derivative is None:
                self.LTL = L.T.dot(L)
            else:
                self.LTL = L.T.dot(self.D.T).dot(self.D).dot(L)
        
        # If scaling is requested
        self.LTL_scale = 1
        if scale:
            self.LTL_scale = np.median(np.diag(self.LTL))
        
