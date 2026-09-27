#%% Import 

import numpy as np
from scipy.linalg import lstsq, cho_factor, cho_solve, solve_triangular

#%% Check is GPU depedencies and hardware is available

try:
    import cupy as cp
    import gc
    gpu_avail = True
except:
    gpu_avail = False

#%%

class Solver(object):
    def __init__(self, G=None, d=None, w=None, GTG=None, GTd=None, reg=None, use_gpu=False, **kwargs):
        
        # Store relevant inputs
        self.G = G
        self.d = d
        self.w = w
        self.use_gpu = use_gpu
        self.kwargs = kwargs
        
        # Initiate relevant variables
        self._GT = None
        self._GTd = GTd
        self._GTG = GTG
        self._GTG_scale = None
        
        if self._GTG is None and self.G is None:
            raise ValueError('Both GTG and G cannot be None')
        
        if self._GTd is None and self.d is None:
            raise ValueError('Both GTd and d cannot be None')
        
        self.reg = reg
        self._LTL = None
        
        self._c_factor = None
        self._c_valid = None
        self._Cmpost = None
        self._Rm = None
        self.m = None
        
    @property
    def GT(self):
        if self._GT is None:
            if self.w is None:
                self._GT = self.G.T
            elif len(self.w.shape) == 1:
                self._GT = self.G.T.dot(np.diag(self.w))
            else:
                self._GT = self.G.T.dot(self.w)
        return self._GT
                
    @property
    def GTd(self):
        if self._GTd is None:
            self._GTd = self.GT.dot(self.d)
        return self._GTd

    @property
    def GTG(self):
        if self._GTG is None:
            self._GTG = self.GT.dot(self.G)
        return self._GTG
    
    @property
    def GTG_scale(self):
        if self._GTG_scale is None:
            self._GTG_scale = np.median(np.diag(self.GTG))
        return self._GTG_scale

    @property
    def LTL(self):
        if self._LTL is None:
            self._LTL = 0
            if self.reg is not None:
                for regi in self.reg:
                    if regi.scale:
                        self._LTL += regi.lreg * regi.LTL / regi.LTL_scale * self.GTG_scale
                    else:
                        self._LTL += regi.lreg * regi.LTL
        return self._LTL
            
    @property
    def Cmpost(self):
        if self._Cmpost is None:
            if gpu_avail and self.use_gpu:
                self._Cmpost = cp.asnumpy(cp.linalg.solve(cp.array(self.GTG), cp.array(np.eye(self.GTG.shape[0]))))
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.Device().synchronize()
                gc.collect()            
            elif self.c_valid:
                inv_L = solve_triangular(self.c_factor[0], np.eye(self.c_factor[0].shape[0]), lower=self.c_factor[1])
                self._Cmpost = inv_L.T @ inv_L
            else:
                self._Cmpost = lstsq(self.GTG + self.LTL, np.eye(self.GTG.shape[0]), **self.kwargs)[0]                
        return self._Cmpost
    
    @property
    def Rm(self):
        if self._Rm is None:
            self._Rm = self.Cmpost.dot(self.GTG)
        return self._Rm
    
    def get_c_factor(self):
        try:
            self._c_factor = cho_factor(self.GTG + self.LTL, overwrite_a=False, check_finite=False, lower=True)
            self._c_valid = True
        except:
            self._c_valid = False
    
    @property
    def c_valid(self):
        if self._c_valid is None:
            self.get_c_factor()
        return self._c_valid
    
    @property
    def c_factor(self):
        if self._c_factor is None:
            self.get_c_factor()
        return self._c_factor
    
    def solve_inverse_problem(self, posterior=False, **kwargs):
        self.use_gpu = kwargs.pop('use_gpu', self.use_gpu)        
        
        if posterior:
            self.m = self.Cmpost.dot(self.GTd)
        elif self.c_valid:
            self.m = cho_solve(self.c_factor, self.GTd, check_finite=False)
        else:
            self.m = lstsq(self.GTG + self.LTL, self.GTd, **kwargs)[0]

                

