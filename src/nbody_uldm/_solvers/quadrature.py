import math
from functools import lru_cache
import numpy as np
@lru_cache(maxsize=64)
def angular_rule(order,azimuth=None):
    azimuth=azimuth or 2*order+1;mu,w=np.polynomial.legendre.leggauss(order)
    phi=np.arange(azimuth)*2*math.pi/azimuth;mm,pp=np.meshgrid(mu,phi,indexing='ij')
    st=np.sqrt(1-mm*mm)
    normals=np.stack((st*np.cos(pp),st*np.sin(pp),mm),axis=-1).reshape(-1,3)
    weights=np.repeat(w,azimuth)*2*math.pi/azimuth
    normals.setflags(write=False);weights.setflags(write=False)
    return normals,weights
