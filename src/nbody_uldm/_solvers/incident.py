import math
import numpy as np
from scipy.special import factorial2
from .harmonics import harmonics

def plane_wave(indices,k,*,scale_m=1.,direction=(0.,0.,1.),origin=(0.,0.,0.)):
    """Coefficients of full plane wave exp(i k direction dot physical_xyz).
    Local coordinates are physical_xyz-origin. Return normalized J amplitudes.
    """
    direction=np.asarray(direction,dtype=float);origin=np.asarray(origin,dtype=float)
    if direction.shape!=(3,) or origin.shape!=(3,) or not np.isfinite(direction).all() or not np.isfinite(origin).all() or np.linalg.norm(direction)==0:raise ValueError('finite origin and nonzero direction required')
    if not math.isfinite(k) or k<0 or not math.isfinite(scale_m) or scale_m<=0:raise ValueError('k>=0 and scale>0 required')
    direction=direction/np.linalg.norm(direction)
    ell=np.array([l for l,m in indices]);Y=harmonics(np.array(direction[2]),np.array(math.atan2(direction[1],direction[0])),indices)
    return (4*math.pi*(1j)**ell*Y*(k*scale_m)**ell/factorial2(2*ell+1)*np.exp(1j*k*np.dot(direction,origin)))[:,None]
