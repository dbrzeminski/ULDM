"""Real orthonormal spherical harmonics with the Condon–Shortley phase."""
import math

import numpy as np
from scipy.special import gammaln, lpmv


def indices(L):return tuple((l,m) for l in range(L+1) for m in range(-l,l+1))


def polar(mu,idx):
    return np.stack([math.sqrt((2*l+1)/(4*math.pi)*math.exp(gammaln(l-abs(m)+1)-gammaln(l+abs(m)+1))*(2 if m else 1))*lpmv(abs(m),l,mu) for l,m in idx],axis=-1)


def harmonics(mu,phi,idx):
    p=polar(np.asarray(mu),idx)
    return p*np.stack([np.sin(abs(m)*phi) if m<0 else np.cos(m*phi) for _,m in idx],axis=-1)
