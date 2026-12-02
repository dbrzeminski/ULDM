"""Independent analytic one-sphere transport: adjacent-wave vs angular integral."""
import math
import numpy as np
from scipy.special import eval_legendre
from .sphere_reference import match

def transport(k,V=4.,R=1.,L=16,order=64):
    ts=np.array([match(l,k,V,R)[0] for l in range(L+1)])
    # Append a zero tail coefficient so the highest retained term is included.
    diff=np.diff(np.r_[ts,0j]);sigma_sum=4*math.pi/k**2*np.sum((np.arange(L+1)+1)*abs(diff)**2)
    mu,w=np.polynomial.legendre.leggauss(order)
    amplitude=-1j/k*np.array([eval_legendre(l,mu) for l in range(L+1)]).T@((2*np.arange(L+1)+1)*ts)
    sigma_integral=2*math.pi*np.dot(w,(1-mu)*abs(amplitude)**2)
    a=R*(1-math.tanh(math.sqrt(V)*R)/(math.sqrt(V)*R)) if V else 0.
    return dict(force=k*k*sigma_sum,sigma_transport=sigma_sum,angular_sigma=sigma_integral,identity_abs_error=abs(sigma_sum-sigma_integral),static_leading_force=4*math.pi*k*k*a*a,unitarity_abs_error=float(np.max(abs(abs(1+2*ts)**2-1))))
