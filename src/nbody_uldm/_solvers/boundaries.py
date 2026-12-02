"""Real-harmonic finite-k matching with a continuous static normalization.
All radii in this module are x=r/scale, kappa=k*scale.
"""
import math
import numpy as np
from scipy.special import spherical_jn, gammaln


def regular(l, kappa, x):
    """J=(2l+1)!! j_l(kappa*x)/kappa**l and dJ/dx.
    Small-argument power series avoids division by tiny powers of kappa.
    No logarithmic derivative or division by j_l is used.
    """
    x=np.asarray(x,dtype=float); z=kappa*x
    if kappa == 0:
        return x**l, np.zeros_like(x) if l==0 else l*x**(l-1)
    out=np.empty_like(x); der=np.empty_like(x); small=np.abs(z)<0.7
    if np.any(small):
        xs=x[small]; zs=z[small]; term=np.ones_like(xs); total=term.copy()
        weighted=np.zeros_like(xs)
        for n in range(1,30):
            term*= -zs**2/(2*n*(2*l+2*n+1)); total+=term; weighted+=2*n*term
            if np.max(abs(term),initial=0)<2e-17:break
        out[small]=xs**l*total
        der[small]=np.divide(xs**l*(l*total+weighted),xs,out=np.zeros_like(xs),where=xs!=0)
        if l==1:der[small]=np.where(xs==0,1.,der[small])
    if np.any(~small):
        pref=np.exp(gammaln(2*l+2)-l*math.log(2)-gammaln(l+1)-l*math.log(kappa))
        out[~small]=pref*spherical_jn(l,z[~small]); der[~small]=pref*kappa*spherical_jn(l,z[~small],derivative=True)
    return out,der


def outgoing_g_dtn(l, kappa, x):
    """d(x h_l)/dx / (x h_l), no overflowing Hankel functions.
    t_l=z h_(l+1)/h_l; t_0=1-i*z, t_l=2l+1-z²/t_(l-1).
    For real positive z there are no Hankel zeros; kappa=0 is exact.
    """
    z=kappa*x; t=1-1j*z
    for n in range(1,l+1):t=2*n+1-z*z/t
    return (l+1-t)/x


def outgoing_ratio(l,kappa,x,X):
    """h_l(kappa*x)/h_l(kappa*X), stable at kappa=0.
    Evaluate z^l times the finite Hankel polynomial with constant term one.
    """
    coeff=[1.+0j]
    for j in range(1,l+1):
        n=l-j+1; coeff.append(coeff[-1]*(-2j*n)/((l+n)*j))
    z=kappa*np.asarray(x); Z=kappa*X
    return (X/np.asarray(x))**(l+1)*np.exp(1j*(z-Z))*np.polynomial.polynomial.polyval(z,coeff)/np.polynomial.polynomial.polyval(Z,coeff)
