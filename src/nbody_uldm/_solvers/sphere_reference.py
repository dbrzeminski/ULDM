"""Independent one-sphere analytic matching, not the global radial solver.
Matches field and physical derivative via a 2x2 determinant; no log derivative
of the interior, so ordinary-Bessel zeros and q=0 are admitted.
"""
import math
import numpy as np
from scipy.special import spherical_jn, spherical_yn, spherical_in


def interior(l,k,V,r):
    r=np.asarray(r,dtype=float);q2=k*k-V
    if q2>0:
        q=math.sqrt(q2);return spherical_jn(l,q*r),q*spherical_jn(l,q*r,derivative=True)
    if q2<0:
        q=math.sqrt(-q2);return spherical_in(l,q*r),q*spherical_in(l,q*r,derivative=True)
    return r**l, np.zeros_like(r) if l==0 else l*r**(l-1)


def match(l,k,V,R):
    """j_l(kr)+t_l h_l(kr)=c_l D_l(r) at R with derivatives.
    h=j+i*y for exp(-i omega t). Determinant avoids D'/D.
    """
    D,Dp=interior(l,k,V,R)
    j=spherical_jn(l,k*R);jp=k*spherical_jn(l,k*R,derivative=True)
    h=j+1j*spherical_yn(l,k*R);hp=jp+1j*k*spherical_yn(l,k*R,derivative=True)
    t=(Dp*j-D*jp)/(D*hp-Dp*h)
    v=j+t*h;vp=jp+t*hp
    c=(D*v+Dp*vp)/(D*D+Dp*Dp)
    return t,c
