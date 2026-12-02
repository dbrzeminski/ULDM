"""Surface-normalized partial-wave response of a homogeneous unit sphere."""
import numpy as np
from scipy.special import ive, spherical_jn, spherical_yn


def hankel(l,x,derivative=False):
    return spherical_jn(l,x,derivative)+1j*spherical_yn(l,x,derivative)


def log_slopes(k,s,L):
    l=np.arange(L+1)
    regular=k*spherical_jn(l,k,True)/spherical_jn(l,k)
    outgoing=k*hankel(l,k,True)/hankel(l,k)
    if s==np.inf:return regular,outgoing,None
    if not np.isfinite(s) or not 0<=s<=10000:raise ValueError('invalid screening')
    if s>k:
        p=np.sqrt(s*s-k*k);inside=l+p*ive(l+1.5,p)/ive(l+.5,p)
    elif s<k:
        q=np.sqrt(k*k-s*s);inside=q*spherical_jn(l,q,True)/spherical_jn(l,q)
    else:inside=l.astype(float)
    return regular,outgoing,inside


def response(k,s,L):
    reg,out,inside=log_slopes(k,s,L)
    if inside is None:return -np.ones(L+1,dtype=complex),np.zeros(L+1,dtype=complex)
    return (reg-inside)/(inside-out),(reg-out)/(inside-out)
