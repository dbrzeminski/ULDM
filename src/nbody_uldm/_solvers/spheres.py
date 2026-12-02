"""Collinear homogeneous spheres, full incident direction and all m sectors.

Positive m are solved; negative m follow reflection for incidence in xz plane.
Coherent adjacent-m products are retained in transverse force. Normalized
complex Y_lm, Condon-Shortley convention. Every public force is F/A_RMS^2.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.special import lpmv,gammaln,spherical_jn
from scipy.linalg import lu_factor,lu_solve
from numpy.polynomial.legendre import leggauss
from .sphere_response import hankel, log_slopes, response


def harmonics(L,m,mu,derivative=False):
    mu=np.asarray(mu);ell=np.arange(m,L+1)
    norm=np.sqrt((2*ell+1)/(4*math.pi)*np.exp(gammaln(ell-m+1)-gammaln(ell+m+1)))
    P=np.array([lpmv(m,int(l),mu) for l in ell]).T
    if not derivative:return P*norm
    prev=np.array([lpmv(m,int(l)-1,mu) if l>m else np.zeros_like(mu) for l in ell]).T
    return (ell*mu[...,None]*P-(ell+m)*prev)/(mu[...,None]**2-1)*norm


@lru_cache(maxsize=512)
def translation(k,D,L,m,order=96):
    if D<0:
        ell=np.arange(m,L+1)
        return (-1.)**(ell[:,None]+ell[None,:])*translation(k,-D,L,m,order)
    mu,w=leggauss(order);r=np.sqrt(D*D+1+2*D*mu);ms=(D+mu)/r
    Y=harmonics(L,m,mu)
    source=harmonics(L,m,ms)*np.array([hankel(l,k*r)/hankel(l,k) for l in range(m,L+1)]).T
    return 2*math.pi*(Y.T@(w[:,None]*source))


@dataclass
class Operator:
    centres: np.ndarray
    k: float
    s: float
    L: int
    max_m: int
    t: np.ndarray
    h: np.ndarray
    factors: list
    translations: list

    def solve(self,mu):
        mu=np.atleast_1d(mu).astype(float)
        if np.any(abs(mu)>1):raise ValueError('incident cosine outside [-1,1]')
        if self.max_m<self.L and np.any(abs(mu)<1):
            raise ValueError('oblique incidence requires every m sector through L')
        a=[];b=[];c=[];N=len(self.centres)
        phase=np.exp(1j*self.k*self.centres[:,None]*mu[None,:])
        for m in range(self.max_m+1):
            ell=np.arange(m,self.L+1);n=len(ell)
            inc=4*math.pi*(1j**ell*spherical_jn(ell,self.k))[:,None]*harmonics(self.L,m,mu).T
            inc=phase[:,None,:]*inc[None,:,:]
            rhs=self.t[None,m:,None]*inc
            scattered=lu_solve(self.factors[m],rhs.reshape(N*n,-1)).reshape(N,n,-1)
            regular=inc.copy()
            for i in range(N):
                for j in range(N):
                    if i!=j:regular[i]+=self.translations[m][i,j]@scattered[j]
            a.append(regular);b.append(scattered);c.append(self.h[None,m:,None]*regular)
        return Solution(self,mu,a,b,c)


def prepare(centres,k,s,L=12,max_m=None,order=96):
    centres=np.asarray(centres,dtype=float)
    if centres.ndim!=1 or not 1<=len(centres)<=3 or not np.isfinite(centres).all():raise ValueError('one to three collinear centres')
    if len(centres)>1 and np.min(np.diff(centres))<=2:raise ValueError('sorted disjoint unit spheres required')
    if not 1e-6<=k<=.8 or not 0<=L<=32:raise ValueError('bounded K and L required')
    max_m=L if max_m is None else max_m
    if not 0<=max_m<=L:raise ValueError('invalid m cutoff')
    t,h=response(k,s,L);factors=[];translations=[];N=len(centres)
    for m in range(max_m+1):
        n=L-m+1;U=np.zeros((N,N,n,n),complex);matrix=np.eye(N*n,dtype=complex)
        for i in range(N):
            for j in range(N):
                if i!=j:
                    U[i,j]=translation(k,float(centres[i]-centres[j]),L,m,order)
                    matrix[i*n:(i+1)*n,j*n:(j+1)*n]=-t[m:,None]*U[i,j]
        factors.append(lu_factor(matrix));translations.append(U)
    return Operator(centres,k,s,L,max_m,t,h,factors,translations)


@dataclass
class Solution:
    op: Operator
    mu: np.ndarray
    a: list
    b: list
    c: list

    def profiles(self,cosine,normal=False):
        # Returns body, polar node, signed m, incident direction.
        op=self.op;M=op.max_m
        values=np.zeros((len(op.centres),len(cosine),2*M+1,len(self.mu)),complex)
        if normal:reg,out,_=log_slopes(op.k,op.s,op.L)
        for m in range(M+1):
            coeff=reg[None,m:,None]*self.a[m]+out[None,m:,None]*self.b[m] if normal else self.c[m]
            profile=np.einsum('ql,ilv->iqv',harmonics(op.L,m,cosine),coeff)
            values[:,:,M+m,:]=profile
            if m:values[:,:,M-m,:]=profile
        return values

    def forces(self,order=96):
        mu,w=leggauss(order);normal=self.op.s==np.inf
        v=self.profiles(mu,normal)
        intensity=np.sum(abs(v)**2,axis=2)
        cosine=np.real(np.sum(v[:,:,:-1,:]*v[:,:,1:,:].conj(),axis=2))
        factor=-math.pi*(1 if normal else self.op.s**2)
        fz=factor*np.einsum('q,iqv->iv',w*mu,intensity)
        fx=factor*np.einsum('q,iqv->iv',w*np.sqrt(1-mu*mu),cosine)
        return np.stack((fx,np.zeros_like(fx),fz),axis=1)
