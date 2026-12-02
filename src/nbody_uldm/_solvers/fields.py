"""Chunked analytic Cartesian gradients of retained real harmonics.
Only exact polar-axis points use a symmetric fourth-order fallback.
"""
import math
import numpy as np
from scipy.special import lpmv,gammaln

def angular_derivatives(mu,phi,idx):
    columns=[];dmu=[];dphi=[]
    for l,m in idx:
        q=abs(m);norm=math.sqrt((2*l+1)/(4*math.pi)*math.exp(gammaln(l-q+1)-gammaln(l+q+1))*(2 if m else 1))
        P=lpmv(q,l,mu);prev=lpmv(q,l-1,mu) if l>q else np.zeros_like(mu)
        dp=(l*mu*P-(l+q)*prev)/(mu*mu-1)
        trig=np.sin(q*phi) if m<0 else np.cos(m*phi)
        dt=q*np.cos(q*phi) if m<0 else -m*np.sin(m*phi)
        columns.append(norm*P*trig);dmu.append(norm*dp*trig);dphi.append(norm*P*dt)
    return np.stack(columns,-1),np.stack(dmu,-1),np.stack(dphi,-1)

def field_gradient(solution,xyz,chunk=128):
    xyz=np.asarray(xyz,dtype=float);shape=xyz.shape[:-1];flat=xyz.reshape(-1,3);nrhs=solution.coefficients.shape[-1]
    values=np.empty((len(flat),nrhs),complex);gradient=np.empty((len(flat),3,nrhs),complex)
    for begin in range(0,len(flat),chunk):
        p=flat[begin:begin+chunk];r=np.linalg.norm(p,axis=1);sin=np.divide(np.hypot(p[:,0],p[:,1]),r,out=np.zeros_like(r),where=r>0)
        safe=(r>0)&(sin>1e-8);ii=np.flatnonzero(safe)
        if len(ii):
            q=p[ii];rr=r[ii];st=sin[ii];mu=q[:,2]/rr;phi=np.arctan2(q[:,1],q[:,0]);co=np.cos(phi);si=np.sin(phi)
            Y,Ymu,Yphi=angular_derivatives(mu,phi,solution.indices);f,df=solution.harmonics(rr)
            u=np.einsum('nmv,nm->nv',f,Y);ur=np.einsum('nmv,nm->nv',df,Y)
            ut=-st[:,None]*np.einsum('nmv,nm->nv',f,Ymu)/rr[:,None]
            up=np.einsum('nmv,nm->nv',f,Yphi)/(rr*st)[:,None]
            nr=q/rr[:,None];nt=np.stack((mu*co,mu*si,-st),axis=1);np_=np.stack((-si,co,np.zeros_like(si)),axis=1)
            values[begin+ii]=u;gradient[begin+ii]=nr[:,:,None]*ur[:,None,:]+nt[:,:,None]*ut[:,None,:]+np_[:,:,None]*up[:,None,:]
        for j in np.flatnonzero(~safe):
            values[begin+j]=solution.fields_xyz(p[j]);h=2e-5*solution.scale_m
            for a in range(3):
                delta=np.eye(3)[a]*h
                gradient[begin+j,a]=(-solution.fields_xyz(p[j]+2*delta)+8*solution.fields_xyz(p[j]+delta)-8*solution.fields_xyz(p[j]-delta)+solution.fields_xyz(p[j]-2*delta))/(12*h)
    return values.reshape(shape+(nrhs,)),gradient.reshape(shape+(3,nrhs,))

def field_values(solution,xyz,chunk=128):
    xyz=np.asarray(xyz);flat=xyz.reshape(-1,3)
    out=np.empty((len(flat),solution.coefficients.shape[-1]),complex)
    for j in range(0,len(flat),chunk):out[j:j+chunk]=solution.fields_xyz(flat[j:j+chunk])
    return out.reshape(xyz.shape[:-1]+(out.shape[-1],))
