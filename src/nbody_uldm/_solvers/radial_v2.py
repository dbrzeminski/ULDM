"""Finite-k force campaign adaptation; preserved v1/static sources unchanged.
-g''+[l(l+1)/x²-kappa²]g+coupling_d*scale²*M_per_d*g=0, x=r/scale.
The material adapter protocol matches GauntAngular; no sphere multiple scattering.
"""
from __future__ import annotations
import math,time
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from .harmonics import harmonics as real_harmonics
from .boundaries import regular,outgoing_g_dtn,outgoing_ratio

@lru_cache(maxsize=16)
def chebyshev_rule(order):
    if isinstance(order,bool) or not isinstance(order,(int,np.integer)) or order<6:
        raise ValueError('order must be an integer >=6 (nodes per panel)')
    nodes=-np.cos(np.arange(order)*math.pi/(order-1))
    weights=(-1.)**np.arange(order);weights[[0,-1]]*=.5
    delta=nodes[:,None]-nodes[None,:]
    np.fill_diagonal(delta,1.)
    D=weights[None,:]/weights[:,None]/delta
    np.fill_diagonal(D,0.)
    np.fill_diagonal(D,-D.sum(axis=1))
    return nodes,weights,D,D@D



def panel_edges(angular,outer_radius_m,max_step_m=.04,inner_radius_m=0.):
    """Keep every physical tangency/corner; only numerical duplicate edges merge."""
    if not 0<=inner_radius_m<outer_radius_m or max_step_m<=0:
        raise ValueError('invalid radial panel parameters')
    mandatory=sorted({inner_radius_m,outer_radius_m,
                      *(float(t) for t in angular.transitions_m
                        if inner_radius_m<t<outer_radius_m)})
    result=[mandatory[0]]
    for left,right in zip(mandatory[:-1],mandatory[1:]):
        if right-left<1e-13*outer_radius_m:
            result[-1]=right
            continue
        n=max(1,int(math.ceil((right-left)/max_step_m)))
        result.extend(np.linspace(left,right,n+1)[1:])
    return np.array(result)


@dataclass
class RadialSolution:
    indices: tuple
    coupling_d: float
    scale_m: float
    k: float
    edges_m: np.ndarray
    order: int
    coefficients: np.ndarray  # panel,node,l,RHS: g=x*f
    incident_coefficients: np.ndarray
    diagnostics: dict

    def harmonics(self,r_m):
        """Return f_l and physical df_l/dr, shape radius.shape+(l,RHS)."""
        radii=np.asarray(r_m,dtype=float)
        if np.any(~np.isfinite(radii)) or np.any(radii<0):
            raise ValueError('finite nonnegative radius required')
        flat=radii.ravel();nm=len(self.indices);nrhs=self.coefficients.shape[-1]
        values=np.empty((flat.size,nm,nrhs),dtype=complex);derivatives=np.empty_like(values)
        nodes,weights,D,_=chebyshev_rule(self.order)
        ell=np.array([l for l,m in self.indices])
        inner,outer=self.edges_m[[0,-1]]
        for panel in range(len(self.edges_m)-1):
            mask=(flat>=self.edges_m[panel])&(flat<=self.edges_m[panel+1])
            if panel>0:mask&=flat>self.edges_m[panel]
            if not np.any(mask):continue
            rs=flat[mask];x=rs/self.scale_m
            width=(self.edges_m[panel+1]-self.edges_m[panel])/self.scale_m
            t=2*(rs-self.edges_m[panel])/(self.edges_m[panel+1]-self.edges_m[panel])-1
            delta=t[:,None]-nodes
            close=abs(delta)<4*np.finfo(float).eps
            safe=np.where(close,1.,delta)
            bary=weights/safe;bary/=bary.sum(axis=1)[:,None]
            for row in np.flatnonzero(close.any(axis=1)):
                bary[row]=0.;bary[row,np.argmax(close[row])]=1.
            g=np.einsum('ij,jlk->ilk',bary,self.coefficients[panel])
            gx=np.einsum('ij,jlk->ilk',bary,2/width*np.einsum('ij,jlk->ilk',D,self.coefficients[panel]))
            positive=x>0
            v=np.zeros_like(g);dv=np.zeros_like(g)
            v[positive]=g[positive]/x[positive,None,None]
            dv[positive]=(gx[positive]/x[positive,None,None]-g[positive]/x[positive,None,None]**2)/self.scale_m
            if np.any(~positive):
                # Smooth regular solution: f00=g00'(0), f10'=g10''(0)/2/scale.
                v[~positive,0]=gx[~positive,0]
                gxx=4/width**2*np.einsum('ij,jlk->ilk',D@D,self.coefficients[panel])
                for i,(l,m) in enumerate(self.indices):
                    if l==1:dv[~positive,i]=gxx[0,i]/(2*self.scale_m)
            values[mask]=v;derivatives[mask]=dv
        low=flat<inner
        kappa=self.k*self.scale_m
        if np.any(low):
            x=flat[low]/self.scale_m;xi=inner/self.scale_m
            _,_,DD,_=chebyshev_rule(self.order)
            width=(self.edges_m[1]-inner)/self.scale_m
            gx=2/width*np.einsum('j,jlk->lk',DD[0],self.coefficients[0])
            for i,l in enumerate(ell):
                Ji,Jpi=regular(l,kappa,xi); gi=xi*Ji; gpi=Ji+xi*Jpi
                amp=(gi*self.coefficients[0,0,i]+gpi*gx[i])/(gi**2+gpi**2)
                J,Jp=regular(l,kappa,x)
                values[low,i]=J[:,None]*amp;derivatives[low,i]=Jp[:,None]*amp/self.scale_m
        high=flat>outer
        if np.any(high):
            x=flat[high]/self.scale_m;X=outer/self.scale_m
            f_outer=self.coefficients[-1,-1]/X
            for i,l in enumerate(ell):
                J,Jp=regular(l,kappa,x);JX,_=regular(l,kappa,X)
                inc=J[:,None]*self.incident_coefficients[i]
                out=outgoing_ratio(l,kappa,x,X)[:,None]*(f_outer[i]-JX*self.incident_coefficients[i])
                values[high,i]=inc+out
                logf=outgoing_g_dtn(l,kappa,x)-1/x
                derivatives[high,i]=(Jp[:,None]*self.incident_coefficients[i]+logf[:,None]*out)/self.scale_m
        return (values.reshape(radii.shape+(nm,nrhs)),derivatives.reshape(radii.shape+(nm,nrhs)))

    def fields_xyz(self,xyz):
        xyz=np.asarray(xyz);r=np.linalg.norm(xyz,axis=-1)
        mu=np.divide(xyz[...,2],r,out=np.zeros_like(r),where=r>0)
        phi=np.arctan2(xyz[...,1],xyz[...,0])
        f,df=self.harmonics(r)
        Y=real_harmonics(mu,phi,self.indices)
        return np.einsum('...ik,...i->...k',f,Y)


def solve_radial(angular,coupling_d,*,k,scale_m=1.,order=14,max_step_m=.3,
                 inner_radius_m=0.,outer_radius_m=None,incident_coefficients=None):
    """Global finite-k radial solve; caller provides exact material interface.

    Explicit incident columns multiply normalized regular J_l. A positive inner
    radius is permitted only in declared exact central vacuum; the regular
    finite-k Bessel branch is matched without dividing by its zeros.
    With inner_radius_m=0, g_l(0)=0 excludes singular radial solutions.
    """
    start=time.perf_counter()
    if not math.isfinite(coupling_d) or coupling_d<0 or not math.isfinite(scale_m) or scale_m<=0:
        raise ValueError('nonnegative finite universal coupling and positive scale required')
    nm=len(angular.indices);ell=np.array([l for l,m in angular.indices]);mode=np.arange(nm)
    if outer_radius_m is None:outer_radius_m=angular.support_radius_m*1.02
    if outer_radius_m<=angular.support_radius_m:
        raise ValueError('outer sphere must lie strictly outside all matter')
    if inner_radius_m>0:
        limit=getattr(angular,'central_vacuum_radius_m',None)
        if limit is None or not inner_radius_m<limit:
            raise ValueError('inner radius must lie in declared exact central vacuum')
    if not math.isfinite(k) or k<0:raise ValueError('finite nonnegative k required')
    kappa=k*scale_m
    if incident_coefficients is None:raise ValueError('explicit normalized incident coefficients required')
    incident=np.asarray(incident_coefficients,dtype=complex)
    if incident.ndim!=2 or incident.shape[0]!=nm or not np.isfinite(incident).all():
        raise ValueError('incident coefficients must have shape (harmonics,RHS)')
    edges=panel_edges(angular,outer_radius_m,max_step_m,inner_radius_m)
    nodes,_,baseD,baseD2=chebyshev_rule(order)
    panels=len(edges)-1
    radii=(edges[:-1,None]+edges[1:,None])/2+(edges[1:]-edges[:-1])[:,None]*nodes/2
    geometry_start=time.perf_counter()
    if hasattr(angular,'prepare'):angular.prepare(radii[:,1:-1])
    geometry_prepare_s=time.perf_counter()-geometry_start
    x=radii/scale_m
    width=np.diff(edges)/scale_m
    D=2/width[:,None,None]*baseD
    D2=4/width[:,None,None]**2*baseD2
    # Unknowns: two endpoint g values plus interior deviations from their
    # affine interpolant. Its second derivative is EXACTLY zero algebraically,
    # avoiding cancellation of O(width^-2) constants in nanometre panels.
    T=np.eye(order);T[:,0]=(1-nodes)/2;T[:,-1]=(1+nodes)/2
    B1=D.copy();B1[:,:,0]=-1/width[:,None];B1[:,:,-1]=1/width[:,None]
    B2=D2.copy();B2[:,:,0]=0.;B2[:,:,-1]=0.
    n=panels*order*nm
    dof_limit=60000 if hasattr(angular,"mode_sector_labels") else 30000
    if n>dof_limit:raise MemoryError(f"bounded campaign admits at most {dof_limit} unknowns for this channel graph")
    row_parts=[];col_parts=[];value_parts=[]
    rhs=np.zeros((n,incident.shape[1]),dtype=complex)
    def add(rows,cols,values):
        rr,cc,vv=np.broadcast_arrays(rows,cols,values)
        keep=vv.ravel()!=0.
        if np.any(keep):
            row_parts.append(rr.ravel()[keep]);col_parts.append(cc.ravel()[keep]);value_parts.append(vv.ravel()[keep])
    # Material entries only at interior collocation nodes, never across density jumps.
    # Evaluate one angular matrix at a time: no radial-by-mode tensor.
    for p in range(panels):
        local=(p*order+np.arange(order))[:,None]*nm+mode[None,:]
        for j in range(1,order-1):
            rows=local[j]
            add(rows[:,None],local.T,-B2[p,j][None,:])
            add(rows[:,None],local.T,(ell*(ell+1)/x[p,j]**2-kappa**2)[:,None]*T[j][None,:])
            material=coupling_d*scale_m**2*angular.matrix_per_d(float(radii[p,j]))
            for node_index in np.flatnonzero(T[j]):
                add(rows[:,None],local[node_index][None,:],material*T[j,node_index])
        if p==0:
            if inner_radius_m==0:add(local[0],local[0],1.)
            else:
                J,Jp=np.array([regular(l,kappa,x[p,0]) for l in ell]).T
                coef=J/x[p,0]+Jp
                norm=np.maximum(abs(J),abs(coef))
                add(local[0,:,None],local.T,(J/norm)[:,None]*B1[p,0][None,:])
                add(local[0],local[0],-coef/norm)
        else:
            add(local[0],local[0],1.)
            add(local[0],((p-1)*order+order-1)*nm+mode,-1.)
        if p==panels-1:
            add(local[-1,:,None],local.T,B1[p,-1][None,:])
            X=x[p,-1]
            dt=np.array([outgoing_g_dtn(l,kappa,X) for l in ell])
            add(local[-1],local[-1],-dt)
            J,Jp=np.array([regular(l,kappa,X) for l in ell]).T
            rhs[local[-1]]=(J+X*Jp-X*dt*J)[:,None]*incident
        else:
            add(local[-1,:,None],local.T,B1[p,-1][None,:])
            following=((p+1)*order+np.arange(order))[:,None]*nm+mode
            add(local[-1,:,None],following.T,-B1[p+1,0][None,:])
    operator=coo_matrix((np.concatenate(value_parts),
                         (np.concatenate(row_parts),np.concatenate(col_parts))),shape=(n,n)).tocsr()
    del row_parts,col_parts,value_parts
    operator.eliminate_zeros()
    row_norm=np.asarray(abs(operator).max(axis=1).toarray()).ravel()
    operator=(diags(1/row_norm)@operator).tocsc();rhs/=row_norm[:,None]
    assemble_s=time.perf_counter()-start
    t=time.perf_counter()
    # Exact declared sector labels change factorization blocks only; every
    # harmonic remains. Verify the full assembled matrix has no cross-block
    # entries before accepting a sector declaration.
    declared=getattr(angular,'mode_sector_labels',None)
    groups=[]
    if declared is not None:
        declared=np.asarray(declared)
        if declared.shape!=(nm,):raise ValueError('sector label shape mismatch')
        for value in np.unique(declared):
            groups.append(np.flatnonzero(np.tile(declared==value,panels*order)))
        sector_kind='adapter-declared exact conserved real m'
    else:
        ry,rz=getattr(angular,'reflections',(False,False))
        labels=np.array([(int(m<0) if ry else 0, (l+abs(m))%2 if rz else 0) for l,m in angular.indices])
        for y in (0,1):
            for z in (0,1):
                keep=np.all(labels==[y,z],axis=1)
                rows=np.flatnonzero(np.tile(keep,panels*order))
                if len(rows):groups.append(rows)
        sector_kind='exact declared reflection sectors or general full solve'
    group_id=np.empty(n,int)
    for i,rows in enumerate(groups):group_id[rows]=i
    coo=operator.tocoo()
    if np.any(group_id[coo.row]!=group_id[coo.col]):
        raise ArithmeticError('Operator violates declared exact channel sectors')
    solved=np.zeros_like(rhs);factor_nnz=0;factorizations=0;lu_s=0.;rhs_s=0.
    for rows in groups:
        block=operator[rows][:,rows].tocsc();brhs=rhs[rows]
        if not np.any(brhs):continue
        lu_start=time.perf_counter();factor=splu(block,permc_spec='COLAMD');lu_s+=time.perf_counter()-lu_start;factorizations+=1
        factor_nnz+=factor.L.nnz+factor.U.nnz
        rhs_start=time.perf_counter();part=factor.solve(brhs);extended=block.astype(np.clongdouble)
        for _ in range(3):
            corr=np.asarray(brhs.astype(np.clongdouble)-extended@part.astype(np.clongdouble),dtype=complex)
            part+=factor.solve(corr)
        rhs_s+=time.perf_counter()-rhs_start
        solved[rows]=part
    refinement_steps=3
    factor_s=time.perf_counter()-t
    residual=operator@solved-rhs
    denom=abs(operator)@abs(solved)+abs(rhs)
    raw_backward=np.max(abs(residual)/np.maximum(denom,np.finfo(float).tiny),axis=0)
    # Mixed residual for bubble coordinates that are analytically zero.
    # The denominator floor is 1e-12 of the largest equation scale per RHS;
    # raw componentwise diagnostics are retained, not silently discarded.
    backward=np.max(abs(residual)/np.maximum(denom,1e-12*np.max(denom,axis=0)[None,:]),axis=0)
    relative=np.linalg.norm(residual,axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),np.finfo(float).tiny)
    if not np.isfinite(solved).all() or np.max(backward)>2e-10:
        
        worst=np.unravel_index(np.argmax(abs(residual)/np.maximum(denom,np.finfo(float).tiny)),residual.shape)
        raise ArithmeticError(f'radial solve failed finite/componentwise backward-error gate: backward={backward}, relative={relative}, worst={worst}, residual={residual[worst]}, denominator={denom[worst]}, solved={solved[worst]}')
    diag=dict(dofs=n,panels=panels,order=order,field_cutoff=angular.field_cutoff,mode_count=nm,operator_nnz=operator.nnz,
              factor_nnz=factor_nnz,assemble_s=assemble_s,factor_s=factor_s,
              lu_s=lu_s,rhs_s=rhs_s,geometry_prepare_s=geometry_prepare_s,assembly_excluding_geometry_s=assemble_s-geometry_prepare_s,
              elapsed_s=time.perf_counter()-start,mixed_backward_error=backward.tolist(),raw_componentwise_backward_error=raw_backward.tolist(),
              residual_floor_relative=1e-12,longdouble_mantissa_bits=np.finfo(np.longdouble).nmant,
              relative_residual=relative.tolist(),factorizations=factorizations,reflection_sectors=len(groups),incident_rhs=incident.shape[1],
              residual_refinement_steps=refinement_steps,channel_sector_kind=sector_kind,admission_dof_limit=dof_limit,
              inner_radius_m=inner_radius_m,outer_radius_m=outer_radius_m,
              k=k,kappa=kappa,geometry_stats=getattr(angular,'stats',{}).copy(),
              origin_condition='exact finite-k central vacuum regular continuation' if inner_radius_m else 'g_l(0)=0',
              exterior_condition='incident plus outgoing h_l(1), time exp(-i omega t)')
    return RadialSolution(tuple(angular.indices),float(coupling_d),float(scale_m),float(k),edges,order,
                          np.einsum('ij,pjmk->pimk',T,solved.reshape(panels,order,nm,-1)),incident,diag)

