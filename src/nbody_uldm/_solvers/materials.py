"""Exact potential multipoles for disjoint finite positive spheres.
Reuses the v1 real Gaunt map; the PDE solver remains global coupled radial.
"""
from pathlib import Path
import hashlib
import math
import time
from dataclasses import dataclass
import numpy as np
from scipy.special import eval_legendre
from .gaunt import GauntTable
from .harmonics import harmonics, indices

@dataclass(frozen=True)
class Sphere:
    center: tuple
    radius: float=1.
    potential: float=4.
    def __post_init__(self):
        if len(self.center)!=3 or not np.isfinite(self.center).all() or not math.isfinite(self.radius) or self.radius<=0 or not math.isfinite(self.potential) or self.potential<0:raise ValueError('finite positive-radius nonnegative sphere required')
        object.__setattr__(self,'center',tuple(float(t) for t in self.center))


def multipoles(r,sphere,idx):
    dvec=np.array(sphere.center);d=float(np.linalg.norm(dvec));R=sphere.radius;V=sphere.potential
    out=np.zeros(len(idx))
    if r+d<=R:out[0]=math.sqrt(4*math.pi)*V;return out
    if not d or r>=d+R or r<=max(d-R,0.):return out
    c=(r*r+d*d-R*R)/(2*r*d)
    if c>=1:return out
    if c<=-1:out[0]=math.sqrt(4*math.pi)*V;return out
    Y=harmonics(np.array(dvec[2]/d),np.array(math.atan2(dvec[1],dvec[0])),idx)
    integrals={l:1-c if l==0 else (eval_legendre(l-1,c)-eval_legendre(l+1,c))/(2*l+1) for l,m in idx}
    return 2*math.pi*V*Y*np.array([integrals[l] for l,m in idx])


class SpheresMaterial:
    reflections=(False,False)
    def __init__(self,L,spheres,cache_dir):
        if not isinstance(L,int) or not 0<=L<=16:raise ValueError('bounded 0<=L<=16')
        self.field_cutoff=L;self.indices=indices(L);self.density_indices=indices(2*L)
        self.spheres=tuple(spheres)
        if not self.spheres:raise ValueError('nonempty material required')
        for s in spheres:
            if abs(np.linalg.norm(s.center)-s.radius)<1e-11*s.radius:raise ValueError('interface through origin unsupported')
        for i,s in enumerate(spheres):
            for t in spheres[:i]:
                if np.linalg.norm(np.array(s.center)-t.center)<=s.radius+t.radius:raise ValueError('disjoint finite spheres required')
        self.support_radius_m=max(np.linalg.norm(s.center)+s.radius for s in spheres)
        self.central_vacuum_radius_m=min(max(np.linalg.norm(s.center)-s.radius,0.) for s in spheres)
        self.transitions_m=np.array(sorted({v for s in spheres for v in (abs(np.linalg.norm(s.center)-s.radius),np.linalg.norm(s.center)+s.radius)}))
        # Exact axisymmetry conserves each real sine/cosine m channel. Keep
        # every field mode; this labels sparse factorization blocks only.
        if all(t.center[0]==0 and t.center[1]==0 for t in spheres):self.mode_sector_labels=np.array([m for l,m in self.indices])
        self.table=GauntTable(self.indices,self.density_indices,Path(cache_dir));self.lookup=None;self.node_hash=None
        self.stats=dict(geometry_builds=0,geometry_reuses=0,matrix_requests=0,geometry_build_s=0.)
    def project(self,r,body=None):
        selected=self.spheres if body is None else (self.spheres[body],)
        return sum((multipoles(r,s,self.density_indices) for s in selected),np.zeros(len(self.density_indices)))
    def unpack(self,packed):
        out=np.zeros((len(self.indices),)*2);i,j=self.table.pairs.T;out[i,j]=packed;out[j,i]=packed;return out
    def matrix_at(self,r,body=None,sphere=None):
        rho=self.project(r,body) if sphere is None else multipoles(r,sphere,self.density_indices)
        return self.unpack(self.table.apply(rho))
    def prepare(self,nodes):
        start=time.perf_counter();nodes=np.ascontiguousarray(nodes,dtype='<f8');key=hashlib.sha256(nodes.tobytes()).hexdigest()
        if key==self.node_hash and nodes.shape==self.node_shape:
            self.stats['geometry_reuses']+=1;return
        self.packed=np.array([self.table.apply(self.project(float(r))) for r in nodes.ravel()])
        self.lookup={np.float64(r).tobytes():i for i,r in enumerate(nodes.ravel())};self.node_hash=key;self.node_shape=nodes.shape
        self.stats['geometry_builds']+=1;self.stats['geometry_build_s']+=time.perf_counter()-start
        self.stats.update(exact_grid_sha256=key,exact_grid_shape=list(nodes.shape),gaunt_cache_hit=self.table.cache_hit)
    def matrix_per_d(self,r):
        if self.lookup is None:raise RuntimeError('prepare exact grid first')
        key=np.float64(r).tobytes()
        if key not in self.lookup:raise KeyError('exact grid radius mismatch')
        self.stats['matrix_requests']+=1;return self.unpack(self.packed[self.lookup[key]])
