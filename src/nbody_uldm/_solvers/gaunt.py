"""Precomputed sparse real Gaunt map; exact integer Racah sums, no SymPy loops.
R_lm=sum_p C_lm,p Y_lp. Complex Gaunt uses both standard Wigner3j factors.
Every conversion phase is explicit; all m and asymmetric density are supported.
"""
import json
import math
import time
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix,save_npz,load_npz
from . import harmonics
from .cache_identity import SCHEMA, digest, sha
@lru_cache(None)
def fac(n):return math.factorial(n)
@lru_cache(None)
def wigner3j(a,b,c,m,n,p):
    if m+n+p or abs(m)>a or abs(n)>b or abs(p)>c or c<abs(a-b) or c>a+b:return 0.
    if m==n==p==0:
        if (a+b+c)%2:return 0.
        t=(a+b+c)//2
        return (-1 if t%2 else 1)*(fac(t)/(fac(t-a)*fac(t-b)*fac(t-c)))*math.sqrt(float(Fraction(fac(2*t-2*a)*fac(2*t-2*b)*fac(2*t-2*c),fac(2*t+1))))
    lo=max(0,b-c-m,a+n-c);hi=min(a+b-c,a-m,b+n)
    if hi<lo:return 0.
    summation=sum((Fraction(-1 if k%2 else 1,fac(k)*fac(a+b-c-k)*fac(a-m-k)*fac(b+n-k)*fac(c-b+m+k)*fac(c-a-n+k)) for k in range(lo,hi+1)),Fraction(0))
    pref=Fraction(fac(a+b-c)*fac(a-b+c)*fac(-a+b+c),fac(a+b+c+1))
    pref*=fac(a+m)*fac(a-m)*fac(b+n)*fac(b-n)*fac(c+p)*fac(c-p)
    return (-1 if (a-b-p)%2 else 1)*math.sqrt(float(pref))*float(summation)
def expansion(l,m):
    if m==0:return ((0,1.+0j),)
    k=abs(m);s=-1 if k%2 else 1;v=1/math.sqrt(2)
    return ((k,-1j*v),(-k,1j*s*v)) if m<0 else ((k,v+0j),(-k,s*v+0j))
@lru_cache(None)
def real_gaunt(a,b,c):
    l,m=a;ll,n=b;k,p=c
    if (l+ll+k)%2 or k<abs(l-ll) or k>l+ll or ((m<0)+(n<0)+(p<0))%2:return 0.
    factor=math.sqrt((2*l+1)*(2*ll+1)*(2*k+1)/(4*math.pi))*wigner3j(l,ll,k,0,0,0)
    if not factor:return 0.
    total=0j
    for mm,ca in expansion(l,m):
        for nn,cb in expansion(ll,n):
            for pp,cc in expansion(k,p):
                if mm+nn+pp==0:total+=ca*cb*cc*wigner3j(l,ll,k,mm,nn,pp)
    if abs(total.imag)>1e-13:raise ArithmeticError('Real Gaunt conversion has imaginary remainder')
    return factor*total.real
class GauntTable:
    def __init__(self,field_indices,density_indices,cache_dir):
        start=time.perf_counter();self.field_indices=tuple(tuple(map(int,p)) for p in field_indices);self.density_indices=tuple(tuple(map(int,p)) for p in density_indices)
        identity = dict(
            schema=SCHEMA,
            kind="real-gaunt",
            field_indices=self.field_indices,
            density_indices=self.density_indices,
            implementation=sha(__file__),
            basis_version="sqrt2-Re-Im-CS-v1",
            basis_sha256=sha(Path(harmonics.__file__)),
        )
        self.key=digest(identity);path=cache_dir/('gaunt_'+self.key);self.cache_hit=path.exists()
        if self.cache_hit:
            meta=json.loads((path/'metadata.json').read_text())
            if meta['identity']!=json.loads(json.dumps(identity)) or meta['table_sha256']!=sha(path/'table.npz') or meta['pairs_sha256']!=sha(path/'pairs.npy'):raise RuntimeError('Stale/corrupt Gaunt cache rejected')
            self.table=load_npz(path/'table.npz').tocsr();self.pairs=np.load(path/'pairs.npy',allow_pickle=False)
        else:
            if not cache_dir.is_dir():cache_dir.mkdir(parents=True)
            pairs=[];rows=[];cols=[];values=[];where={tuple(v):i for i,v in enumerate(self.density_indices)}
            for i,a in enumerate(self.field_indices):
                for j in range(i,len(self.field_indices)):
                    b=self.field_indices[j];candidates=[]
                    for k in range(abs(a[0]-b[0]),a[0]+b[0]+1,2):
                        for q in sorted({abs(abs(a[1])-abs(b[1])),abs(a[1])+abs(b[1])}):
                            for mm in ((0,) if q==0 else (-q,q)):
                                c=(k,mm)
                                if q<=k and c in where:
                                    value=real_gaunt(a,b,c)
                                    if value:candidates.append((where[c],value))
                    if candidates:
                        row=len(pairs);pairs.append((i,j))
                        for col,val in candidates:rows.append(row);cols.append(col);values.append(val)
            self.pairs=np.asarray(pairs,dtype=np.int32);self.table=coo_matrix((values,(rows,cols)),shape=(len(pairs),len(self.density_indices))).tocsr()
            path.mkdir();save_npz(path/'table.npz',self.table);np.save(path/'pairs.npy',self.pairs)
            meta=dict(identity=identity,table_sha256=sha(path/'table.npz'),pairs_sha256=sha(path/'pairs.npy'));(path/'metadata.json').write_text(json.dumps(meta,indent=2))
        self.elapsed_s=time.perf_counter()-start;self.nnz=self.table.nnz
    def apply(self,density):return self.table@np.asarray(density)
