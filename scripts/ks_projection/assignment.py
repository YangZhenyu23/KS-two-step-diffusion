"""Uniform equal-mass transport certificate using sparse assignment and exact geometric pricing.

No entropy penalty. Any candidate permutation and column potentials imply upper
and lower bounds. The lower bound uses one exact nearest-neighbor query per row
in one extra dimension to minimize c_ij-v_j over ALL columns. Solves, bounds
and termination are numerical (IEEE double), not interval arithmetic.
"""
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.optimize import linear_sum_assignment


def sq(z):
    return np.einsum("ij,ij->i",z,z)


def dual_bound(x,y,v):
    # ||(x_i,0)-(y_j,sqrt(M-v_j))||^2 = c_ij + M - v_j
    shift = v.max()
    tree = cKDTree(np.column_stack([y,np.sqrt(np.maximum(shift-v,0.))]))
    a,j = tree.query(np.column_stack([x,np.zeros(len(x))]),eps=0.,k=1,p=2,workers=1)
    u = sq(x-y[j])-v[j]
    assert np.max(abs(u+shift-a*a))<1e-10*max(1,float(a.max()**2))
    return u,j


def verify(x,y,perm,v):
    n = len(x)
    assert x.shape==y.shape and len(perm)==len(v)==n
    assert np.array_equal(np.sort(perm),np.arange(n)) and np.isfinite(v).all()
    costs = sq(x-y[perm])
    upper = costs.mean()
    u,j = dual_bound(x,y,v)
    lower = u.mean()+v.mean()
    defect = costs-v[perm]-u
    assert defect.min()>=-1.e-11 and lower<=upper+1.e-12
    return dict(w2=float(np.sqrt(upper)),lower=float(np.sqrt(max(0.,lower))),
                gap=float(max(0.,upper-lower)),max_defect=float(max(0.,defect.max())),
                moved=int(np.count_nonzero(perm!=np.arange(n)))),j,defect


def dual_sparse(n,i,j,values,perm,assigned,rounds):
    # Tight matched arcs. Column-price constraints form a shortest-path
    # system with no negative cycles for an optimal restricted assignment.
    v = np.empty(n)
    v[perm] = .5*assigned
    q = j!=perm[i]
    a,b,delta = perm[i[q]],j[q],values[q]-assigned[i[q]]
    for it in range(rounds):
        p = v[a]+delta
        improve = p<v[b]-2.e-16
        if not improve.any():
            return v,it
        np.minimum.at(v,b[improve],p[improve])
    raise ArithmeticError(("dual iterations",it+1,improve.sum(),float((v[b]-p).max())))


def match(x,y,neighbors=4,max_rounds=40,absolute=1.e-15,local=2.e-13,debug=False):
    start = time.perf_counter()
    x,y = np.ascontiguousarray(x,dtype=float),np.ascontiguousarray(y,dtype=float)
    assert x.shape==y.shape and x.ndim==2 and np.isfinite(x).all() and np.isfinite(y).all()
    n = len(x)
    ix = np.arange(n,dtype=np.int64)
    diag = sq(x-y)
    perm = ix.copy()
    v = .5*diag
    arcs = ix*(n+1)
    iterations = 0
    for step in range(max_rounds):
        cert,j,defect = verify(x,y,perm,v)
        if debug:
            print(step,len(arcs),cert["gap"],cert["max_defect"],cert["moved"],
                  int((defect>absolute).sum()),round(time.perf_counter()-start,3),flush=True)
        if cert["gap"]<=absolute and cert["max_defect"]<=local:
            cert.update(n=n,path=float(np.sqrt(diag.mean())),rounds=step,edges=len(arcs),
                        dual_steps=iterations,seconds=time.perf_counter()-start)
            assert cert["w2"]<=cert["path"]+1e-11
            return cert,perm,v
        bad = ix[defect>min(1.e-16,absolute*.1)]
        cols = j[bad]
        inverse = np.empty(n,dtype=np.int64)
        inverse[perm]=ix
        # Include the violated edge and its reverse in current matching coordinates.
        additions = [bad*n+cols,inverse[cols]*n+perm[bad]]
        if neighbors and (step==0 or step%4==3):
            k = min(n,neighbors*(1+step//3))
            ids = np.unique(np.r_[bad,inverse[cols]])
            near = cKDTree(y).query(x[ids],k=k,eps=0.,workers=1)[1].reshape(-1,k)
            additions.append((ids[:,None]*n+near).ravel())
            rev = cKDTree(x).query(y[perm[ids]],k=k,eps=0.,workers=1)[1].reshape(-1,k)
            additions.append((rev*n+perm[ids,None]).ravel())
        arcs = np.unique(np.concatenate([arcs]+additions))
        a,b = arcs//n,arcs%n
        values = sq(x[a]-y[b])
        # Pure diagonal components can be omitted from the assignment solve.
        ids = np.unique(np.r_[a[a!=b],b[a!=b]])
        other = np.full(n,-1,dtype=np.int64)
        other[ids] = np.arange(len(ids))
        mask = other[a]>=0
        H = csr_matrix((values[mask]+1.e-18,(other[a[mask]],other[b[mask]])),
                       shape=(len(ids),len(ids)))
        rows,cols = min_weight_full_bipartite_matching(H)
        perm = ix.copy()
        perm[ids[rows]]=ids[cols]
        assigned = sq(x-y[perm])
        v,it = dual_sparse(n,a,b,values,perm,assigned,max(4096,n))
        iterations += it
    raise ArithmeticError(("pricing",cert))


def check():
    from .physics import OUT,write,sha,log
    rows = []
    rng = np.random.default_rng(8065329)
    for d in [2,3]:
        for n in [3,64,257,1000,3000]:
            for sigma in [0.,.001,.04,.25,1.]:
                x = rng.normal(size=(n,d))
                y = x+sigma*rng.normal(size=(n,d))
                if sigma==.25:
                    x[1]=x[0]
                    y[1]=y[0]
                if sigma==1.:
                    y = rng.permutation(x)+.25*y
                cert,perm,v = match(x,y,neighbors=8,max_rounds=128)
                C = cdist(x,y,"sqeuclidean")
                r,c = linear_sum_assignment(C)
                direct = np.sqrt(C[r,c].mean())
                err = abs(direct-cert["w2"])
                lower,j = dual_bound(x,y,v)
                price_err = abs((C-v[None,:]).min(1)-lower).max()
                assert err<1.e-11 and price_err<1.e-11
                rows.append(dict(d=d,sigma=sigma,direct=direct,error=err,dual_error=price_err,**cert))
            log("MATCH TEST",d,n,max(t["rounds"] for t in rows),max(t["error"] for t in rows))
    write(OUT/"assignment_checks.json",dict(code=sha(Path(__file__)),rows=rows))
    log("MATCH TESTS DONE",len(rows))


if __name__=="__main__":
    check()
