"""Fixed-design contrasts. Never resample particles, signs, rays or OT subsamples as paths."""
from functools import lru_cache
from collections import defaultdict
from itertools import product
import numpy as np


def mean(x):
    return float(np.mean(x))


def by(rows,cols):
    keys = cols.split() if isinstance(cols,str) else cols
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return dict(d)


def common(keys,values):
    return dict(zip(keys.split(),values))


@lru_cache(None)
def bootstrap(c,r,B=12000):
    """Within-cell bootstrap weights, shared between paired methods.
    If each cell has two paths and c <= 8, enumerate all 2^(2c)
    selections with replacement, including repetitions.
    """
    if r==2 and c<=8:
        ix = np.array(list(product(range(r),repeat=c*r)),dtype=int).reshape(-1,c,r)
    else:
        rng = np.random.default_rng(77004316+c*37+r*109)
        ix = rng.integers(r,size=(B,c,r))
    weights = np.stack([(ix==i).sum(2) for i in range(r)],2).reshape(len(ix),c*r)
    return weights.astype(float)/(c*r)


def stack(rows,metric,cell="cell",paired_reps=False):
    groups = by(rows,cell)
    vals,keys = [],[]
    for k in sorted(groups):
        sub = groups[k]
        reps = by(sub,"rep")
        order = sorted(reps)
        assert order==[(i,) for i in range(len(reps))]
        z = [mean([r[metric] for r in reps[i]]) for i in order]
        if paired_reps:
            assert len(z)%2==0
            z = np.array(z).reshape(-1,2).mean(1)
        vals.append(z)
        keys.append(k)
    x = np.array(vals,dtype=float)
    assert x.ndim==2 and np.isfinite(x).all()
    return x,keys


def arrays(a,b,ci=True):
    assert a.shape==b.shape and a.ndim==2
    c,r = a.shape
    d = b-a
    A,B = mean(a),mean(b)
    z = dict(cells=c,clusters_per_cell=r,total_clusters=c*r,candidate_mean=A,
             control_mean=B,benefit=B-A,relative=1.-A/B if B>0 else None,
             cell_wins=int((d.mean(1)>0.).sum()),cluster_wins=int((d>0.).sum()),
             cell_min_benefit=d.mean(1).min(),cell_max_benefit=d.mean(1).max())
    if c>1:
        z["cell_benefit_sd"] = d.mean(1).std(ddof=1)
        den = b.sum()-b.sum(1)
        if (den>0).all():
            loo = 1.-(a.sum()-a.sum(1))/den
            z.update(loo_relative_min=loo.min(),loo_relative_max=loo.max())
    if r>1:
        z["fixed_design_se"] = np.sqrt(np.sum(np.var(d,axis=1,ddof=1)/r))/c
    if ci and r>1:
        w = bootstrap(c,r)
        a1,b1 = w@a.ravel(),w@b.ravel()
        assert abs(mean(a1)-A)<np.std(a1)*.09+1e-12
        lo,hi = np.quantile(b1-a1,[.025,.975])
        z.update(boot_resamples=len(w),benefit_lo=lo,benefit_hi=hi)
        if (b1>0).all():
            q = np.quantile(1.-a1/b1,[.025,.975])
            z.update(relative_lo=q[0],relative_hi=q[1])
    return z


def contrast(candidate,control,metric,cell="cell",paired_reps=False,ci=True):
    a,keys = stack(candidate,metric,cell,paired_reps)
    b,keys2 = stack(control,metric,cell,paired_reps)
    assert keys==keys2
    return arrays(a,b,ci)


def check():
    a = np.array([[1.,2.],[2.,3.],[3.,4.]])
    b = np.array([[2.,3.],[3.,5.],[4.,6.]])
    s = arrays(a,b)
    assert s["boot_resamples"]==64 and s["cell_wins"]==3
    assert abs(s["fixed_design_se"]-np.sqrt(.5)/3)<1e-13
    assert abs(s["relative"]-(1-a.mean()/b.mean()))<1e-13
    r = [dict(cell=i,rep=j,a=float(j)) for i in range(3) for j in range(8)]
    z,k = stack(r,"a",paired_reps=True)
    np.testing.assert_array_equal(z,np.tile([.5,2.5,4.5,6.5],(3,1)))
    u = arrays(z,z)
    assert u["relative_lo"]==u["relative_hi"]==u["fixed_design_se"]==0.
    print("fixed-design checks passed")


if __name__=="__main__":
    check()
