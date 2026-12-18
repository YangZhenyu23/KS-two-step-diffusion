"""Conditional (one configuration) exact risks under uniform disjoint random blocks.

No fitting to test labels. Computations do not assume independent particles
within a block partition. Q has orthonormal columns for Euclidean norm.
"""
from pathlib import Path
import itertools
import sys
import time
import numpy as np
from .physics import OUT,read,sha,write,export,log,pair_numpy
from .fast import design_numpy

RISK = OUT/"conditional_v1"


def ortho(x,d):
    # Q packed per particle: shape N x 3 x r
    a,b = design_numpy(x,d)
    qa = np.linalg.qr(a,mode="reduced")[0]
    qb = np.linalg.qr(b.reshape(2*len(x),-1),mode="reduced")[0]
    h = qa.shape[1]
    q = np.zeros((len(x),3,2*h))
    q[:,0,:h] = qa
    q[:,1:,h:] = qb.reshape(len(x),2,h)
    assert np.max(abs(q.sum(0))) < 1e-7
    return q


def statistics(x,q,delta,kind,block=32):
    n,dim,r = q.shape
    assert n>3 and x.shape==(n,dim)
    mat = q.reshape(n*dim,r)
    np.testing.assert_allclose(mat.T@mat,np.eye(r),rtol=0,atol=2e-10)
    fsum = np.zeros_like(x)
    raw2 = 0.
    bsum = 0.
    rows = np.zeros((n,r))
    for i in range(0,n,block):
        j = min(i+block,n)
        u,v = np.nonzero(np.arange(i,j)[:,None]<np.arange(n)[None,:])
        u += i
        f = pair_numpy(x[u]-x[v],delta,kind)
        raw2 += 2*np.einsum("nd,nd->",f,f)
        for a in range(dim):
            fsum[:,a] += np.bincount(u,weights=f[:,a],minlength=n)
            fsum[:,a] -= np.bincount(v,weights=f[:,a],minlength=n)
        # sufficient statistics of edgewise weak force values
        z = np.zeros((len(u),r))
        for a in range(dim):
            z += (q[u,a]-q[v,a])*f[:,a,None]
        bsum += np.einsum("nr,nr->",z,z)
        # np.add.at handles repeated indices, use reshape sums to avoid materializing all edges
        lens = n-1-np.arange(i,j)
        m = np.count_nonzero(lens)
        if m:
            rows[i:i+m] += np.add.reduceat(z,np.r_[0,np.cumsum(lens[:m-1])],axis=0)
        if len(z):
            # accumulate contributions of incident edges at their larger endpoint
            for a in range(r):
                rows[:,a] += np.bincount(v,weights=z[:,a],minlength=n)
    f = fsum/n
    norm = np.sum(f*f)/n
    pf = mat.T@f.ravel()
    total = rows.sum(0)/2
    np.testing.assert_allclose(total,n*pf,rtol=1e-9,atol=1e-9)
    bias2 = np.mean((f-(mat@pf).reshape(n,dim))**2)*dim
    U = total/(n-1)
    potentials = (rows-U[None,:])/(n-2)
    removed = np.einsum("ij,ij->",potentials,rows)
    residual = max(0.,bsum-removed)
    assert 0<=residual<=bsum+1e-9
    return dict(n=n,rank=r,signal=norm,bias2=bias2,weak_edge2=bsum,
                centered_edge2=residual,
                row_var=raw2/(n*(n-1))-norm*(n/(n-1))**2)


def evaluate(stat,m):
    n = stat["n"]
    assert (2<=m<=n and n%m==0)
    p = (m-1)/(n-1)
    var = ((n-1)/n)**2*(n-m)/((m-1)*(n-2))*stat["row_var"]
    projected = (n-m)/(n-3)*stat["centered_edge2"]/(n**3*p)
    assert -1e-12<=projected<=var+1e-10
    signal = stat["signal"]
    a = signal/(signal+var)
    risk = projected+stat["bias2"]
    return dict(m=m,**stat,var=var,projected_var=projected,projected_risk=risk,
                scalar_oracle_scale=a,scalar_oracle_risk=a*var,
                risk_drop=var-risk,projected_better=bool(risk<var))


def partitions(indices,m):
    if not indices:
        yield ()
    else:
        for v in itertools.combinations(indices[1:],m-1):
            first = (indices[0],)+v
            rest = tuple(j for j in indices[1:] if j not in v)
            for p in partitions(rest,m):
                yield first+p


def exact_partitions(x,q,delta,kernel,m):
    n = len(x)
    K = pair_numpy(x[:,None,:]-x[None,:,:],delta,kernel)
    full = K.mean(1)
    B = np.asarray(list(partitions(tuple(range(n)),m)),dtype=np.int64)
    ix = B.reshape(len(B),n//m,m)
    forces = K[ix[:,:,:,None],ix[:,:,None,:]].sum(3).reshape(len(B),n,3)
    out = np.empty_like(forces)
    out[np.arange(len(B))[:,None],B] = forces*((n-1)/(n*(m-1)))
    mx = float(np.max(abs(out.mean(0)-full)))
    q = q.reshape(n*3,-1)
    err = (out-full).reshape(len(B),-1)
    raw_var = np.mean(np.sum(err**2,axis=1))/n
    vp = np.mean(np.sum((err@q)**2,axis=1))/n
    actual = np.mean(np.sum(((out.reshape(len(B),-1)@q)@q.T-full.ravel())**2,axis=1))/n
    return len(B),mx,raw_var,vp,actual


def verify():
    rng = np.random.default_rng(503177)
    rows = []
    for n in [4,6,8,9,10,12]:
        x = rng.standard_normal((n,3))
        # Arbitrary projections, including a noncentered subspace and the full space.
        for rank in (1,n,3*n):
            q = np.linalg.qr(rng.normal(size=(3*n,rank)))[0].reshape(n,3,rank)
            kind = "ks" if rank==n else "plummer"
            stat = statistics(x,q,.1,kind,block=3)
            for m in range(2,n+1):
                if n%m:
                    continue
                check = evaluate(stat,m)
                count,mx,rv,vp,risk = exact_partitions(x,q,.1,kind,m)
                error = [float(abs(a-check[b])) for a,b in
                         ((rv,"var"),(vp,"projected_var"),(risk,"projected_risk"))]
                assert max(error+[mx])<1e-9,(n,rank,m,error,mx)
                rows.append(dict(n=n,rank=rank,m=m,partitions=count,error=error,mean_error=mx))
    log("ENUMERATION",len(rows),sum(r["partitions"] for r in rows),
        max(max(r["error"]) for r in rows))
    write(RISK/"enumeration.json",dict(code=sha(Path(__file__)),rows=rows))


def cloud(n,seed,state):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n,3))
    x *= rng.random((n,1))**(1/3)/np.linalg.norm(x,axis=1,keepdims=True)
    if state=="shear":
        for _ in range(16):
            x[:,0] += 200*(.02/32)*np.exp(-x[:,1]**2-x[:,2]**2)
            x += np.sqrt(2*.02/32)*rng.normal(size=x.shape)
    return x


def sample_variance(x,q,m,delta,kernel,seed,reps):
    rng = np.random.default_rng(seed)
    n = len(x)
    mat = q.reshape(3*n,-1)
    full = pair_numpy(x[:,None]-x[None,:],delta,kernel).mean(1)
    proj = full.ravel()@mat
    estimates = []
    for j in range(0,reps,16):
        order = np.stack([rng.permutation(n) for _ in range(16)])
        y = x[order].reshape(16,n//m,m,3)
        h = pair_numpy(y[:,:,:,None,:]-y[:,:,None,:,:],delta,kernel)
        sampled = h.sum(3).reshape(16,n,3)*(n-1)/(n*(m-1))
        f = np.empty_like(sampled)
        f[np.arange(16)[:,None],order] = sampled
        vals = f.reshape(16,-1)@mat
        estimates.extend(np.sum((vals-proj)**2,axis=1)/n)
    return np.mean(estimates),np.std(estimates,ddof=1)/np.sqrt(len(estimates))


def run():
    RISK.mkdir(exist_ok=True,parents=True)
    plan = dict(version=1,code={s:sha(Path(__file__).with_name(s+".py")) for s in
                        ("physics","fast","risk")},sizes=[256,512,1024,2048],
                reps=8,degrees=[4,8],states=["initial","shear"],batches=[2,8,32,128],
                delta=[.2,.1,.05,.025,.0125],kernel="ks",
                goal="Exact conditional variance vs rank, cutoff, and N. Projection on current "
                     "state, fixed degree, independently simulated initial samples and free "
                     "shear states. Delta panel uses the same cloud at all values. "
                     "Reps for the variance formula check are independent random partitions.")
    if (RISK/"plan.json").exists():
        assert read(RISK/"plan.json")==plan
    else:
        write(RISK/"plan.json",plan)
    verify()
    ph = sha(RISK/"plan.json")
    allrows,checks = [],[]
    for j,(n,state,rep) in enumerate(itertools.product(plan["sizes"],plan["states"],range(plan["reps"]))):
        file = RISK/f"s{j:03d}.json"
        if not file.exists():
            start = time.perf_counter()
            x = cloud(n,45231242+j,state)
            rows,sim = [],[]
            for d in plan["degrees"]:
                q = ortho(x,d)
                for delta in (plan["delta"] if d==8 else [.1]):
                    stat = statistics(x,q,delta,plan["kernel"])
                    for m in plan["batches"]:
                        r = dict(state=state,rep=rep,degree=d,delta=delta,**evaluate(stat,m))
                        rows.append(r)
                        if rep==0 and n==512 and m==8 and delta in [.1,.025]:
                            estimate,se = sample_variance(x,q,m,delta,plan["kernel"],73451+j,2048)
                            sim.append(dict(state=state,n=n,d=d,delta=delta,m=m,analytic=r["projected_var"],
                                            empirical=estimate,se=se,z=(estimate-r["projected_var"])/se))
            write(file,dict(protocol=ph,rows=rows,checks=sim))
            log("CONDITIONAL",j,n,state,rep,round(time.perf_counter()-start,1))
        obj = read(file)
        assert obj["protocol"]==ph
        allrows.extend(obj["rows"])
        checks.extend(obj["checks"])
    paths = {name:export(RISK/name,rows) for name,rows in
             [("risk.csv",allrows),("check.csv",checks)]}
    write(RISK/"done.json",dict(protocol=ph,files=paths,n_rows=len(allrows),
          enum=sha(RISK/"enumeration.json"),max_mc_z=max(abs(x["z"]) for x in checks)))
    log("RISK DONE",len(allrows))


if __name__=="__main__":
    run()
