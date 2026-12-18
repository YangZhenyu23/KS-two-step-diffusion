"""Verification sheet for the unit 3-ball. No time stepping or mean-field limit.

N i.i.d. positions X. Conditional on positions, compare B from a disjoint block
partition of size m with F. For H(r)=r*psi_delta(r), radial force psi_delta,
T(X,B) = (1/N) sum_i X_i dot B_i = sum_{i<j} I_ij H_ij/(N^2 p).
Let V_T = E_X Var_blocks(T|X) and V_B = E_X E_blocks ||B-F||_N^2.

The additive edge subspace {a_i+a_j} has dimension N for N>2. Subtract
E[H|X_i]+E[H|X_j]-E[H] from H_ij. The remaining edges are uncorrelated
(including distinct edges sharing a vertex) by conditional independence.
Project away the additive subspace: the residual sum of squares has expectation
[N(N-3)/2] * s_H^2, where s_H^2 = E H^2 - 2 E(E[H|X_i]^2) + (E H)^2.
Apply disjoint-block variance, with the extra 1/N for T:
   V_T = (N-m)/(2 N^3 p) * s_H^2.
The sample variance of the N-1 neighbors gives
   V_B = (N-1)(N-m)/(N^2 (m-1)) * [E|K|^2 - E|E(K|X_i)|^2].

For the 3-ball, r has density 3 r^2 (1-3r/4+r^3/16) on [0,2]. This follows
from overlap of two unit balls. At delta=0, H=4/r, E H=24/5, E H^2=36,
E[H| |X|=s]=6-2s^2, E(K|X)=4X, s_H^2=2172/175.
For delta down to zero, dominated convergence applies to H and H^2,
and to E(K|X) using a uniform integrable radial envelope. For |K|^2,
r=delta*t yields delta E|K|^2 -> 48 * integral_0^infty
t^2(t^2-1)^2/(t^2+1)^4 dt = 6*pi. Thus V_B diverges at fixed N>m
while V_T stays bounded. V_T and V_B have different units and must not
be divided to claim a speedup or path-error gain.

Consequence for a rank-one orthogonal projection on the centered dilation
field q_i=(X_i-Xbar)/sqrt(sum |X-Xbar|^2): V_P(X)=Var(T|X)/s_X^2,
s_X^2=N^{-1} sum |X-Xbar|^2. For each omitted pair i,j bound s_X^2 from
below by (2N)^{-1} sum of squared lengths of L=floor((N-2)/2) disjoint
pairs among the other positions. Jensen gives E(1/s_X^2 | X_i,X_j) <=
2N E(r^{-2})/L. Combine with H^2<=16/r^2 and drop the additive projection.
This bounds expected projected variance uniformly in delta, not the omitted
field or the bias. The unregularized full force has infinite second moment.
"""
from pathlib import Path
import time,math
import numpy as np
from scipy.special import roots_legendre
from scipy.integrate import quad
from .physics import OUT,sha,read,write,export,log

DEST = OUT/"virial_v2"
PLAN = DEST/"design.json"


def psi(r,delta):
    return 4*(r*r-delta*delta)/(r*r+delta*delta)**2


def moments(delta,order):
    # Composite Gauss-Legendre, with breakpoints near the singularity and
    # near the boundary layer s=1. Inner radial integrals split at 1-s.
    a,b = roots_legendre(order)
    edges = np.r_[0.,np.power(2.,np.arange(-17,2,dtype=float))]
    tiny = np.r_[0.,np.power(2.,np.arange(-36,2,dtype=float))]
    def rule(r,s):
        # Near |X|=1 the partial shell starts at 1-|X|, much smaller
        # than the first outer breakpoint. Resolve its angular boundary layer.
        t = np.clip(tiny if 0.<r<edges[1] else edges,r,s)
        l = t[:-1]
        w = np.diff(t)
        good = w>0
        h = w[good,None]*.5
        return (l[good,None]+h*(1+a)).ravel(),(h*b).ravel()
    r,w = rule(0.,2.)
    dw = w*3*r*r*(1-.75*r+r**3/16)
    k = psi(r,delta)
    H = k*r
    np.testing.assert_allclose([dw.sum(),dw@(r**-2)],[1.,2.25],atol=1e-12,rtol=0)
    first = dw@H
    second = dw@(H*H)
    raw = dw@(k*k)
    u,weights = rule(0.,1.)
    s = 1.-u
    outer = weights*3*s*s
    force,hbar = [],[]
    for x in s:
        t,v = rule(0.,1.-x)
        full = (v*(3*t*t))@(t*psi(t,delta))
        t,v = rule(1.-x,1.+x)
        c = ((x-1.)*(x+1.)+t*t)/(2*x*t)
        assert (abs(c)<1.+1.e-10).all()
        base = 1.5*v*t*t*psi(t,delta)
        force.append((base*.5)@(1.-c*c))
        hbar.append(full+base@(t*(1.-c)))
    f,h = np.asarray(force),np.asarray(hbar)
    mu = outer@h
    diff = abs(mu-first)
    assert diff<5.e-9
    cond2 = outer@(h*h)
    f2 = outer@(f*f)
    result = dict(delta=delta,EH=first,EH2=second,cond_H2=cond2,
        cond_K2=f2,weak_degenerate=second-2*cond2+first**2,EH_check=diff,
        EK2=raw if delta else None,raw_excess=(raw-f2) if delta else None,
        scaled_raw=delta*(raw-f2) if delta else 6*np.pi)
    if not delta:
        np.testing.assert_allclose(h,6.-2*s*s,rtol=0,atol=1e-10)
        np.testing.assert_allclose(f,4*s,rtol=0,atol=1e-10)
        np.testing.assert_allclose([first,second,f2,result["weak_degenerate"]],
                                   [4.8,36.,9.6,2172/175],rtol=0,atol=1e-10)
    return result


def variances(row,n,m):
    p = (m-1)/(n-1)
    raw = row["raw_excess"]
    # Bound on expected projected variance, not V_T.
    L = (n-2)//2
    bound = ((n-m)/((n-3)*n**4*p))*n*(n-1)/2*16*(2*n/L)*(9/4)**2
    return dict(n=n,m=m,**row,
           raw_variance=raw*(n-1)*(n-m)/(n*n*(m-1)) if raw is not None else None,
           virial_variance=(n-m)/(2*n**3*p)*row["weak_degenerate"],
           projected_dilation_upper=bound)


def mc(n,m,deltas,samples,seed):
    rng = np.random.default_rng(seed)
    B = 128
    assert samples%B==0 and n%m==0
    stats = {d:[] for d in deltas}
    for _ in range(samples//B):
        x = rng.standard_normal((B,n,3))
        x *= rng.random((B,n,1))**(1/3)/np.linalg.norm(x,axis=2,keepdims=True)
        xc = x-x.mean(1,keepdims=True)
        s2 = np.sum(xc*xc,axis=(1,2))/n
        order = rng.permuted(np.broadcast_to(np.arange(n),(B,2,n)),axis=2)
        u = x[np.arange(B)[:,None,None],order].reshape(B,2,n//m,m,3)
        diff = u[:,:,:,:,None,:]-u[:,:,:,None,:,:]
        r = np.sqrt((diff*diff).sum(-1))
        for d in deltas:
            norm = psi(r,d)/np.where(r>0,r,1.)
            y = (norm[...,None]*diff).sum(4).reshape(B,2,n,3)*((n-1)/(n*(m-1)))
            v = np.empty_like(y)
            v[np.arange(B)[:,None,None],np.arange(2)[None,:,None],order] = y
            diff_b = v[:,0]-v[:,1]
            raw = .5*np.sum(diff_b**2,axis=(1,2))/n
            virial = .5*(np.sum(diff_b*x,axis=(1,2))/n)**2
            centered = .5*(np.sum(diff_b*xc,axis=(1,2))/n)**2
            np.testing.assert_allclose(virial,centered,rtol=1e-11,atol=2e-13)
            stats[d].append(np.stack([raw,virial,virial/s2],axis=1))
    return {d:np.concatenate(items) for d,items in stats.items()}


def run():
    DEST.mkdir(exist_ok=True)
    spec = dict(code=sha(Path(__file__)),previous="v1 stopped before Monte Carlo on "
                 "the exact force check at delta=0, max abs discrepancy 1.29e-8. "
                 "Refine inner partial shell to 2^-36, same tolerance, grid and seeds.",delta=[.4,.2,.1,.05,.025,.0125,.00625,.003125,
                 .001,.0001,.00001,0.],comparisons=[.2,.1,.05,.025],
                 orders=[16,32],mc=[[64,8,32768,71100091],[256,16,8192,71100092]],
                 analytic=[[64,8],[256,16],[2048,8],[65536,8],[100000,125]],
                 design="Initial cloud only. Unconditional mean of variances conditional on X. "
                 "Two independent random partitions of each cloud give unbiased checks using "
                 "half squared differences. Dilation is an orthogonal rank-one projection. "
                 "No regularization-free claim on the full vector MSE or time propagation.")
    if PLAN.exists():
        assert read(PLAN)==spec
    else:
        write(PLAN,spec)
    rows,checks = [],[]
    integral = quad(lambda t:48*t**2*(t**2-1)**2/(t**2+1)**4,0.,np.inf,
                    epsabs=1.e-12,epsrel=1.e-12)[0]
    np.testing.assert_allclose(integral,6*np.pi,atol=1.e-10)
    for d in spec["delta"]:
        r1,r2 = [moments(d,order) for order in spec["orders"]]
        err = max(abs(r1[k]-r2[k])/max(1.,abs(r2[k])) for k in r2 if r2[k] is not None)
        assert err<1.e-8
        r2["order_change"] = err
        rows.extend(variances(r2,n,m) for n,m in spec["analytic"])
        log("VIRIAL",d,round(r2["weak_degenerate"],7),round(r2["scaled_raw"],7),err)
    for n,m,reps,seed in spec["mc"]:
        values = mc(n,m,spec["comparisons"],reps,seed)
        for d,v in values.items():
            row = next(r for r in rows if r["n"]==n and r["m"]==m and r["delta"]==d)
            for col,k in enumerate(["raw_variance","virial_variance","projected_dilation"]):
                mean = v[:,col].mean()
                se = v[:,col].std(ddof=1)/np.sqrt(reps)
                target = row.get(k)
                z = (mean-target)/se if target is not None else None
                checks.append(dict(n=n,m=m,reps=reps,seed=seed,delta=d,measure=k,analytic=target,
                       empirical=mean,se=se,z=z,bound=row["projected_dilation_upper"] if col==2 else None))
        log("MC",n,reps,max(abs(x["z"]) for x in checks if x["z"] is not None))
    files = {name:export(DEST/name,data) for name,data in
             [("expectations.csv",rows),("checks.csv",checks)]}
    write(DEST/"done.json",dict(protocol=sha(PLAN),files=files,integral=integral,
            scaled_limit=6*np.pi,weak_limit=2172/175,order_check=max(r["order_change"] for r in rows),
            max_mc_z=max(abs(x["z"]) for x in checks if x["z"] is not None)))
    log("VIRIAL DONE")


if __name__=="__main__":
    run()
