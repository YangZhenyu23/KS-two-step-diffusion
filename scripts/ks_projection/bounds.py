"""Finite-system verification notes for the numerical experiments, not a PDE claim.

Symbols: n particles, m divides n, K updates, h=T/K. Inner product is the
sum of coordinate products divided by n. Conditional on positions and all
independent pilot probes let P be an orthogonal projector, R=I-P, F the full
interaction, B the fresh uniform disjoint-batch interaction. Let A=||RF||^2,
V_P=E||P(B-F)||^2 and V_R=E||R(B-F)||^2. Put U=P B + alpha R B.

(1) For any predictable alpha in [0,1], E(U-F)=-(1-alpha) R F. Orthogonality
gives variance V_P+alpha^2 V_R and risk V_P+alpha^2 V_R+(1-alpha)^2 A.
Local optimum A/(A+V_R) is distinct from a trajectory proxy and is not the
optimum of the time-discretized system. Independent pilots are important.

(2) Finite-time comparison against the matched all-pairs split step. Fix
the initial and *all* Brownian increments. The remaining conditional law
is over partitions and probes. X_k is the full path, Y_k the approximate
path. S_h is deterministic shear and Z_k=S_h(X_k). Suppose the full step
D_k(x)=S_h(x)+h g F(S_h(x)) satisfies
    ||D_k(y)-D_k(X_k)|| <= c_k ||y-X_k|| for every y, c_k >= 1.
A_k,V_Pk,V_Rk are evaluated at S_h(Y_k), not at reference positions.
Conditional on the past and fresh pilots, the centered force error has zero
mean. Young's inequality ||a+b||^2 <= K/(K-1)||a||^2 + K||b||^2 gives
    E||Y_{k+1}-X_{k+1}||^2 <= K/(K-1) c_k^2 E||Y_k-X_k||^2
         + (g h)^2 E[ V_Pk + alpha_k^2 V_Rk + K(1-alpha_k)^2 A_k ].
For K=1 use the local identity. Unrolling uses at most K-1 factors of
K/(K-1), so an upper bound is e * product(c_k^2) * (g h)^2 * sum of
expected brackets. The pointwise bracket optimum K A/(K A+V_R) motivates
the horizon weight only. It does not minimize terminal error or the full
bound over varying trajectories.

(3) The 3D KS kernel is discontinuous at zero with psi(0+)=-4/delta^2.
Write it as psi(|z|) z/|z| off zero with K(0)=0. For a nonzero reference
difference z, any w satisfies
    |K(w)-K(z)| <= [12/delta^3 + 8/(delta^2 |z|)] |w-z|.
This follows from |psi'|<=12/delta^3 and unit-vector difference <=
2|w-z|/|z|. The symmetric pair weights give an empirical force bound with
constant twice the largest row sum divided by n (triangle and Schur).
Use c_k=(1+h|sigma|L_shear)*(1+2h|g| max_i sum_{j!=i} L_ij/n).
This is a path-dependent, generally very pessimistic stability bound, even
for positive delta. Never treat it as a mesh-independent error bar.

(4) Guard alpha>=K/(K+n) yields (1-alpha)^2 A<=C^2[n/(K+n)]^2 and
V_P+alpha^2 V_R<=V_B<=C^2, C=sup|kernel|. Thus for fixed n,delta,T and
uniformly Lipschitz dynamics the conditional root mean squared difference
is O(K^(-1/2)+n/(K+n)). The same estimate holds conditionally along any
fixed sequence of coupled reference paths for which product(c_k) stays
bounded, e.g. uniformly positive minimum separation at fixed n. No uniform
separation, mean-field limit, continuum PDE convergence, or rate for the
unconditional KS error is assumed by these tests.

(5) Let a pilot B0 and a fixed P be independent of a uniform subset H of L
particles. Put d_i=|F_i-(P B0)_i|^2, d=mean d_i, D=mean_H d_i. Then
E_H D=d=A+||P(B0-F)||^2 and Var_H D=(n-L)/(L(n-1))*mean (d_i-d)^2.
For any nonnegative V independent of H, alpha=max(guard,K D/(K D+V)),
E_H[(1-alpha)^2 A] <= 2 Var_H(D)/d + V/(2K), using
sqrt(d)(1-alpha)<=|sqrt(d)-sqrt(D)|+sqrt(D)(1-alpha) and
D V^2/(K D+V)^2<=V/(4K). Use zero for the first term at d=0. D is not
unbiased for A. These identities do not validate reuse of the probe for
the final update or selection among subspaces using the same H.

(6) General orthogonal variance. Form a_ij=(Q_i-Q_j)^T K_ij on unordered
edges for Q with Euclidean orthonormal columns. Delete additive row effects
u_i+u_j using u_i=(sum_{j!=i}a_ij-sum_{k<l}a_kl/(n-1))/(n-2).
This deletion changes a block sum by a deterministic constant because
every vertex has degree m-1. For the row-zero edge array, ordered products
over distinct edges sharing a vertex sum to -2 times the sum of squares,
and the disjoint products sum to one times this sum of squares. Therefore
p-2p_shared+p_disjoint=p(n-m)/(n-3). Divide by n^3 p^2 for V_P. A
bounded kernel gives V_P <= (n-m) rank(P) C^2 / ((n-3)n^2 p).
For centered Lipschitz features with sum of squared Lipschitz constants L2,
retain empirical Gram eigenvalues >= tau>0. Then
    ||Q_i-Q_j||_F^2 <= L2 * r_ij^2 / (n tau).
The KS kernel has norm <=4/r_ij^2. Hence, for no coincident pairs,
    V_P <= 16(n-m)L2 / ((n-3)n^4 p tau) * sum_{i<j} r_ij^(-2).
This last bound is cutoff-independent when L2/tau stays bounded. It does
not bound the discarded deterministic force. See virial.py for the 3-ball.
"""
from pathlib import Path
import itertools
import numpy as np
from .physics import OUT,sha,write,log,pair_numpy
from .risk import statistics,evaluate,partitions


def partition_forces(x,m,delta):
    n = len(x)
    K = pair_numpy(x[:,None]-x[None,:],delta)
    F = K.mean(1)
    y = []
    for order in partitions(tuple(range(n)),m):
        ix = np.array(order).reshape(-1,m)
        v = K[ix[:,:,None],ix[:,None,:]].sum(2)
        q = np.empty_like(F)
        q[ix] = v*((n-1)/(n*(m-1)))
        y.append(q)
    return F,np.stack(y)


def sq(y):
    return (y*y).sum(axis=(-1,-2))/y.shape[-2]


def risk_check(rng):
    results = []
    for n,m in [(4,2),(6,2),(6,3),(8,4),(9,3),(10,5)]:
        x = rng.standard_normal((n,3))
        d = .2
        F,B = partition_forces(x,m,d)
        for rank in [1,n,2*n,3*n]:
            mat = np.linalg.qr(rng.normal(size=(3*n,rank)))[0]
            P = mat@mat.T
            v = evaluate(statistics(x,mat.reshape(n,3,-1),d,"ks"),m)
            Vp = v["projected_var"]
            Vr = max(0.,v["var"]-Vp)
            A = v["bias2"]
            assert Vp<=(n-m)*rank*(4/d**2)**2/((n-3)*n*n*((m-1)/(n-1)))+1.e-12
            proj = (B.reshape(len(B),-1)@P).reshape(B.shape)
            pf = (P@F.ravel()).reshape(n,3)
            for a in (0.,.125,.5,.93,1.):
                U = proj+a*(B-proj)
                bias = np.max(abs(U.mean(0)-F+(1-a)*(F-pf)))
                var = abs(sq(U-U.mean(0)).mean()-(Vp+a*a*Vr))
                risk = abs(sq(U-F).mean()-(Vp+a*a*Vr+(1-a)**2*A))
                assert max(bias,var,risk)<2e-10
                results.append(dict(kind="risk",n=n,m=m,rank=rank,alpha=a,bias_error=bias,
                                    var_error=var,risk_error=risk))
            for l in (1,n//2,n):
                idx = np.array(list(itertools.combinations(range(n),l)))
                B0 = B[0]
                f0 = proj[0]
                v0 = sq(B0-f0)
                di = ((F-f0)**2).sum(1)
                D = di[idx].mean(1)
                dc = A+sq(pf-f0)
                s2 = np.var(di)*(n-l)/(l*(n-1))
                e1,e2 = abs(D.mean()-dc),abs(D.var()-s2)
                assert e1<1e-9 and e2<1e-9
                for k in (1,32,1024):
                    alpha = np.maximum(k/(k+n),k*D/np.maximum(k*D+v0,1e-300))
                    lhs = A*np.mean((1-alpha)**2)
                    rhs = 2*s2/max(dc,1e-300)+v0/(2*k)
                    assert lhs<rhs+1e-11
                    results.append(dict(kind="pilot",n=n,m=m,rank=rank,l=l,k=k,
                                     first_error=e1,second_error=e2,lhs=lhs,rhs=rhs))
    return results


def smooth_feature_check(rng):
    result = []
    for n in (32,64,128):
        x = rng.normal(size=(n,3))
        # 3 linear vectors and 3 sine ridge fields, each 1-Lipschitz.
        U = np.zeros((n,3,6))
        for j in range(3):
            U[:,j,j] = x[:,j]
            U[:,j,3+j] = np.sin(x[:,(j+1)%3])
        U -= U.mean(0)
        A = U.reshape(3*n,6)
        u,S,V = np.linalg.svd(A,full_matrices=False)
        tau = S.min()**2/n
        q = u.reshape(n,3,6)
        i,j = np.triu_indices(n,1)
        inverse = np.sum(1./np.sum((x[i]-x[j])**2,axis=1))
        for m in (2,8,16):
            p = (m-1)/(n-1)
            bound = 16*(n-m)*6*inverse/((n-3)*n**4*p*tau)
            for delta in (.5,.1,.01,.001,.00001,0.):
                v = evaluate(statistics(x,q,delta,"ks"),m)["projected_var"]
                assert v<=bound
                result.append(dict(n=n,m=m,delta=delta,variance=v,bound=bound,tau=tau))
    return result


def kernel_check(rng):
    out = []
    for d in [.001,.02,.1,1.]:
        x = rng.normal(size=(50000,3))*10**rng.uniform(-10,2,size=(50000,1))
        y = x+rng.normal(size=x.shape)*10**rng.uniform(-10,2,size=(50000,1))
        y[::251]=0.
        y[1::251]=-x[1::251]
        diff = pair_numpy(x,d)-pair_numpy(y,d)
        rhs = (12/d**3+8/d**2/np.linalg.norm(x,axis=1))*np.linalg.norm(x-y,axis=1)
        ratio = np.linalg.norm(diff,axis=1)/rhs
        assert np.max(ratio)<=1.+1e-12
        out.append(dict(delta=d,n=len(x),max_ratio=ratio.max()))
    return out


def run():
    rng = np.random.default_rng(71500081)
    risk = risk_check(rng)
    weak = smooth_feature_check(rng)
    kernel = kernel_check(rng)
    info = dict(versions={s:sha(Path(__file__).with_name(s+".py")) for s in ("physics","risk","bounds")},
              risk=risk,weak=weak,kernel=kernel,
              max_error=max(v for r in risk for k,v in r.items() if k.endswith("_error")))
    write(OUT/"bound_checks.json",info)
    log("BOUND CHECKS",len(risk),len(weak),len(kernel),info["max_error"])


if __name__=="__main__":
    run()
