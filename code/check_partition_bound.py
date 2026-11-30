"""Random partition families: the largest eigenvalue of K below one never exceeds the bound of Theorem 2.1,
and the path partitions meet it (Section 6 of the paper)."""
import numpy as np, itertools
rng=np.random.default_rng(7)
def Pmat(blocks,N):
    P=np.zeros((N,N))
    for b in blocks:
        for i in b:
            for j in b: P[i,j]=1/len(b)
    return P
def lam(Ps,N):
    K=sum(Ps)/len(Ps); w,V=np.linalg.eigh(K)
    # fixed space = eigenvalue 1 (K psd, <=1)
    rest=w[w<1-1e-9]; return rest.max() if len(rest) else 0.0
def comps(Ps,N):
    adj=sum(Ps)>1e-12; seen=set(); sizes=[]
    for s in range(N):
        if s in seen: continue
        st=[s]; seen.add(s); c=0
        while st:
            u=st.pop(); c+=1
            for v in np.nonzero(adj[u])[0]:
                if v not in seen: seen.add(v); st.append(v)
        sizes.append(c)
    return max(sizes)
viol=0; worst=0; tested=0
for trial in range(20000):
    N=int(rng.integers(2,9)); R=int(rng.integers(2,5))
    Ps=[]
    for r in range(R):
        lab=rng.integers(0,int(rng.integers(1,N+1)),N)
        Ps.append(Pmat([list(np.nonzero(lab==k)[0]) for k in set(lab)],N))
    s=comps(Ps,N)
    if s<2: continue
    tested+=1; bound=1-(1-np.cos(np.pi/s))/R; l=lam(Ps,N)
    worst=max(worst,l-bound); viol+= l>bound+1e-10
print('random tested',tested,'violations',viol,'max(l-bound)',worst)
bad=0
for N in range(2,16):
  for R in range(2,6):
    m1=[[i,i+1] for i in range(0,N-1,2)]; m2=[[i,i+1] for i in range(1,N-1,2)]
    def full(m):
        used={x for p in m for x in p}; return m+[[i] for i in range(N) if i not in used]
    Ps=[Pmat(full(m1),N),Pmat(full(m2),N)]+[np.eye(N)]*(R-2)
    l=lam(Ps,N); b=1-(1-np.cos(np.pi/N))/R; bad+=abs(l-b)>1e-10
print('path equality N=2..15 R=2..5 mismatches',bad)
